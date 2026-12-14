"""Onboarding assistant model: the local Qwen3-4B (already used offline by label_pairs), GPU only.

Used only on the low-volume onboarding path, never per job or at match time. It turns a free-text chat answer into a
small JSON patch. The chat works without it: every question has rule-based parsing and one-tap answers, so if there is
no GPU or the model is missing, the assistant says so in /api/status and falls back to rules (never runs on CPU).
"""
import json
import os
import re
import threading
import time

from ml.slices.label_pairs import llm as base

_STATE = {"model": None, "tok": None, "status": "not loaded", "error": None}
_LOCK = threading.Lock()

SYSTEM = (
    "You read one answer a job seeker typed during onboarding and return ONLY a JSON object. Extract only what the "
    "answer states; never guess. Keys (omit any key the answer says nothing about):\n"
    '  "target_roles": list of short job titles they want, e.g. ["Backend engineer", "Platform engineer"]\n'
    '  "keywords": list of domains, industries or technologies they want more of, e.g. ["fintech", "Rust"]\n'
    '  "avoid_companies": list of company names they do not want\n'
    '  "avoid_keywords": list of things they do not want, e.g. ["crypto", "on-call"]\n'
    '  "relocate": one of "no", "within_country", "abroad" (home country AND abroad), "abroad_only"\n'
    '  "countries": ISO 3166 alpha-2 codes of countries they would work or move to\n'
    '  "cities": list of city names they would work in or move to\n'
    '  "level_shift": -1 for more junior roles, 1 for more senior roles, 0 if they confirm the level\n'
    '  "languages": ISO 639-1 codes of languages they can work in professionally\n'
    '  "visa_needed": true or false\n'
    "Return {} if nothing applies.")


def available() -> bool:
    try:
        import torch
        return torch.cuda.is_available() and os.path.isdir(base.MODEL_DIR)
    except Exception:
        return False


def load_async():
    from web import claude_llm
    if claude_llm.init():                  # Claude API configured (.env): use it, don't load the local model
        _STATE["status"] = claude_llm.status()
        return
    if not available():
        _STATE["status"] = "unavailable (no GPU or model files); using rules"
        return

    def _load():
        _STATE["status"] = "loading"
        t0 = time.time()
        try:
            m, tok = base.load()
            _STATE.update(model=m, tok=tok, status=f"ready ({time.time() - t0:.0f}s load)")
        except Exception as e:
            _STATE.update(status="failed; using rules", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=_load, daemon=True).start()


def status() -> str:
    return _STATE["status"]


def ready() -> bool:
    from web import claude_llm
    return claude_llm.ready() or _STATE["model"] is not None


def extract(question: str, answer: str, context: str = "") -> dict:
    """-> dict patch (empty when the model is not ready or the output does not parse)."""
    from web import claude_llm
    if claude_llm.ready():
        return claude_llm.extract(question, answer, context) or {}
    if _STATE["model"] is None:
        return {}
    import torch
    tok, model = _STATE["tok"], _STATE["model"]
    user = (f"Context: {context}\n" if context else "") + f"Question asked: {question}\nTheir answer: {answer}\nJSON:"
    prompt = base.chat(tok, SYSTEM, user, opener="{")
    with _LOCK, torch.inference_mode():
        enc = tok([prompt], return_tensors="pt", add_special_tokens=False).to("cuda")
        out = model.generate(**enc, max_new_tokens=160, do_sample=False,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id)
    text = "{" + tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return {}
    try:
        d = json.loads(m.group(0))
    except json.JSONDecodeError:
        try:
            d = json.loads(m.group(0)[: m.group(0).rfind("}") + 1])
        except Exception:
            return {}
    return d if isinstance(d, dict) else {}
