"""Local open-weights instruct model: batched generation (synthetic resumes) and fast 0-3 grading.

Grading = one forward pass per pair. The prompt is split into a per-user PREFIX (system + rubric + resume) whose KV
cache is computed once and repeated over a batch, and a per-job SUFFIX (job text + question + assistant turn opener).
The grade distribution is the softmax over the logits of the tokens "0","1","2","3" at the last suffix position.
"""
import copy
import os

import numpy as np

MODEL_HF = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_DIR = "cache/models/Qwen3-4B-Instruct-2507"
VRAM_GIB = 10.0  # hard cap shared with other agents on the 12 GB card


def load(model_dir=MODEL_DIR):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    assert torch.cuda.is_available(), "GPU required"
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, VRAM_GIB / total))
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa")
    model = model.to("cuda").eval()
    return model, tok


def chat(tok, system, user, opener=""):
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True) + opener


def generate(model, tok, prompts, max_new_tokens=1000, temperature=0.8, top_p=0.95, seed=0):
    import torch
    torch.manual_seed(seed)
    tok.padding_side = "left"
    enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=temperature,
                             top_p=top_p, pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def split_chat(tok, system, user_prefix, user_suffix):
    """Render the full chat once, then cut it at the boundary between the per-user prefix and the per-job suffix."""
    marker = "⁣⁣SPLIT⁣⁣"
    full = chat(tok, system, user_prefix + marker + user_suffix)
    pre, suf = full.split(marker)
    return pre, suf


class Scorer:
    def __init__(self, model, tok, batch=8):
        self.model, self.tok, self.batch = model, tok, batch
        ids = [tok.encode(str(d), add_special_tokens=False) for d in range(4)]
        assert all(len(i) == 1 for i in ids), ids
        self.digit_ids = [i[0] for i in ids]
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

    def truncate(self, text, max_tokens):
        ids = self.tok.encode(text[: max_tokens * 8], add_special_tokens=False)
        return text if len(ids) <= max_tokens else self.tok.decode(ids[:max_tokens]) + " ..."

    def score(self, prefix: str, suffixes: list[str]):
        """-> probs [n,4] (renormalised over the 4 digits), mass [n] (prob of any digit before renormalising)."""
        import torch
        m, tok = self.model, self.tok
        pre = torch.tensor([tok.encode(prefix, add_special_tokens=False)], device="cuda")
        P = pre.shape[1]
        suf = [tok.encode(s, add_special_tokens=False) for s in suffixes]
        order = np.argsort([len(s) for s in suf])
        probs = np.zeros((len(suf), 4), np.float32)
        mass = np.zeros(len(suf), np.float32)
        with torch.inference_mode():
            base = m.model(input_ids=pre, use_cache=True).past_key_values
            for b0 in range(0, len(order), self.batch):
                idx = order[b0:b0 + self.batch]
                B = len(idx)
                L = max(len(suf[i]) for i in idx)
                ids = torch.full((B, L), self.pad, dtype=torch.long)
                att = torch.zeros((B, P + L), dtype=torch.long)
                att[:, :P] = 1
                lens = torch.tensor([len(suf[i]) for i in idx])
                for r, i in enumerate(idx):
                    ids[r, :len(suf[i])] = torch.tensor(suf[i])
                    att[r, P:P + len(suf[i])] = 1
                ids, att = ids.cuda(), att.cuda()
                cache = copy.deepcopy(base)
                cache.batch_repeat_interleave(B)
                pos = torch.arange(P, P + L, device="cuda").unsqueeze(0).expand(B, L)
                h = m.model(input_ids=ids, attention_mask=att, past_key_values=cache, position_ids=pos,
                            cache_position=torch.arange(P, P + L, device="cuda"), use_cache=True).last_hidden_state
                last = h[torch.arange(B, device="cuda"), (lens - 1).cuda()]
                logits = m.lm_head(last).float()
                lp = torch.log_softmax(logits, -1)[:, self.digit_ids]
                probs[idx] = torch.softmax(lp, -1).cpu().numpy()
                mass[idx] = lp.exp().sum(-1).cpu().numpy()
                del cache, h
        return probs, mass
