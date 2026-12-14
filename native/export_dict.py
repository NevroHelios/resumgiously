"""Export the exact alias table SkillMatcher builds (same loop as SkillMatcher.__init__), for the Rust and C++ ports.
Skill ids are numbered in sorted string order so integer ties sort like the Python tuples."""
import json, sys
from ml.core import skill_matcher as S
from ml.core import contracts
df = contracts.read("skills_dict", contracts.DAY, False, lazy=False)
table, ctx = {}, {}
for sid, aliases in zip(df["skill_id"].to_list(), df["aliases"].to_list()):
    for a in aliases or []:
        mode = S._CTX if a[0] == "~" else S._CS if a[0] == "=" else S._CI
        raw = a[1:] if mode else a
        key = S.normalize(raw).strip()
        if len(key) < 1:
            continue
        if mode == S._CTX:
            ctx[raw] = sid
            continue
        ents = table.setdefault(key, [])
        e = (sid, mode, raw if mode else None)
        if e not in ents:
            ents.append(e)
m = S.SkillMatcher.load()
assert len(table) + len(ctx) == m.n_aliases and ctx == m._ctx, "table differs from the live matcher"
sids = sorted({e[0] for es in table.values() for e in es} | set(ctx.values()) | set(S.CONTEXT_SKILLS))
ix = {s: i for i, s in enumerate(sids)}
keys = list(table)
out = {"sids": sids, "keys": keys, "entries": [[[ix[s], md, raw or ""] for s, md, raw in table[k]] for k in keys],
       "ctx": sorted([[raw, ix[s]] for raw, s in ctx.items()], key=lambda r: -len(r[0])),
       "ctx_skills": sorted(ix[s] for s in S.CONTEXT_SKILLS if s in ix),
       # python's own per-character rules over the BMP, so the C++ port lowercases and word-bounds like str.lower/isalnum
       "lower": [ord(c.lower()) if len(c.lower()) == 1 else i for i, c in ((i, chr(i)) for i in range(65536))],
       "alnum": [int(chr(i).isalnum()) for i in range(65536)]}
json.dump(out, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False)
print(len(sids), "skills,", len(keys), "keys,", len(ctx), "context aliases; python key present:", "python" in table)
