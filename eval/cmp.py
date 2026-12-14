"""Compare per-user nDCG@10 across round logs: python eval/cmp.py tagA tagB ..."""
import json, sys
tags = sys.argv[1:]
data = {t: json.load(open(f"logs/rounds/{t}.json", encoding="utf-8")) for t in tags}
def per_user(d):
    g = d.get("gold") or d
    out = {}
    for k, v in (g.items() if isinstance(g, dict) else []):
        if isinstance(v, dict) and "ndcg@10" in v:
            out[k] = v["ndcg@10"]
        elif isinstance(v, dict) and isinstance(v.get("metrics"), dict) and "ndcg@10" in v["metrics"]:
            out[k] = v["metrics"]["ndcg@10"]
    return out
pu = {t: per_user(d) for t, d in data.items()}
users = sorted(set().union(*[set(p) for p in pu.values()]))
print("user".ljust(26) + "".join(t[-14:].rjust(16) for t in tags))
for u in users:
    print(u.ljust(26) + "".join(f"{pu[t].get(u, float('nan')):16.3f}" for t in tags))
