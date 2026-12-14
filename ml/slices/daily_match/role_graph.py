"""Role graph search scope: which fields / roles a search for the user's picked roles covers, and how much each counts.

Graph: data/role_graph/graph.json (code/role_graph.py merges the drafts); jobs -> nodes: job_nodes.parquet.

Weighted importance (spreading activation from the picked roles):
  seed      the node(s) the picked roles name get weight 1 (split evenly over several roles)
  one hop   a node passes its weight to its neighbours in proportion to  edge weight / neighbour's degree,
            so a specific neighbour (few links) gets more than a hub (many links): node N linked to a (1 link) and
            b (5 links) sends 5/6 to a and 1/6 to b. Parent / child edges weigh 1, related edges their closeness w.
  decay     each hop passes on only `decay` of what arrived, up to `hops` hops
  scope     nodes by importance, kept until they hold `mass` (0.95) of the total importance
A job's role relevance = the importance of its best node / the seed's importance (1 for a job in the picked node,
0 outside the scope). A resume's readiness for the scope = importance-weighted share of each node's key skills found
in the resume.
"""
import json, re
from collections import defaultdict
import numpy as np

GRAPH = "data/role_graph/graph.json"


_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff\uff66-\uff9f]")


def _rx(ps):
    """Whole-word match of any phrase; phrases with Japanese / Chinese characters match as substrings (no word gaps)."""
    ps = sorted({p.strip().lower() for p in ps if p and p.strip()}, key=len, reverse=True)
    if not ps:
        return None
    lat = [p for p in ps if not _CJK.search(p)]
    cjk = [p for p in ps if _CJK.search(p)]
    alts = ([r"(?<![\w])(?:" + "|".join(re.escape(p) for p in lat) + r")(?![\w])"] if lat else []) + \
           ([r"(?:" + "|".join(re.escape(p) for p in cjk) + r")"] if cjk else [])
    return re.compile("|".join(alts))


class RoleGraph:
    def __init__(self, path=GRAPH):
        g = json.load(open(path, encoding="utf-8"))
        self.nodes = {n["id"]: n for n in g["nodes"]}
        self.adj = defaultdict(dict)                       # id -> {neighbour: edge weight}
        for e in g["edges"]:
            a, b, w = e["a"], e["b"], float(e["w"])
            if a in self.nodes and b in self.nodes and a != b:
                self.adj[a][b] = max(self.adj[a].get(b, 0.0), w)
                self.adj[b][a] = max(self.adj[b].get(a, 0.0), w)
        self.deg = {i: max(len(self.adj[i]), 1) for i in self.nodes}
        self._rx = {i: (_rx(n.get("titles") or []), _rx(n.get("not_titles") or [])) for i, n in self.nodes.items()}
        self._name = {i: n["name"].lower() for i, n in self.nodes.items()}

    def tag(self, text: str) -> list[str]:
        """Nodes whose title phrases (or name) a title / role string contains and no veto phrase cancels."""
        t = (text or "").lower()
        out = []
        for i, (yes, no) in self._rx.items():
            if ((yes and yes.search(t)) or re.search(r"(?<![\w])" + re.escape(self._name[i]) + r"(?![\w])", t)) \
                    and not (no and no.search(t)):
                out.append(i)
        # keep the most specific: drop a node when one of its descendants also matched
        anc = {a for i in out for a in self.ancestors(i)}
        return [i for i in out if i not in anc]

    def ancestors(self, i, seen=None):
        seen = set() if seen is None else seen
        for p in self.nodes[i].get("parents") or []:
            if p in self.nodes and p not in seen:
                seen.add(p)
                self.ancestors(p, seen)
        return seen

    def importance(self, seeds: list[str], hops=3, decay=0.5) -> dict[str, float]:
        """Spreading activation with degree-normalised hops (see the module doc)."""
        if not seeds:
            return {}
        cur = {s: 1.0 / len(seeds) for s in seeds}
        tot = dict(cur)
        for _ in range(hops):
            nxt = defaultdict(float)
            for x, v in cur.items():
                nb = self.adj[x]
                if not nb:
                    continue
                share = {y: w / self.deg[y] for y, w in nb.items()}
                z = sum(share.values())
                for y, s in share.items():
                    nxt[y] += decay * v * s / z
            for y, v in nxt.items():
                tot[y] = tot.get(y, 0.0) + v
            cur = nxt
        return tot

    def scope(self, seeds, hops=3, decay=0.5, mass=0.95, min_rel=0.25) -> dict[str, float]:
        """{node: importance / max importance} for the nodes holding `mass` of the total, most important first, minus
        the long tail: a non-seed node weaker than `min_rel` x the strongest non-seed node is not in the scope (a
        generic area two or three hops away, e.g. Backend for AI Engineer, is not the role asked for)."""
        imp = self.importance(seeds, hops, decay)
        if not imp:
            return {}
        order = sorted(imp.items(), key=lambda kv: -kv[1])
        total, acc, out = sum(imp.values()), 0.0, {}
        top = order[0][1]
        nb = [v for i, v in order if i not in seeds]
        floor = min_rel * nb[0] if nb else 0.0
        for i, v in order:
            if i not in seeds and v < floor:
                break
            out[i] = v / top
            acc += v
            if acc >= mass * total:
                break
        return out

    def resume_profile(self, text: str) -> dict[str, float]:
        """Resume -> {node: weight}, summing to 1: titles it names (x2) + share of each node's key skills it shows."""
        t = (text or "").lower()
        sc = defaultdict(float)
        for i in self.tag(t):
            sc[i] += 2.0
        for i, n in self.nodes.items():
            sk = [s.lower() for s in n.get("skills") or []]
            if sk:
                hit = sum(1 for s in sk if re.search(r"(?<![\w])" + re.escape(s) + r"(?![\w])", t))
                if hit >= 2:
                    sc[i] += hit / len(sk)
        z = sum(sc.values()) or 1.0
        return {i: v / z for i, v in sorted(sc.items(), key=lambda kv: -kv[1])}

    def resume_nodes(self, titles: list[str], skills: list[str]) -> dict[str, float]:
        """Parsed resume -> {node: weight} summing to 1. Job titles held, most recent first (weights 1, .7, .5, .35...),
        count most; skills add each node's share of its key skills the resume lists (exact skill names)."""
        sc = defaultdict(float)
        for k, t in enumerate(titles or []):
            for i in self.tag(t):
                sc[i] += 2.0 * 0.7 ** k
        have = {s.lower().strip() for s in skills or []}
        for i, n in self.nodes.items():
            sk = [s.lower() for s in n.get("skills") or []]
            if sk:
                hit = sum(1 for s in sk if s in have)
                if hit >= 2:
                    sc[i] += hit / len(sk)
        z = sum(sc.values()) or 1.0
        return {i: v / z for i, v in sorted(sc.items(), key=lambda kv: -kv[1])}

    def readiness_skills(self, skills: list[str], scope: dict[str, float]) -> float:
        """Importance-weighted share of the scope nodes' key skills among the resume's skills (0-1)."""
        have = {s.lower().strip() for s in skills or []}
        num = den = 0.0
        for i, w in scope.items():
            sk = [s.lower() for s in self.nodes[i].get("skills") or []]
            if sk:
                num += w * sum(1 for s in sk if s in have) / len(sk)
                den += w
        return num / den if den else 0.0

    def seeds(self, roles: list[str]) -> list[str]:
        """Nodes the picked roles name. A generic node ("generic": true, e.g. Business Operations & Strategy) yields
        when the roles also name a specific one, so a business-development director's "Business Operations & Strategy /
        Business Development" searches business development, not every strategy-and-operations job."""
        s = {x for r in roles for x in self.tag(r)}
        specific = {x for x in s if not self.nodes[x].get("generic")}
        return sorted(specific or s)

    def doc_vector(self, scope: dict[str, float], node_docs: dict[str, "np.ndarray"], n: int) -> np.ndarray:
        """Per matcher doc: 0 outside the scope, else 0.5 + 0.5 x its best node's scope weight (seed jobs 1.0, the
        nearest neighbours ~0.6, the edge of the scope ~0.5)."""
        out = np.zeros(n, np.float32)
        for i, w in scope.items():
            d = node_docs.get(i)
            if d is not None and len(d):
                np.maximum.at(out, d, np.float32(0.5 + 0.5 * w))
        return out

    def readiness(self, text: str, scope: dict[str, float]) -> float:
        """Importance-weighted share of the scope nodes' key skills the resume shows (0-1)."""
        t = (text or "").lower()
        num = den = 0.0
        for i, w in scope.items():
            sk = [s.lower() for s in self.nodes[i].get("skills") or []]
            if not sk:
                continue
            hit = sum(1 for s in sk if re.search(r"(?<![\w])" + re.escape(s) + r"(?![\w])", t))
            num += w * hit / len(sk)
            den += w
        return num / den if den else 0.0

    def job_relevance(self, job_nodes: list[list[str]], scope: dict[str, float]) -> np.ndarray:
        """Per job: the best scope importance among its nodes (0 outside the scope)."""
        return np.array([max((scope.get(i, 0.0) for i in (ns or [])), default=0.0) for ns in job_nodes], np.float32)
