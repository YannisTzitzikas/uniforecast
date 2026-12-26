"""When can the evidence decide?  Run: python model/discrimination.py   (about 20 s; writes generated/discrimination.tex and macros)
A. Scores: if the full forecast is right, how probable is it that it beats the benchmark 'demography only', by year? And if the benchmark is right?
B. Scenarios: probability that Bayes' rule gives to the true scenario after observing entrants relative to the (then known) cohort.
   Paths of log(entrants / cohort) are treated as multivariate normal within each scenario; parameters from one half of the draws, test on the other."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import uniforecast as uf
R = Path(__file__).resolve().parent.parent; C = R / "model" / "configs"; YEARS = np.arange(2026, 2041); N = 120_000; j = lambda y: y - 2026
Z = (-1e-9, 0, 1e-9); NOAI = {"none": dict(weight=1.0, part=Z, subst=Z, new=Z)}
def load(n):
    c = json.load(open(C / f"{n}.json", encoding="utf8")); r = list(csv.DictReader(open(C / f"{n}_cohort.csv", newline="")))
    a, b = (np.array([float(x[k]) for x in r]) for k in ("cohort", "cohort_with_migration")); return c, a / a[0], b / b[0]
G, CN = load("greece"), load("china"); rng = np.random.default_rng(99)
W = {}
for k, (c, a, b) in (("G", G), ("C", CN)):
    for nm, sc in (("full", c["scenarios"]), ("bench", NOAI)):
        W[k, nm] = rng.permutation(np.vstack([x[0] for x in uf.mixture(sc, N, rng, a, b, YEARS).values()])) * c["entrants_first_year"]
# --- A. statements marked M and yearly quantiles
ST = [("G", 2030, 60, 0), ("G", 2030, 50, 0), ("G", 2032, 55, 0), ("C", 2034, CN[0]["entrants_first_year"], 1), ("G", 2035, 50, 0), ("G", 2040, 40, 0), ("C", 2040, 8, 0)]
ev = lambda s, w: (W[s[0], w][:, j(s[1])] > s[2]) if s[3] else (W[s[0], w][:, j(s[1])] < s[2])
PUB = [r for r in csv.DictReader(open(R / "generated" / "statements_scoring.csv", encoding="utf8")) if r["from_model"] == "1"]   # published probabilities
P = {"full": np.array([float(r["probability"]) for r in PUB]), "bench": np.array([float(r["benchmark_demography"]) for r in PUB])}
assert [int(r["year"]) for r in PUB] == [s[1] for s in ST]
def beats_brier(world, until):
    k = [i for i, s in enumerate(ST) if s[1] <= until]; o = np.column_stack([ev(ST[i], world) for i in k]).astype(float)
    d = ((P["bench"][k] - o) ** 2).mean(1) - ((P["full"][k] - o) ** 2).mean(1); return (d > 1e-12).mean()
Q = {(k, w): np.percentile(W[k, w], (10, 50, 90), axis=0) for k in "GC" for w in ("full", "bench")}
def pin(k, w, x, until):
    y = slice(1, j(until) + 1); s = 0
    for i, t in enumerate((.1, .5, .9)): d = x[:, y] - Q[k, w][i, y]; s = s + np.where(d >= 0, t * d, (t - 1) * d).mean(1)
    return s / Q[k, "full"][1, 0]
def beats_q(world, until): d = sum(pin(k, "bench", W[k, world], until) - pin(k, "full", W[k, world], until) for k in "GC"); return (d > 0).mean()
UN = (2030, 2032, 2035, 2040)
A = {(f, w, u): fn(w, u) for f, fn in (("b", beats_brier), ("q", beats_q)) for w in ("full", "bench") for u in UN}
# --- B. scenarios
def posterior(cfg, a, b):
    sc = cfg["scenarios"]; tr, te = {}, {}
    for s, p in sc.items():
        E, _, q = uf.simulate(p, 40_000, rng, a, b, YEARS); D = a[None] * (1 - q["w"][:, None]) + b[None] * q["w"][:, None]
        L = np.log(E / D)[:, 1:]; tr[s], te[s] = L[:20_000], L[20_000:]
    out = {}
    for u in (2028,) + UN:
        k = u - 2026; ll = {}
        for t in sc:
            col = []
            for s, p in sc.items():
                m, V = tr[s][:, :k].mean(0), np.atleast_2d(np.cov(tr[s][:, :k].T)); d = te[t][:, :k] - m
                col.append(np.log(p["weight"]) - .5 * np.linalg.slogdet(V)[1] - .5 * np.einsum("ij,jk,ik->i", d, np.linalg.inv(V), d))
            M = np.column_stack(col); M = np.exp(M - M.max(1, keepdims=True)); ll[t] = (M / M.sum(1, keepdims=True))[:, list(sc).index(t)]
        out[u] = {**{t: ll[t].mean() for t in sc}, "all": sum(sc[t]["weight"] * ll[t].mean() for t in sc)}
    return out
B = {"G": posterior(*G), "C": posterior(*CN)}
f = lambda v: f"{100*v:.0f}"
with open(R / "generated" / "discrimination.tex", "w") as h:
    for u in UN: h.write(f"{u} & {f(A['b','full',u])} & {f(A['b','bench',u])} & {f(A['q','full',u])} & {f(A['q','bench',u])} & {f(B['G'][u]['all'])} & {f(B['G'][u]['Erosion'])} & {f(B['C'][u]['all'])} & {f(B['C'][u]['Erosion'])} \\\\ \\hline\n")
pr = sum(p["weight"] ** 2 for p in G[0]["scenarios"].values())
wd = {2030: "Thirty", 2032: "ThirtyTwo", 2035: "ThirtyFive", 2040: "Forty"}; m = {"DisPrior": f(pr)}
for u in UN:
    m |= {f"DisB{wd[u]}": f(A["b", "full", u]), f"DisQ{wd[u]}": f(A["q", "full", u]), f"DisQB{wd[u]}": f(A["q", "bench", u]), f"DisBB{wd[u]}": f(A["b", "bench", u]), f"DisG{wd[u]}": f(B["G"][u]["all"]), f"DisE{wd[u]}": f(B["G"][u]["Erosion"]), f"DisC{wd[u]}": f(B["C"][u]["all"])}
with open(R / "generated" / "discrimination_numbers.tex", "w") as h: h.writelines(f"\\newcommand{{\\n{k}}}{{{v}}}\n" for k, v in m.items())
TX = {r["id"]: r["statement"].replace("\\nCNEntrants{}", "10.7") for r in csv.DictReader(open(R / "model" / "statements.csv", newline="", encoding="utf8"))}
with open(R / "generated" / "model_statements.tex", "w", encoding="utf8") as h:
    for r in PUB:
        a, b = float(r["probability"]), float(r["benchmark_demography"]); h.write(f"{r['id']} & {TX[r['id']]} & {100*a:.0f} & {100*b:.0f} & {a*(1-a):.2f} & {a*(1-a)+(a-b)**2:.2f} \\\\ \\hline\n")
print("P full", P["full"], "bench", P["bench"], "prior", pr); print(open(R / "generated" / "discrimination.tex").read());
