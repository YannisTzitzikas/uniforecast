"""How far do the results depend on the benchmark, on the single age cohort and on the assumptions behind the discrimination?
Run: python model/robust_discrimination.py   (after forecast.py; about 30 s; writes generated/robust_discr.tex and robust_discr_numbers.tex)
1. a second benchmark in which participation changes as judged, but AI has no effect (s = a = 0)
2. entrants spread evenly over the ages 18 to 20 in place of a single cohort
3. the discrimination of article section 6 under other assumptions; forecast quantiles and scenario densities always come from one half of
   the draws, and the scores and beliefs are calculated on the other half ('in sample': the same draws are used for both)"""
import copy, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent)); import uniforecast as uf
R = Path(__file__).resolve().parent.parent; C = R / "model" / "configs"; Y = np.arange(2026, 2041); N = 80_000; UN = (2030, 2032, 2035, 2040); O = [-1e-9, 0, 1e-9]
def load(n):
    c = json.load(open(C / f"{n}.json", encoding="utf8")); r = list(csv.DictReader(open(C / f"{n}_cohort.csv", newline="")))
    return c["scenarios"], c["entrants_first_year"], *(np.array([float(x[k]) for x in r]) for k in ("cohort", "cohort_with_migration"))
D = {"G": load("greece"), "C": load("china")}
def change(sc, **kw):                          # the same scenarios with some values replaced
    sc = copy.deepcopy(sc)
    for s, p in sc.items():
        for k, v in kw.items(): p[k] = v[s] if isinstance(v, dict) else v
    return sc
def draws(sc, a, b, rng, n=N, **kw): return rng.permutation(np.vstack([x[0] for x in uf.mixture(sc, n, rng, a, b, Y, **kw).values()]))
q3 = lambda x: np.percentile(x, (10, 50, 90), axis=0)
# --- 1 and 2
rng = np.random.default_rng(2026); m = {}
val = {}                                       # (country, year, series): persons
for r in csv.DictReader(open(R / "model" / "data" / "wpp2024.csv", newline="")): val[r["location"], int(r["year"]), r["series"]] = float(r["value"])
for fl, se in (("births", "births"), ("age18_projected", "age18"), ("age18_observed", "age18")):
    for r in csv.DictReader(open(R / "model" / "data" / f"{fl}.csv", newline="")): val[r["geo"], int(r["year"]), se] = float(r["value"])
def spread(k):                                 # the entrants of year t come in equal parts from the cohorts of t, t-1 and t-2 (ages 18, 19, 20)
    g = {"G": "EL", "C": "China"}[k]; out = []
    for f in (lambda y: val[g, y - 18, "births"], lambda y: val[g, y + 1, "age18"]):
        v = np.array([f(y) + f(y - 1) + f(y - 2) for y in Y]); out.append(v / v[0])
    return out
for k in D:
    nm = k; sc, e0, a, b = D[k]; full, dem, par = (q3(draws(x, a, b, rng, 200_000))[:, -1] * e0 for x in (sc, change(sc, part=O, subst=O, new=O), change(sc, subst=O, new=O)))
    sa, sb = spread(k); sw = draws(sc, sa, sb, rng, 200_000)[:, -1] * e0; sp = q3(sw); sd = q3(draws(change(sc, part=O, subst=O, new=O), sa, sb, rng, 200_000))[:, -1] * e0
    print(nm, "full", full.round(2), "demography", dem.round(2), "with participation", par.round(2), "| ages 18-20: index", (100 * sa[-1]).round(1), (100 * sb[-1]).round(1), "vs", (100 * a[-1]).round(1), (100 * b[-1]).round(1), "forecast", sp.round(2), "benchmark", sd.round(2))
    m |= {f"Par{nm}": par[1], f"Par{nm}Lo": par[0], f"Par{nm}Hi": par[2], f"Spr{nm}": sp[1], f"Spr{nm}Lo": sp[0], f"Spr{nm}Hi": sp[2], f"SprIdx{nm}": 50 * (sa[-1] + sb[-1]), f"OneIdx{nm}": 50 * (a[-1] + b[-1]), f"SprB{nm}": sd[1], f"SprB{nm}Lo": sd[0], f"SprB{nm}Hi": sd[2], f"ParD{nm}Lo": dem[0], f"ParD{nm}Hi": dem[2], f"Prob{nm}": 100 * np.mean(sw < {"G": 40, "C": 8}[k])}
# --- 3
def pin(q, x, u):
    s = 0
    for t, v in zip((.1, .5, .9), q): d = x[:, 1:u - 2025] - v[1:u - 2025]; s = s + np.where(d >= 0, t * d, (t - 1) * d).mean(1)
    return s
def wins(sc, sb, insample=False, sd=.05, true_sd=None):
    """share of futures in which the forecast has the better quantile loss, if the forecast or the benchmark is right"""
    g = {}
    for k, (_, e0, a, b) in D.items():
        for w, x in (("f", sc[k]), ("b", sb[k])):
            tr = draws(x, a, b, rng, N, shock_sd=sd); te = tr if insample else draws(x, a, b, rng, N, shock_sd=true_sd or sd); g[k, w] = q3(tr), te
    return {(w, u): float(np.mean(sum(pin(g[k, "b"][0], g[k, w][1], u) - pin(g[k, "f"][0], g[k, w][1], u) for k in D) > 0)) for w in "fb" for u in UN}
def belief(k, sc, insample=False, sd=.05, true_sd=None, n=20_000):
    _, _, a, b = D[k]; tr, te = {}, {}
    def lg(p, v): E, _, q = uf.simulate(p, n, rng, a, b, Y, shock_sd=v); return np.log(E / (a[None] * (1 - q["w"][:, None]) + b[None] * q["w"][:, None]))[:, 1:]
    for s, p in sc.items(): tr[s] = lg(p, sd); te[s] = tr[s] if insample else lg(p, true_sd or sd)
    out = {}
    for u in UN:
        j = u - 2026; out[u] = 0
        fit = {s: (tr[s][:, :j].mean(0), np.cov(tr[s][:, :j].T)) for s in sc}
        for t in sc:
            M = np.column_stack([np.log(p["weight"]) - .5 * np.linalg.slogdet(fit[s][1])[1] - .5 * np.einsum("ij,jk,ik->i", te[t][:, :j] - fit[s][0], np.linalg.inv(fit[s][1]), te[t][:, :j] - fit[s][0]) for s, p in sc.items()])
            M = np.exp(M - M.max(1, keepdims=True)); out[u] += sc[t]["weight"] * float((M[:, list(sc).index(t)] / M.sum(1)).mean())
    return out
S0 = {k: v[0] for k, v in D.items()}; dem = {k: change(v, part=O, subst=O, new=O) for k, v in S0.items()}; par = {k: change(v, subst=O, new=O) for k, v in S0.items()}
wide = {k: {s: {**p, **{x: [p[x][1] + 1.5 * (z - p[x][1]) for z in p[x]] for x in ("part", "subst", "new")}} for s, p in v.items()} for k, v in S0.items()}
mild = {k: change(v, subst={s: ([.08, .15, .25] if s == "Erosion" else p["subst"]) for s, p in v.items()}) for k, v in S0.items()}
third = {k: change(v, weight=1 / 3) for k, v in S0.items()}
ROWS = [("Base case", S0, dem, {}), ("Same draws for fitting and testing", S0, dem, dict(insample=True)), ("Shocks of 10\\% in place of 5\\%", S0, dem, dict(sd=.1)), ("Shocks are 10\\%, but 5\\% is assumed", S0, dem, dict(true_sd=.1)),
        ("Erosion with $s=8,15,25$\\%", mild, dem, {}), ("Ranges 50\\% wider", wide, dem, {}), ("Equal weights", third, dem, {}), ("Benchmark with changing participation", S0, par, {})]
f = lambda v: f"{100 * v:.0f}"
with open(R / "generated" / "robust_discr.tex", "w") as h:
    for t, sc, sb, kw in ROWS:
        w, p = wins(sc, sb, **kw), belief("G", sc["G"], **kw) if sb is dem else None
        l = f"{t} & " + " & ".join(f(w[x, u]) for u in (2032, 2040) for x in "fb") + " & " + (" & ".join(f(p[u]) for u in (2030, 2032, 2035)) if p else "-- & -- & --"); print(l); h.write(l + " \\\\ \\hline\n")
        if t.startswith("Shocks are"): m |= {"MisThirtyTwo": 100 * p[2032], "MisThirtyFive": 100 * p[2035], "MisBench": 100 * w["b", 2040], "MisFull": 100 * w["f", 2040]}
        if t.startswith("Erosion"): m["MildThirtyFive"] = 100 * p[2035]
        if t.startswith("Shocks of"): m |= {"BigThirtyTwo": 100 * p[2032], "BigThirtyFive": 100 * p[2035]}
with open(R / "generated" / "robust_discr_numbers.tex", "w") as h: h.writelines(f"\\newcommand{{\\n{k}}}{{{v:.0f}}}\n" if k[:3] not in ("Par", "Spr") or "Idx" in k else f"\\newcommand{{\\n{k}}}{{{v:.1f}}}\n" for k, v in m.items())
