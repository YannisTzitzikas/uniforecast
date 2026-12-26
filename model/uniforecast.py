"""Reusable framework: forecast of university entrants from a cohort series, a present level and stated scenarios.

    E_t = [ D_t(w) (1 + p l_t) (1 - s g_t) + a r_t ] exp(z_t)          (equation 1 of the paper; first year = 1)

Command line:  python model/uniforecast.py model/configs/template.json      (writes <name>_forecast.csv next to the configuration)
As a library:  simulate(...) for the draws, run(config) for a complete forecast.
A configuration needs: a cohort series (two are better: without and with migration), the present number of entrants, and for each
scenario a weight and (lowest, most probable, highest) values of participation, substitution and new audiences. Needs only numpy.
"""
import csv, json, sys
from pathlib import Path
import numpy as np

MID, STEEP = (-10, -7, -4), (.4, .6, .9)        # S-curve of substitution: midpoint relative to the last year (2030, 2033, 2036), slope
SHOCK_SD, SHOCK_RHO = .05, .8                   # stationary standard deviation of the log shock, yearly persistence

def tri_inv(u, t):
    """Inverse distribution function of a triangular distribution (low, mode, high)."""
    a, c, b = t; f = (c - a) / (b - a)
    return np.where(u < f, a + np.sqrt(u * (b - a) * (c - a)), b - np.sqrt((1 - u) * (b - a) * (b - c)))

def pert(rng, t, n):
    a, c, b = t; return a + (b - a) * rng.beta(1 + 4 * (c - a) / (b - a), 1 + 4 * (b - c) / (b - a), n)

def simulate(p, n, rng, Db, Dp, years, dist="triangular", corr=None, shock_sd=SHOCK_SD, shock_rho=SHOCK_RHO, widen=1.0):
    """n draws of one scenario p. Db, Dp: cohort indices without and with migration (first year = 1).
    dist: triangular | uniform | pert.   corr: 3x3 correlation of (participation, substitution, new audiences); default independent.
    widen: factor on the distance of the lowest and highest value from the most probable one. Returns entrants, computing demand, parameters."""
    years = np.asarray(years); y0, y1 = years[0], years[-1]; span = y1 - y0
    wd = lambda t: tuple(t[1] + (x - t[1]) * widen for x in t)
    def draw(t):
        if dist == "uniform": return rng.uniform(t[0], t[2], n)
        if dist == "pert": return pert(rng, t, n)
        return rng.triangular(t[0], t[1], t[2], n)
    w = rng.uniform(0, 1, n)                                   # 0: without migration, 1: with migration
    D = Db[None, :] * (1 - w[:, None]) + Dp[None, :] * w[:, None]
    lin, ramp = (years - y0) / span, np.clip((years - y0 - 1) / (span - 1), 0, 1)
    if corr is None: part, sub, new = draw(wd(p["part"])), draw(wd(p["subst"])), draw(wd(p["new"]))
    else:                                                      # Gaussian copula with triangular margins
        from math import erf
        g = rng.multivariate_normal(np.zeros(3), corr, n); u = .5 * (1 + np.vectorize(erf)(g / np.sqrt(2)))
        part, sub, new = (tri_inv(u[:, k], wd(p[x])) for k, x in enumerate(("part", "subst", "new")))
    mid, k = rng.triangular(*(y1 + m for m in MID), n), rng.triangular(*STEEP, n)
    s = 1 / (1 + np.exp(-k[:, None] * (years[None, :] - mid[:, None]))); s = (s - s[:, :1]) / (s[:, -1:] - s[:, :1])
    E = D * (1 + part[:, None] * lin) * (1 - sub[:, None] * s) + new[:, None] * ramp
    # shock: z = 0 in the first year, z ~ N(0, sd) in the second, then z_t = rho z_(t-1) + e_t, e_t ~ N(0, sd sqrt(1 - rho^2))
    z = np.zeros((n, len(years)))
    for j in range(1, len(years)):
        e = shock_sd if j == 1 else shock_sd * np.sqrt(1 - shock_rho ** 2)
        z[:, j] = (shock_rho * z[:, j - 1] if j > 1 else 0) + rng.normal(0, e, n)
    E = E * np.exp(z); C = None
    if "trough" in p:                                          # a field whose extra demand falls for 4 years and then recovers in part
        tr, rc = rng.triangular(*p["trough"], n), rng.triangular(*p["recov"], n)
        C = E * (1 - tr[:, None] * np.clip((years - y0) / 4, 0, 1) + (tr * rc)[:, None] * np.clip((years - y0 - 4) / 10, 0, 1))
    return E, C, dict(w=w, part=part, subst=sub, new=new, mid=mid)

def mixture(sc, n, rng, Db, Dp, years, **kw):
    """All scenarios, each with a number of draws proportional to its weight."""
    return {s: simulate(p, int(round(n * p["weight"])), rng, Db, Dp, years, **kw) for s, p in sc.items()}

def wquantile(x, w, q):
    """Quantiles of weighted draws (used to change the scenario weights without new draws)."""
    o = np.argsort(x); c = np.cumsum(w[o]); return x[o][np.minimum(np.searchsorted(c, np.asarray(q) * c[-1]), len(x) - 1)]

def run(cfg, base="."):
    """Forecast from a configuration (dict). Returns the rows of the output table."""
    rows = {int(r["year"]): r for r in csv.DictReader(open(Path(base) / cfg["cohort_file"], newline=""))}
    years = np.arange(cfg["first_year"], cfg["last_year"] + 1)
    miss = [int(y) for y in years if y not in rows]
    if miss: raise SystemExit(f"{cfg['cohort_file']}: no cohort for {miss}")
    tot = sum(s["weight"] for s in cfg["scenarios"].values())
    if abs(tot - 1) > 1e-9: raise SystemExit(f"the scenario weights add up to {tot}, not to 1")
    a = np.array([float(rows[y]["cohort"]) for y in years]); b = np.array([float(rows[y].get("cohort_with_migration") or rows[y]["cohort"]) for y in years])
    res = mixture(cfg["scenarios"], cfg.get("draws", 200_000), np.random.default_rng(cfg.get("seed", 1)), a / a[0], b / b[0], years,
                  shock_sd=cfg.get("shock_sd", SHOCK_SD), shock_rho=cfg.get("shock_persistence", SHOCK_RHO))
    E, L = np.vstack([r[0] for r in res.values()]), cfg["entrants_first_year"]
    out = []
    for j, y in enumerate(years):
        p10, p50, p90 = np.percentile(E[:, j], [10, 50, 90]) * L
        out.append({"year": int(y), "median": p50, "p10": p10, "p90": p90, **{s: float(np.median(r[0][:, j]) * L) for s, r in res.items()}})
    return out

if __name__ == "__main__":
    if len(sys.argv) != 2: raise SystemExit(__doc__)
    f = Path(sys.argv[1]); cfg = json.load(open(f, encoding="utf8")); out = run(cfg, f.parent)
    o = f.with_name(f.stem + "_forecast.csv")
    with open(o, "w", newline="") as h:
        w = csv.DictWriter(h, out[0].keys()); w.writeheader(); w.writerows({k: (v if k == "year" else round(v, 4)) for k, v in r.items()} for r in out)
    print(f"{cfg['name']} ({cfg['unit']})"); print("  ".join(f"{k:>8}" for k in out[0]))
    for r in out: print("  ".join(f"{v:>8}" if k == "year" else f"{v:8.2f}" for k, v in r.items()))
    print("written:", o)
