"""The running example of the article (invented numbers, Sections 1.1 to 6): values and figures/example.pdf.
Run: python model/running_example.py   It prints every number used in the text."""
from math import erf, exp, log, sqrt
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
START, SD, LIMIT = 1000, 0.05, 600
COHORT = {2032: 0.90, 2040: 0.70}
SC = {"Renewal": (0.02, 0.12, 0.20), "Drift": (0.10, 0.03, 0.55), "Erosion": (0.25, 0.01, 0.25)}   # s, a, weight
COL = {"Demography only": "#5B6B73", "Renewal": "#257de0", "Drift": "#00b894", "Erosion": "#f47230"}
lam = lambda t: 1 / (1 + exp(-0.6 * (t - 2033)))
g = lambda t: (lam(t) - lam(2026)) / (lam(2040) - lam(2026))
r = lambda t: (t - 2027) / 13
cdf = lambda x, m: 0.5 * (1 + erf(log(x / m) / SD / sqrt(2)))
value = lambda t, s, a: START * (COHORT[t] * (1 - s * g(t)) + a * r(t))
V = {t: {k: value(t, s, a) for k, (s, a, w) in SC.items()} for t in COHORT}
def below(x, t, w): return sum(wi * cdf(x, m) for wi, m in zip(w, V[t].values()))
def median(t, w):
    lo, hi = 300, 1200
    for _ in range(60):
        mid = (lo + hi) / 2; lo, hi = (mid, hi) if below(mid, t, w) < 0.5 else (lo, mid)
    return lo
def belief(x, t):
    q = {k: w * exp(-0.5 * (log(x / V[t][k]) / SD) ** 2) for k, (s, a, w) in SC.items()}; n = sum(q.values())
    return {k: round(100 * v / n) for k, v in q.items()}
if __name__ == "__main__":
    base, pess = (0.20, 0.55, 0.25), (0.15, 0.45, 0.40)
    print("share of S-curve in 2032", round(g(2032), 3), "; new audiences", round(r(2032), 3))
    for t in V: print(t, "demography", START * COHORT[t], {k: round(v) for k, v in V[t].items()})
    for w in (base, pess): print("weights", w, "median 2040", round(median(2040, w)), "P(<600)", round(100 * below(LIMIT, 2040, w)))
    f, b = below(LIMIT, 2040, base), cdf(LIMIT, START * COHORT[2040])
    print("benchmark P(<600) %.2f%%" % (100 * b), "Brier if it happens %.2f %.2f, if not %.2f %.2f" % ((1 - f) ** 2, (1 - b) ** 2, f * f, b * b))
    print("belief after 870 in 2032", belief(870, 2032), "; after 540 in 2040", belief(540, 2040))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.35), sharey=True, sharex=True)
    x = np.linspace(430, 1090, 1200)
    for a, t, title in zip(ax, V, ("2032: the possible futures overlap", "2040: they are far apart")):
        for k, m in {"Demography only": START * COHORT[t], **V[t]}.items():
            y = np.exp(-0.5 * (np.log(x / m) / SD) ** 2) / x * 700; d = k == "Demography only"
            if d: a.fill_between(x, y, color="#D5DCDF", lw=0)
            a.plot(x, y, color=COL[k], lw=1.6, ls="--" if d else "-")
        a.set_title(title, fontsize=8.5, loc="left"); a.set_yticks([]); a.set_ylim(0, 1.75); a.set_xlim(430, 1090)
        a.set_xlabel("entrants of the university"); [a.spines[s].set_visible(False) for s in ("top", "right", "left")]
    def lab(a, k, x, y, m, top): a.annotate(k, (m, top), (x, y), ha="center", va="bottom", fontsize=7.5, color="#222222", arrowprops=dict(arrowstyle="-", color=COL[k], lw=0.9, shrinkA=0, shrinkB=0))
    for a, t, P in ((ax[0], 2032, {"Erosion": (690, 1.05), "Drift": (770, 1.28), "Demography only": (900, 1.5), "Renewal": (1020, 1.05)}),
                    (ax[1], 2040, {"Erosion": (505, 1.45), "Drift": (632, 1.45), "Demography only": (752, 1.24), "Renewal": (850, 1.02)})):
        for k, (lx, ly) in P.items():
            m = START * COHORT[t] if k == "Demography only" else V[t][k]; lab(a, k, lx, ly, m, 700 / m)
    fig.tight_layout(w_pad=1.5); fig.savefig(Path(__file__).resolve().parents[1] / "figures" / "example.pdf")
