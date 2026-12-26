"""Independent check of forecast.py: a second implementation with plain loops over draws and another seed.
Run after forecast.py. Prints the largest difference between the two, in points of the index (2026 = 100)."""
import csv, math, random
from pathlib import Path
R = Path(__file__).resolve().parent
def load(n, key): return {key(r): float(r["value"]) for r in csv.DictReader(open(R / "data" / n, newline=""))}
b = load("births.csv", lambda r: (r["geo"], int(r["year"]))); p = load("age18_projected.csv", lambda r: (r["geo"], int(r["year"])))
u = load("wpp2024.csv", lambda r: (r["location"], int(r["year"]), r["series"]))
YRS = range(2026, 2041)
S = {"renewal": (.20, (0, .10, .05), (0, .06, .02), (.05, .20, .12), (0, .12, .05), (.8, 1.4, 1.0), (.05, .25, .15)),
     "drift": (.55, (-.05, .05, 0), (.04, .18, .10), (0, .07, .03), (.08, .30, .18), (.2, .8, .5), (0, .20, .10)),
     "erosion": (.25, (-.10, 0, -.05), (.15, .40, .25), (0, .02, .01), (.20, .50, .35), (0, .3, .1), (-.10, .10, 0))}   # (low, high, mode)
def run(births, proj, china, n=60000, seed=7, weights=None):
    g = random.Random(seed); T = random.Random.triangular; out = {s: [] for s in S}; comp = []
    for s, (wt, pa, su, ne, tr, rc, pc) in S.items():
        wt = weights[s] if weights else wt
        for _ in range(int(n * wt)):
            w = g.random(); P = T(g, *(pc if china else pa)); s_ = T(g, *su); a = T(g, *ne); m = T(g, 2030, 2036, 2033); k = T(g, .4, .9, .6)
            t_, r_ = T(g, *tr), T(g, *rc); L = lambda y: 1 / (1 + math.exp(-k * (y - m))); z = 0.0; e, c = [], []
            for y in YRS:
                if y == 2027: z = g.gauss(0, .05)
                elif y > 2027: z = .8 * z + g.gauss(0, .05 * .6)
                d = (1 - w) * births(y) + w * proj(y); G = (L(y) - L(2026)) / (L(2040) - L(2026))
                v = (d * (1 + P * (y - 2026) / 14) * (1 - s_ * G) + a * max(0, (y - 2027) / 13)) * math.exp(z)
                e.append(v); c.append(v * (1 - t_ * min(1, (y - 2026) / 4) + t_ * r_ * max(0, (y - 2030) / 10)))
            out[s].append(e); comp.append(c)
    return out, comp
def pct(rows, j, q): v = sorted(r[j] for r in rows); return v[int(q * (len(v) - 1))]
def compare(name, file, res, comp):
    allr = sum(res.values(), []); worst = (0, "")
    for j, r in enumerate(csv.DictReader(open(R.parent / "generated" / file, newline=""))):
        pairs = [("entrants_median", pct(allr, j, .5)), ("p10", pct(allr, j, .1)), ("p90", pct(allr, j, .9))] + [(s, pct(res[s], j, .5)) for s in S]
        if "computing_median" in r: pairs += [("computing_median", pct(comp, j, .5)), ("computing_p10", pct(comp, j, .1)), ("computing_p90", pct(comp, j, .9))]
        for k, v in pairs: worst = max(worst, (abs(v - float(r[k])) * 100, f"{k} {r['year']}"))
    print(f"{name}: largest difference {worst[0]:.2f} points ({worst[1]})")
compare("Greece", "forecast.csv", *run(lambda y: b["EL", y-18] / b["EL", 2008], lambda y: p["EL", y+1] / p["EL", 2027], False))
compare("China", "china.csv", *run(lambda y: u["China", y-18, "births"] / u["China", 2008, "births"], lambda y: u["China", y+1, "age18"] / u["China", 2027, "age18"], True))
pop = lambda y, a, z: sum(u["China", y, f"age{k}"] for k in range(a, z + 1)) / 1000
print("China 18-22 on 31 Dec, UN (study reported by Caixin: 79.4 in 2025, peak 91.26 in 2034, -30.83% 2035-40):",
      {y: round(pop(y + 1, 18, 22), 1) for y in range(2025, 2041)}, f"fall 2035-40 {100*(1-pop(2041,18,22)/pop(2036,18,22)):.1f}%")
print("China 18-21, UN, Jan 2036:", round(pop(2036, 18, 21), 1))

# table of the tests: probability of fewer than 40 thousand Greek entrants and median of 2040, with other weights
gr = (lambda y: b["EL", y-18] / b["EL", 2008], lambda y: p["EL", y+1] / p["EL", 2027])
rows = {l.split("&")[0].strip(): [x.strip() for x in l.split("&")] for l in open(R.parent / "generated" / "robust_table.tex")}
for n, W in (("Base case, weights 20/55/25", None), ("Weights 15/45/40", dict(renewal=.15, drift=.45, erosion=.40)), ("Weights 40/40/20", dict(renewal=.40, drift=.40, erosion=.20))):
    e = [x[-1] * 63.6 for r in run(*gr, False, n=40000, seed=11, weights=W)[0].values() for x in r]
    print(f"{n}: median {sorted(e)[len(e)//2]:.1f} (table {rows[n][1]}), below 40: {100*sum(v < 40 for v in e)/len(e):.0f}% (table {rows[n][4]}%)")
