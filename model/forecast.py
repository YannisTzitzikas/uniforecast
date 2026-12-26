"""Forecast model of the paper "Universities in the Age of AI: A Dated and Testable Forecast to 2040".

Run:  python model/forecast.py      (needs numpy and matplotlib; takes a few seconds)
Reads model/data/*.csv (Eurostat, and UN World Population Prospects 2024 for countries outside Europe), writes generated/*.tex, generated/forecast.csv, figures/*.pdf.
Every number of the paper that comes from the model is written here, none is typed by hand.
"""
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import uniforecast as uf

ROOT = Path(__file__).resolve().parent.parent
GEN, FIG = ROOT / "generated", ROOT / "figures"
GEN.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
N, SEED, E0 = 200_000, 20261225, 63.6           # draws, seed, entrants of 2026 (thousands)
YEARS = np.arange(2026, 2041)

def read(name):
    with open(ROOT / "model" / "data" / f"{name}.csv", newline="") as f:
        return {(r["geo"], int(r["year"])): float(r["value"]) for r in csv.DictReader(f)}
births, obs18, proj18 = read("births"), read("age18_observed"), read("age18_projected")

# ---------------------------------------------------------------- 1. demography
# Who enters in autumn Y was mostly born in Y-18, so is aged 18 on 1 January Y+1.
def idx_births(g): return np.array([births[g, y - 18] / births[g, 2008] for y in YEARS])
def idx_proj(g):   return np.array([proj18[g, y + 1] / proj18[g, 2027] for y in YEARS])
Db, Dp = idx_births("EL"), idx_proj("EL")
# UN World Population Prospects 2024, medium variant (thousands): births of the year, persons aged 18 on 1 January
with open(ROOT / "model" / "data" / "wpp2024.csv", newline="") as f:
    WPP = {(r["location"], int(r["year"]), r["series"]): float(r["value"]) for r in csv.DictReader(f)}
def un_births(g): return np.array([WPP[g, y - 18, "births"] / WPP[g, 2008, "births"] for y in YEARS])
def un_proj(g):   return np.array([WPP[g, y + 1, "age18"] / WPP[g, 2027, "age18"] for y in YEARS])
Cb, Cp = un_births("China"), un_proj("China")
E0_CN = 5.0371 + 0.1541 + 5.5170                # China: undergraduate, vocational undergraduate, vocational college;
                                                # entrants of 2025 (millions), used as the level of 2026

# ---------------------------------------------------------------- 2. scenarios
# (low, mode, high) of triangular distributions: the author's judgement, not estimates.
SC = {
 "Renewal": dict(weight=.20, part=(.00, .05, .10),   subst=(.00, .02, .06), new=(.05, .12, .20),
                 trough=(.00, .05, .12), recov=(.8, 1.0, 1.4)),
 "Drift":   dict(weight=.55, part=(-.05, .00, .05),  subst=(.04, .10, .18), new=(.00, .03, .07),
                 trough=(.08, .18, .30), recov=(.2, .5, .8)),
 "Erosion": dict(weight=.25, part=(-.10, -.05, .00), subst=(.15, .25, .40), new=(.00, .01, .02),
                 trough=(.20, .35, .50), recov=(.0, .1, .3)),
}
# China: other participation ranges (a policy of expansion); all other parameters as above
PART_CN = {"Renewal": (.05, .15, .25), "Drift": (.00, .10, .20), "Erosion": (-.10, .00, .10)}
STAFF = 25                                      # teaching staff of the department of the running example

rng = np.random.default_rng(SEED)
res = uf.mixture(SC, N, rng, Db, Dp, YEARS)
allE = np.vstack([r[0] for r in res.values()]); allC = np.vstack([r[1] for r in res.values()])
par = {k: np.concatenate([r[2][k] for r in res.values()]) for k in ("w", "part", "subst", "new", "mid")}
rng_cn = np.random.default_rng(SEED + 1)        # own generator, so that the Greek results do not depend on China
SC_CN = {s: {**p, "part": PART_CN[s]} for s, p in SC.items()}
res_cn = uf.mixture(SC_CN, N, rng_cn, Cb, Cp, YEARS)
allCN = np.vstack([r[0] for r in res_cn.values()])
par_cn = {k: np.concatenate([r[2][k] for r in res_cn.values()]) for k in ("w", "part", "subst", "new")}
q = lambda a, x: np.percentile(a, x, axis=0)
i = lambda y: y - 2026
prob = lambda y, lo, hi: float(np.mean((allE[:, i(y)] * E0 >= lo) & (allE[:, i(y)] * E0 < hi)))

# ---------------------------------------------------------------- 3. outputs
med, lo, hi = q(allE, 50), q(allE, 10), q(allE, 90)
sm = {s: q(r[0], 50) for s, r in res.items()}
cm = {s: q(r[1], 50) for s, r in res.items()}
cmed, clo, chi = q(allC, 50), q(allC, 10), q(allC, 90)
eu = idx_proj("EU27_2020"); eub = idx_births("EU27_2020")

with open(GEN / "forecast.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["year", "births_index", "eurostat_index", "entrants_median", "p10", "p90",
                "renewal", "drift", "erosion", "computing_median", "computing_p10", "computing_p90"])
    for k, y in enumerate(YEARS):
        w.writerow([y] + [round(float(v), 4) for v in (Db[k], Dp[k], med[k], lo[k], hi[k], sm["Renewal"][k],
                   sm["Drift"][k], sm["Erosion"][k], cmed[k], clo[k], chi[k])])

h = lambda v: f"{100*v:.0f}"
t = lambda v: f"{E0*v:.1f}"
with open(GEN / "yearly_table.tex", "w") as f:
    for k, y in enumerate(YEARS):
        f.write(f"{y} & {h(Db[k])} & {h(Dp[k])} & {t(med[k])} & {t(lo[k])}--{t(hi[k])} & {t(sm['Renewal'][k])} & "
                f"{t(sm['Drift'][k])} & {t(sm['Erosion'][k])} & {h(cmed[k])} & {h(clo[k])}--{h(chi[k])} \\\\ \\hline\n")
names = [("EL","Greece"),("IT","Italy"),("ES","Spain"),("PL","Poland"),("FR","France"),("DE","Germany"),("SE","Sweden"),("EU27_2020","EU-27")]
with open(GEN / "countries_table.tex", "w") as f:
    for g, n in names:
        a, b = idx_births(g), idx_proj(g)
        r = [obs18[g, y] / births[g, y - 19] for y in range(2010, 2026) if (g, y) in obs18 and (g, y - 19) in births]
        imp = proj18[g, 2041] / births[g, 2022]
        f.write(f"{n} & {h(b[i(2030)])} & {h(b[i(2035)])} & {h(b[i(2040)])} & {h(a[i(2040)])} & {min(r):.2f}--{max(r):.2f} & {r[-1]:.2f} & {imp:.2f} \\\\ \\hline\n")

cn, cnlo, cnhi = q(allCN, 50), q(allCN, 10), q(allCN, 90)
cs = {s: q(r[0], 50) for s, r in res_cn.items()}
c1 = lambda v: f"{E0_CN*v:.1f}"
with open(GEN / "china_table.tex", "w") as f:
    for k, y in enumerate(YEARS):
        f.write(f"{y} & {h(Cb[k])} & {h(Cp[k])} & {c1(cn[k])} & {c1(cnlo[k])}--{c1(cnhi[k])} & {c1(cs['Renewal'][k])} & {c1(cs['Drift'][k])} & {c1(cs['Erosion'][k])} \\\\ \\hline\n")
with open(GEN / "china.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["year", "births_index", "un_index", "entrants_median", "p10", "p90", "renewal", "drift", "erosion"])
    for k, y in enumerate(YEARS): w.writerow([y] + [round(float(v), 4) for v in (Cb[k], Cp[k], cn[k], cnlo[k], cnhi[k], cs["Renewal"][k], cs["Drift"][k], cs["Erosion"][k])])
WORLD = [("China","China"),("Japan","Japan"),("Republic of Korea","South Korea"),("India","India"),("United States of America","United States"),("Sub-Saharan Africa","Sub-Saharan Africa"),("World","World")]
with open(GEN / "world_table.tex", "w") as f:
    for g, n in WORLD:
        b = un_proj(g); pk = int(YEARS[np.argmax(b)])
        f.write(f"{n} & {WPP[g, 2027, 'age18']/1000:.1f} & {h(b[i(2030)])} & {h(b[i(2035)])} & {h(b[i(2040)])} & {pk} \\\\ \\hline\n")

# sensitivity: one driver at a time, over its 10th-90th percentile in the whole mixture,
# the other drivers at their overall medians and no shock
ref = {k: float(np.median(v)) for k, v in par.items()}
def point(Db=Db, Dp=Dp, ref=ref, **kw):
    v = {**ref, **kw}
    D = Db[-1] * (1 - v["w"]) + Dp[-1] * v["w"]
    return float(D * (1 + v["part"]) * (1 - v["subst"]) + v["new"])
sens = []
for key, lab in (("subst", "Substitution"), ("w", "Child migration"), ("new", "New audiences"), ("part", "Participation")):
    a, b = np.percentile(par[key], [10, 90]); sens.append((lab, point(**{key: a}), point(**{key: b})))

m = {}
for s in SC: m[f"{s}Forty"] = t(sm[s][-1]); m[f"{s}FortyIdx"] = h(sm[s][-1]); m[f"{s}Thirty"] = t(sm[s][i(2030)]); m[f"{s}CompForty"] = h(cm[s][-1])
for nme, y in (("Thirty", 2030), ("ThirtyTwo", 2032), ("ThirtyFive", 2035), ("Forty", 2040)):
    m[f"Med{nme}"], m[f"Lo{nme}"], m[f"Hi{nme}"] = t(med[i(y)]), t(lo[i(y)]), t(hi[i(y)])
    m[f"MedIdx{nme}"] = h(med[i(y)]); m[f"LoIdx{nme}"] = h(lo[i(y)]); m[f"HiIdx{nme}"] = h(hi[i(y)])
    m[f"Births{nme}"], m[f"Euro{nme}"], m[f"EU{nme}"] = h(Db[i(y)]), h(Dp[i(y)]), h(eu[i(y)])
    m[f"Comp{nme}"], m[f"CompLo{nme}"], m[f"CompHi{nme}"] = h(cmed[i(y)]), h(clo[i(y)]), h(chi[i(y)])
pc = lambda v: "<1" if v < .005 else ">99" if v > .995 else f"{100*v:.0f}"
m["PThirtyFifty"] = pc(prob(2030, 0, 50)); m["PThirtyFiveFortyFive"] = pc(prob(2035, 0, 45)); m["PFortyThirtyTwo"] = pc(prob(2040, 0, 32))
m["PThirtyTwoFiftyFive"] = pc(prob(2032, 0, 55)); m["PFortyForty"] = pc(prob(2040, 0, 40)); m["PThirtyFiveFifty"] = pc(prob(2035, 0, 50))
m["PFortyBelowToday"] = pc(prob(2040, 0, E0)); m["PThirtySixty"] = pc(prob(2030, 0, 60))
m["PCompThirty"] = pc(float(np.mean(allC[:, i(2030)] < .8)))
m["Entrants"] = f"{E0:.1f}"
# share of the 2040 fall that remains if AI, participation and new audiences are switched off (w at its median)
m["DemoShare"] = h((1 - point(part=0, subst=0, new=0)) / (1 - med[-1]))
word = {"Child migration": "Migr", "Substitution": "Subst", "New audiences": "New", "Participation": "Part"}
for l, a, b in sens: m[f"Sens{word[l]}Lo"], m[f"Sens{word[l]}Hi"], m[f"Sens{word[l]}Range"] = t(a), t(b), f"{E0*abs(a-b):.1f}"
# China
for nme, y in (("Thirty", 2030), ("ThirtyFour", 2034), ("ThirtyFive", 2035), ("Forty", 2040)):
    m[f"CN{nme}"], m[f"CNLo{nme}"], m[f"CNHi{nme}"] = c1(cn[i(y)]), c1(cnlo[i(y)]), c1(cnhi[i(y)])
    m[f"CNIdx{nme}"], m[f"CNcoh{nme}"], m[f"CNb{nme}"] = h(cn[i(y)]), h(Cp[i(y)]), h(Cb[i(y)])
for s in SC: m[f"CN{s}Forty"], m[f"CN{s}Peak"], m[f"CN{s}FortyIdx"] = c1(cs[s][-1]), c1(cs[s].max()), h(cs[s][-1])
m["CNEntrants"] = f"{E0_CN:.1f}"; m["CNPeakYear"] = str(int(YEARS[np.argmax(cn)])); m["CNPeak"] = c1(cn.max())
m["CNcohPeakYear"] = str(int(YEARS[np.argmax(Cp)])); m["CNcohPeak"] = h(Cp.max())
m["CNDrop"] = h(1 - cn[-1] / cn[i(2034)])
m["CNPThirtyFourUp"] = pc(float(np.mean(allCN[:, i(2034)] > 1))); m["CNPFortyDown"] = pc(float(np.mean(allCN[:, -1] < 1))); m["CNPFortyEight"] = pc(float(np.mean(allCN[:, -1] * E0_CN < 8)))
m["CNShare"] = h(E0_CN * 1000 / WPP["China", 2027, "age18"])
ref_cn = {k: float(np.median(v)) for k, v in par_cn.items()}
for key, lab in (("subst", "Subst"), ("part", "Part"), ("new", "New"), ("w", "Migr")):
    a, b = np.percentile(par_cn[key], [10, 90]); m[f"CNSens{lab}"] = f"{E0_CN*abs(point(Cb, Cp, ref_cn, **{key: a}) - point(Cb, Cp, ref_cn, **{key: b})):.1f}"
c1822 = lambda y: sum(WPP["China", y + 1, f"age{a}"] for a in range(18, 23)) / 1000
m["CNStudyA"], m["CNStudyB"] = f"{c1822(2025):.1f}", f"{max(c1822(y) for y in range(2025, 2041)):.1f}"
m["CNStudyYear"] = str(max(range(2025, 2041), key=c1822)); m["CNStudyDrop"] = h(1 - c1822(2040) / c1822(2035))
for g, k in (("China","China"),("Republic of Korea","Korea"),("Japan","Japan"),("United States of America","US"),("India","India"),("Sub-Saharan Africa","Africa"),("World","World")): m[f"W{k}"] = h(un_proj(g)[-1])
m["EUBirthsForty"] = h(eub[-1])
m["EuroUN"] = h(un_proj("Greece")[-1])

# ---------------------------------------------------------------- 3b. what the results depend on
SHORT = {"Renewal": "R", "Drift": "D", "Erosion": "E"}
def summary(gr, cnr, wgr=None, wcn=None):
    """Median, 80% interval and probabilities of 2040 (and 2035) for both countries; wgr, wcn: weights of the draws."""
    a, b = gr * E0, cnr * E0_CN; wa = np.ones(len(a)) if wgr is None else wgr; wb = np.ones(len(b)) if wcn is None else wcn
    P = lambda x, w: float(np.sum(w * x) / np.sum(w))
    return dict(g=uf.wquantile(a[:, -1], wa, (.5, .1, .9)), g60=P(a[:, i(2030)] < 60, wa), g50=P(a[:, i(2035)] < 50, wa), g40=P(a[:, -1] < 40, wa),
                c=uf.wquantile(b[:, -1], wb, (.5, .1, .9)), up=P(b[:, i(2034)] > E0_CN, wb), c8=P(b[:, -1] < 8, wb))
def reweight(W):
    f = lambda rs: np.concatenate([np.full(len(r[0]), W[k] / SC[s]["weight"]) for k, (s, r) in enumerate(rs.items())])
    return summary(allE, allCN, f(res), f(res_cn))
def again(sc=SC, sc_cn=SC_CN, **kw):
    f = lambda c, sd, A, B: np.vstack([r[0] for r in uf.mixture(c, N, np.random.default_rng(sd), A, B, YEARS, **kw).values()])
    return summary(f(sc, SEED, Db, Dp), f(sc_cn, SEED + 1, Cb, Cp))
CORR = [[1, -.5, .5], [-.5, 1, -.5], [.5, -.5, 1]]   # participation, substitution, new audiences: good and bad news come together
zero = (-1e-9, 0, 1e-9); NOAI = {"none": dict(weight=1.0, part=zero, subst=zero, new=zero)}
base = summary(allE, allCN)
wt = [("40/40/20", (.40, .40, .20)), ("30/40/30", (.30, .40, .30)), ("33/33/33", (1/3, 1/3, 1/3)), ("15/45/40", (.15, .45, .40)), ("10/80/10", (.10, .80, .10))]
TESTS = [("Base case, weights 20/55/25", base)] + [(f"Weights {n}", reweight(W)) for n, W in wt] + [
         ("Drivers correlated within scenarios", again(corr=CORR)), ("Uniform instead of triangular", again(dist="uniform")),
         ("Beta-PERT instead of triangular", again(dist="pert")), ("Ranges 50\\% wider", again(widen=1.5)), ("Shock of 10\\% instead of 5\\%", again(shock_sd=.10))]
LOWS = (.08, .15, .25); soft = lambda c: {k: {**v, "subst": LOWS} if k == "Erosion" else v for k, v in c.items()}
TESTS.append(("Erosion with $s$ = 8, 15, 25\\%", again(soft(SC), soft(SC_CN))))
demo = again(NOAI, NOAI)
with open(GEN / "robust_table.tex", "w") as f:
    for n, v in TESTS + [("Demography only ($p=s=a=0$)", demo)]:
        f.write(f"{n} & {v['g'][0]:.1f} & {v['g'][1]:.1f}--{v['g'][2]:.1f} & {100*v['g50']:.0f} & {100*v['g40']:.0f} & {v['c'][0]:.1f} & {v['c'][1]:.1f}--{v['c'][2]:.1f} & {100*v['c8']:.0f} \\\\ \\hline\n")
rg = lambda k, z=None: [v[k] if z is None else v[k][z] for _, v in TESTS]
m["RobMedLo"], m["RobMedHi"] = f"{min(rg('g', 0)):.1f}", f"{max(rg('g', 0)):.1f}"
m["RobPLo"], m["RobPHi"] = pc(min(rg("g40"))), pc(max(rg("g40"))); m["RobSixtyLo"], m["RobSixtyHi"] = pc(min(rg("g60"))), pc(max(rg("g60")))
m["RobCNLo"], m["RobCNHi"] = f"{min(rg('c', 0)):.1f}", f"{max(rg('c', 0)):.1f}"; m["RobCNPLo"], m["RobCNPHi"] = pc(min(rg("c8"))), pc(max(rg("c8")))
other = [v for n, v in TESTS if not n.startswith(("Weights", "Erosion"))]; m["RobShapeLo"], m["RobShapeHi"] = pc(min(v["g40"] for v in other)), pc(max(v["g40"] for v in other))
T = dict(TESTS); m["RobSoftP"], m["RobSoftMed"] = pc(T["Erosion with $s$ = 8, 15, 25\\%"]["g40"]), f"{T['Erosion with $s$ = 8, 15, 25\\%']['g'][0]:.1f}"
adm = [float(x["admitted"]) for x in csv.DictReader(open(ROOT / "model" / "data" / "greek_admissions.csv"))]; ch = np.diff(adm) / adm[:-1] * 100
m["AdmSd"], m["AdmSdQuiet"], m["AdmBreak"] = f"{ch.std(ddof=1):.1f}", f"{np.delete(ch, 1).std(ddof=1):.1f}", f"{-ch[1]:.0f}"; m["AdmMax"] = f"{abs(ch[2:]).max():.1f}"
m["RobErosionP"], m["RobRenewalP"] = pc(T["Weights 15/45/40"]["g40"]), pc(T["Weights 40/40/20"]["g40"])
m["RobErosionMed"], m["RobRenewalMed"] = f"{T['Weights 15/45/40']['g'][0]:.1f}", f"{T['Weights 40/40/20']['g'][0]:.1f}"
m["DemoMed"], m["DemoLo"], m["DemoHi"], m["DemoP"] = f"{demo['g'][0]:.1f}", f"{demo['g'][1]:.1f}", f"{demo['g'][2]:.1f}", pc(demo["g40"]); m["DemoCN"] = f"{demo['c'][0]:.1f}"
# the demographic share under other choices: weight of the migration series, and scenario median instead of the overall median
fall = 1 - med[-1]; dfall = lambda w: 1 - (Db[-1] * (1 - w) + Dp[-1] * w)
m["DemoFall"], m["TotalFall"] = f"{E0*dfall(.5):.1f}", f"{E0*fall:.1f}"; m["DemoFallPct"], m["TotalFallPct"] = h(dfall(.5)), h(fall)
m["DemoShareBirths"], m["DemoShareEuro"] = h(dfall(0) / fall), h(dfall(1) / fall)
for s in SC: m[f"DemoShare{s}"] = h(dfall(.5) / (1 - sm[s][-1]))
cc = np.corrcoef([par["part"], par["subst"], par["new"]]); m["CorrPS"], m["CorrPN"], m["CorrSN"] = (f"${v:.2f}$" for v in (cc[0, 1], cc[0, 2], cc[1, 2]))
m["RenewalHiForty"] = t(np.percentile(res["Renewal"][0][:, -1], 90)); m["PRenewalAbove"] = pc(float(np.mean(res["Renewal"][0][:, -1] > 1)))

# statements: probabilities, the benchmark "demography only", expected Brier scores
bmE = np.vstack([r[0] for r in uf.mixture(NOAI, N, np.random.default_rng(SEED), Db, Dp, YEARS).values()]); bmC = np.vstack([r[0] for r in uf.mixture(NOAI, N, np.random.default_rng(SEED + 1), Cb, Cp, YEARS).values()])
def pmodel(key, gr, cnr):
    c, y, v = key.split(":"); x = gr[:, i(int(y))] * E0 if c == "GR" else cnr[:, i(int(y))] * E0_CN
    return float(np.mean(x > E0_CN if v == "up" else x < float(v)))
ST = list(csv.DictReader(open(ROOT / "model" / "statements.csv", newline="", encoding="utf8")))
for x in ST:
    x["m"] = ":" in x["probability"]
    x["f"] = round(pmodel(x["probability"], allE, allCN), 2) if x["m"] else float(x["probability"]) / 100
    x["b"] = round(pmodel(x["probability"], bmE, bmC), 2) if x["m"] else .5
with open(GEN / "statements_table.tex", "w", encoding="utf8") as f:
    for x in ST: f.write(f"{x['id']} & {x['dimension']} & {x['statement']} & {x['year']} & {100*x['f']:.0f}\\%{' (M)' if x['m'] else ''} & {x['source']} \\\\ \\hline\n")
with open(GEN / "definitions_table.tex", "w", encoding="utf8") as f:
    seen = {}
    for x in ST:
        d = x["definition"]
        if d == "As above.": d = f"As {seen[x['probability'][:2]]}."
        elif x["m"]: seen[x["probability"][:2]] = x["id"]
        f.write(f"{x['id']} & {d} \\\\ \\hline\n")
with open(GEN / "statements_scoring.csv", "w", newline="", encoding="utf8") as f:
    w = csv.writer(f); w.writerow(["id", "dimension", "year", "from_model", "probability", "benchmark_demography"])
    for x in ST: w.writerow([x["id"], x["dimension"], x["year"], int(x["m"]), x["f"], x["b"]])
eb = lambda xs: np.mean([x["f"] * (1 - x["f"]) for x in xs]); eb0 = lambda xs: np.mean([x["f"] * (1 - x["f"]) + (x["f"] - x["b"]) ** 2 for x in xs])
M = [x for x in ST if x["m"]]
m["NSt"], m["NStM"] = str(len(ST)), str(len(M)); m["EBrier"], m["EBrierM"], m["EBrierBench"] = f"{eb(ST):.2f}", f"{eb(M):.2f}", f"{eb0(M):.2f}"
for d in ("Size", "Function", "Value"): m[f"NSt{d}"] = str(sum(x["dimension"] == d for x in ST))
with open(GEN / "quantiles.csv", "w", newline="") as f:      # for score.py: forecast and benchmark, thousands (Greece) and millions (China)
    w = csv.writer(f); w.writerow(["country", "year", "p10", "p50", "p90", "bench_p10", "bench_p50", "bench_p90"])
    for c, a, b, L in (("Greece", allE, bmE, E0), ("China", allCN, bmC, E0_CN)):
        for k, y in enumerate(YEARS[1:], 1): w.writerow([c, y] + [round(float(v) * L, 3) for v in (*q(a[:, k], (10, 50, 90)), *q(b[:, k], (10, 50, 90)))])
# configurations of the reusable framework (uniforecast.py); the first two reproduce the forecasts of the paper
CFG = ROOT / "model" / "configs"; CFG.mkdir(exist_ok=True)
for nme, title, unit, lev, sc_, A, B, sd in (("greece", "Greece, public universities", "thousand entrants", E0, SC, Db, Dp, SEED), ("china", "China, undergraduate and vocational", "million entrants", E0_CN, SC_CN, Cb, Cp, SEED + 1),
        ("template", "Template: Italy with the scenario values of Greece (shows the format, not a forecast)", "index, first year = 100", 100, SC, idx_births("IT"), idx_proj("IT"), 1)):
    with open(CFG / f"{nme}_cohort.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["year", "cohort", "cohort_with_migration"]); w.writerows([int(y), repr(float(a)), repr(float(b))] for y, a, b in zip(YEARS, A, B))
    json.dump(dict(name=title, unit=unit, first_year=2026, last_year=2040, entrants_first_year=lev, cohort_file=f"{nme}_cohort.csv", draws=N, seed=sd,
                   shock_sd=uf.SHOCK_SD, shock_persistence=uf.SHOCK_RHO, scenarios={s: {k: v for k, v in p.items() if k in ("weight", "part", "subst", "new", *(("trough", "recov")))} for s, p in sc_.items()}),
              open(CFG / f"{nme}.json", "w", encoding="utf8"), indent=1)

# running example: department with 100 entrants, Drift with modal values and w = 0.5
xD = .5 * Db[-1] + .5 * Dp[-1]; xp, xs, xa = SC["Drift"]["part"][1], SC["Drift"]["subst"][1], SC["Drift"]["new"][1]
xt, xr = SC["Drift"]["trough"][1], SC["Drift"]["recov"][1]
xE = xD * (1 + xp) * (1 - xs) + xa; xF = 1 - xt * (1 - xr)
m["ExD"], m["ExE"], m["ExF"], m["ExC"] = f"{xD:.3f}", f"{xE:.3f}", f"{xF:.2f}", h(xE * xF)
for s in SC:
    m[f"Ex{s}Thirty"], m[f"Ex{s}ThirtyFive"] = h(cm[s][i(2030)]), h(cm[s][i(2035)])
    m[f"Ex{s}Ratio"] = f"{4*100*cm[s][-1]/STAFF:.0f}"
m["ExRatioNow"] = f"{400/STAFF:.0f}"
with open(GEN / "numbers.tex", "w") as f:
    for k, v in m.items(): f.write(f"\\newcommand{{\\n{k}}}{{{v.replace('<', '$<$').replace('>', '$>$')}}}\n")

with open(GEN / "numbers.tex", "a") as f:       # \nMed{2030} etc., used in the year-by-year table
    for k, y in enumerate(YEARS):
        f.write(f"\\expandafter\\def\\csname med{y}\\endcsname{{{t(med[k])}}}\\expandafter\\def\\csname cmp{y}\\endcsname{{{h(cmed[k])}}}\\expandafter\\def\\csname cn{y}\\endcsname{{{c1(cn[k])}}}\n")
    f.write("\\newcommand{\\nMed}[1]{\\csname med#1\\endcsname}\\newcommand{\\nChi}[1]{\\csname cn#1\\endcsname}\\newcommand{\\nCmp}[1]{\\csname cmp#1\\endcsname}\n")

# ---------------------------------------------------------------- 4. figures
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.5, "axes.edgecolor": "#bbbbbb", "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": .7, "axes.axisbelow": True, "pdf.fonttype": 42})

fig, axs = plt.subplots(3, 4, figsize=(6.6, 5.0), sharex=True, sharey=True)
panels = [(n, idx_proj(g), idx_births(g)) for g, n in names] + [(n, un_proj(g), un_births(g)) for g, n in
          (("China", "China"), ("Japan", "Japan"), ("India", "India"), ("World", "World"))]
for ax, (n, pr, bi) in zip(axs.flat, panels):
    ax.plot(YEARS, 100 * pr, color=BLUE, lw=1.8, label="official projection (with migration)")
    ax.plot(YEARS, 100 * bi, color=ORANGE, lw=1.8, ls=(0, (4, 1.5)), label="births only")
    ax.set_title(n, fontsize=8.5, loc="left"); ax.axhline(100, color="#999999", lw=.7); ax.set_ylim(45, 122); ax.set_xticks([2026, 2033, 2040])
    ax.grid(axis="x", visible=False)
hd, lb = axs[0, 0].get_legend_handles_labels()
fig.legend(hd, lb, loc="upper center", ncol=2, frameon=False); fig.supylabel("2026 = 100", fontsize=8.5, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .95)); fig.savefig(FIG / "cohorts.pdf"); plt.close(fig)

# all countries and regions in one plot: two cases, the extremes and the world in colour, the rest in grey, five European countries as a band
E_ = {n: 100 * idx_proj(g) for g, n in names}; U_ = {n: 100 * un_proj(g) for g, n in WORLD}
band = np.array([E_[n] for n in ("Italy", "Spain", "Poland", "France", "Sweden")]); PURPLE, GREY = "#8a63d2", "#8d9599"
show = [("Greece", E_["Greece"], BLUE, 2.8, "-"), ("China", U_["China"], ORANGE, 2.8, "-"), ("Sub-Saharan Africa", U_["Sub-Saharan Africa"], PURPLE, 1.8, "-"), ("World", U_["World"], INK, 1.8, (0, (4, 1.5))),
        ("Germany", E_["Germany"], GREY, 1.1, "-"), ("EU-27", E_["EU-27"], GREY, 1.1, (0, (4, 1.5))), ("Japan", U_["Japan"], GREY, 1.1, "-"), ("South Korea", U_["South Korea"], GREY, 1.1, "-"), ("India", U_["India"], GREY, 1.1, "-"), ("United States", U_["United States"], GREY, 1.1, "-")]
fig, ax = plt.subplots(figsize=(6.4, 4.0)); gap, ends = 4.6, sorted(show, key=lambda e: e[1][-1]); pos = [e[1][-1] for e in ends]
for _ in range(500):                              # push overlapping labels apart, symmetrically
    for k in range(len(pos) - 1):
        d = gap - (pos[k + 1] - pos[k])
        if d > 0: pos[k] -= d / 2; pos[k + 1] += d / 2
ax.fill_between(YEARS, band.min(0), band.max(0), color="#cfe0ee", alpha=.75, lw=0); ax.text(2026.3, 71, "shaded: range of Italy, Spain,\nPoland, France and Sweden", fontsize=8, color=INK2, va="top")
ax.axhline(100, color="#999999", lw=.7)
for (n, v, c, lw, ls), yl in zip(ends, pos):
    ax.plot(YEARS, v, color=c, lw=lw, ls=ls, zorder=4 if lw > 2 else 3 if lw > 1.5 else 2)
    ax.plot([2040.1, 2040.75], [v[-1], yl], color=c, lw=.7, clip_on=False)
    ax.text(2040.9, yl, f"{n}  {v[-1]:.0f}", va="center", fontsize=8, fontweight="bold" if lw > 2 else "normal", clip_on=False)
ax.set_xlim(2026, 2040.1); ax.set_xticks(range(2026, 2041, 2)); ax.set_ylim(45, 130); ax.set_ylabel("entry cohort, 2026 = 100"); ax.spines["bottom"].set_bounds(2026, 2040)
fig.tight_layout(); fig.savefig(FIG / "cohorts_all.pdf", bbox_inches="tight"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.5))
ax.fill_between(YEARS, E0 * lo, E0 * hi, color="#cccccc", alpha=.55, lw=0, label="80% interval, all scenarios")
for s, c, ls in (("Renewal", BLUE, "-"), ("Drift", AQUA, "-"), ("Erosion", ORANGE, "-")):
    ax.plot(YEARS, E0 * sm[s], color=c, lw=2, ls=ls, label=f"{s} (median)"); ax.text(2040.2, E0 * sm[s][-1], s, va="center", fontsize=8.5)
for y, a, b in ((2030, 45, 50), (2035, 40, 45), (2040, 30, 32)):
    ax.plot([y, y], [a, b], color=INK, lw=4, solid_capstyle="butt", label="public statements (see text)" if y == 2030 else None)
ax.set_xlim(2025.7, 2041.8); ax.set_ylim(20, 72); ax.set_ylabel("entrants per year (thousands)"); ax.set_xticks(range(2026, 2041, 2))
ax.legend(frameon=False, fontsize=7.5, loc="lower left"); fig.tight_layout(); fig.savefig(FIG / "entrants.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.4, 3.2))
ax.fill_between(YEARS, E0_CN * cnlo, E0_CN * cnhi, color="#cccccc", alpha=.55, lw=0, label="80% interval, all scenarios")
for s, c in (("Renewal", BLUE), ("Drift", AQUA), ("Erosion", ORANGE)):
    ax.plot(YEARS, E0_CN * cs[s], color=c, lw=2, label=f"{s} (median)"); ax.text(2040.2, E0_CN * cs[s][-1], s, va="center", fontsize=8.5)
ax.set_xlim(2025.7, 2041.8); ax.set_ylim(0, 15); ax.set_ylabel("entrants per year (millions)"); ax.set_xticks(range(2026, 2041, 2))
ax.legend(frameon=False, fontsize=7.5, loc="lower left"); fig.tight_layout(); fig.savefig(FIG / "china.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(6.0, 1.9))
sens.sort(key=lambda r: abs(r[1] - r[2])); base = E0 * point()
for k, (l, a, b) in enumerate(sens):
    x0, x1 = sorted((E0 * a, E0 * b)); ax.barh(k, x1 - x0, left=x0, height=.5, color=BLUE)
    ax.text(x0 - .25, k, f"{x0:.1f}", ha="right", va="center", fontsize=7.5); ax.text(x1 + .25, k, f"{x1:.1f}", ha="left", va="center", fontsize=7.5)
ax.axvline(base, color=INK, lw=1); ax.set_yticks(range(len(sens)), [r[0] for r in sens]); ax.set_xlim(32, 49)
ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True); ax.set_xlabel("entrants in 2040 (thousands)")
fig.tight_layout(); fig.savefig(FIG / "sensitivity.pdf"); plt.close(fig)

print("\n".join(f"{k} = {v}" for k, v in m.items()))
