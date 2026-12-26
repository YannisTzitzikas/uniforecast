"""Scores the forecast against what happened.  Run: python model/score.py outcomes_statements.csv [outcomes_entrants.csv]
outcomes_statements.csv: columns id, outcome (1 true, 0 false, empty: not yet resolved, void: excluded)
outcomes_entrants.csv:   columns country (Greece, China), year, entrants (thousand, million)
Brier score (f - o)^2, lower is better, against two benchmarks fixed in 2026: always 50%, and demography only.
Quantile (pinball) loss of the 10%, 50% and 90% quantiles and coverage of the 80% intervals for the yearly numbers."""
import csv, sys
from pathlib import Path
GEN = Path(__file__).resolve().parent.parent / "generated"
rd = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf8")))
mean = lambda x: sum(x) / len(x)
if len(sys.argv) < 2: raise SystemExit(__doc__)
S = {r["id"]: r for r in rd(GEN / "statements_scoring.csv")}; O = {r["id"]: r["outcome"].strip() for r in rd(sys.argv[1])}
done = [(S[k], int(v)) for k, v in O.items() if v in ("0", "1")]; void = [k for k, v in O.items() if v == "void"]
print(f"resolved {len(done)} of {len(S)}; void: {', '.join(void) or 'none'}")
br = lambda col, xs: mean([(float(r[col]) - o) ** 2 for r, o in xs])
groups = [("all", done)] + [(d, [x for x in done if x[0]["dimension"] == d]) for d in ("Size", "Function", "Value")] + [("from the model", [x for x in done if x[0]["from_model"] == "1"])]
print(f"{'group':16}{'n':>4}{'Brier':>8}{'demography only':>17}{'always 50%':>12}{'skill vs 50%':>14}")
for n, xs in groups:
    if xs: b = br("probability", xs); print(f"{n:16}{len(xs):>4}{b:>8.3f}{br('benchmark_demography', xs):>17.3f}{.25:>12.3f}{1 - b/.25:>14.2f}")
if len(sys.argv) > 2:
    Q = {(r["country"], r["year"]): r for r in rd(GEN / "quantiles.csv")}
    pin = lambda x, v, t: (t if v >= x else t - 1) * (v - x)
    for c in ("Greece", "China"):
        xs = [(Q[c, r["year"]], float(r["entrants"])) for r in rd(sys.argv[2]) if r["country"] == c and (c, r["year"]) in Q]
        if xs:
            L = lambda pre: mean([mean([pin(float(r[pre + k]), v, t) for k, t in (("p10", .1), ("p50", .5), ("p90", .9))]) for r, v in xs])
            print(f"{c}: {len(xs)} years, quantile loss {L(''):.3f} (demography only {L('bench_'):.3f}), inside the 80% interval {100*mean([float(r['p10']) <= v <= float(r['p90']) for r, v in xs]):.0f}%")
