"""Run from the root folder: python -m pytest -q"""
import csv, json, sys
from pathlib import Path
import pytest
R = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(R / "model"))
import uniforecast as uf

def rows(p): return list(csv.DictReader(open(p, newline="", encoding="utf8")))
def cfg(n): return json.load(open(R / "model" / "configs" / f"{n}.json", encoding="utf8"))

@pytest.mark.parametrize("name,published,digits", [("greece", "forecast", 63.6), ("china", "china", 10.7082)])
def test_configuration_reproduces_the_published_forecast(name, published, digits):
    for a, b in zip(uf.run(cfg(name), R / "model" / "configs"), rows(R / "generated" / f"{published}.csv"), strict=True):
        assert a["year"] == int(b["year"])
        for k, l in (("median", "entrants_median"), ("p10", "p10"), ("p90", "p90"), ("Erosion", "erosion")):
            assert a[k] / digits == pytest.approx(float(b[l]), abs=1e-4)

def test_without_drivers_and_shocks_the_forecast_is_the_cohort():
    c = cfg("greece"); z = [-1e-9, 0, 1e-9]
    c.update(shock_sd=0, draws=2000, scenarios={"none": dict(weight=1.0, part=z, subst=z, new=z)})
    d = rows(R / "model" / "configs" / "greece_cohort.csv")
    for r, x in zip(uf.run(c, R / "model" / "configs"), d, strict=True):
        lo, hi = sorted((float(x["cohort"]), float(x["cohort_with_migration"])))
        assert lo * 63.6 - 1e-3 <= r["p10"] <= r["p90"] <= hi * 63.6 + 1e-3

def test_weights_must_add_up_to_one():
    c = cfg("template"); c["scenarios"]["Drift"]["weight"] = .9
    with pytest.raises(SystemExit): uf.run(c, R / "model" / "configs")
