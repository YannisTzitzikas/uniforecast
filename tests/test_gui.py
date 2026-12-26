"""The browser version (gui/index.html) against the Python model. Needs Node.js; skipped without it."""
import csv, json, re, shutil, subprocess, sys
from pathlib import Path
import pytest
R = Path(__file__).resolve().parent.parent; sys.path[:0] = [str(R / "model"), str(R / "gui")]
import uniforecast as uf, embed_examples
HTML = (R / "gui" / "index.html").read_text(encoding="utf8"); MODEL = re.search(r'<script id="model">(.*?)</script>', HTML, re.S)[1]
pytestmark = pytest.mark.skipif(not shutil.which("node"), reason="Node.js is not installed")
def node(code, tmp_path):
    f = tmp_path / "t.js"; f.write_text(MODEL + "\nconst put = x => console.log(JSON.stringify(x));\n" + code, encoding="utf8")
    r = subprocess.run(["node", str(f)], capture_output=True, encoding="utf8"); assert r.returncode == 0, r.stderr; return json.loads(r.stdout)

def test_embedded_examples_are_the_configurations():
    assert json.loads(re.search(r"/\*EXAMPLES\*/(.*);", HTML)[1]) == embed_examples.examples()

def test_same_forecast_and_benchmark_as_python(tmp_path):
    out = node("put(EXAMPLES.slice(0, 2).map(x => { const c = fromConfig(x.config, x.csv); return {errors: check(c), rows: forecast(c, 100000).rows}; }))", tmp_path)
    q = {(r["country"], int(r["year"])): r for r in csv.DictReader(open(R / "generated" / "quantiles.csv", newline=""))}
    for o, name, first, n in zip(out, ("greece", "china"), (63.6, 10.7082), ("Greece", "China")):
        assert o["errors"] == []; py = uf.run(json.loads((R / "model" / "configs" / f"{name}.json").read_text()), R / "model" / "configs")
        for a, b in zip(o["rows"], py, strict=True):
            for x, y in zip([a["median"], a["p10"], a["p90"], *a["scen"]], [b[k] for k in ("median", "p10", "p90", "Renewal", "Drift", "Erosion")], strict=True): assert abs(x - y) / first < .005, (name, a["year"], x, y)
            if a["year"] > 2026:
                for x, k in ((a["n50"], "bench_p50"), (a["n10"], "bench_p10"), (a["n90"], "bench_p90")): assert abs(x - float(q[n, a["year"]][k])) / first < .005, (name, a["year"], k)

def test_probability_of_a_statement(tmp_path):
    a, b = node("const c = fromConfig(EXAMPLES[0].config, EXAMPLES[0].csv); put(forecast(c, 100000).prob(2040, 40))", tmp_path)
    assert a == pytest.approx(.42, abs=.015) and b == pytest.approx(.07, abs=.015)

def test_cohort_can_be_pasted_in_several_forms(tmp_path):
    want = [[2026, 100, 100], [2027, 98.5, 99.5]]
    for t in ("year,a,b\n2026,100,100\n2027,98.5,99.5", "2026\t100\t100\n2027\t98,5\t99,5", "2026;100;100\n2027;98,5;99,5\n", "2026, 100, 100\n2027, 98.5, 99.5", "2026 100 100\n2027 98.5 99.5"):
        assert node(f"put(parseCohort({json.dumps(t)}))", tmp_path) == {"rows": want, "bad": []}, t
    assert node('put(parseCohort("2026,5\\n2027,x\\n2028,-1"))', tmp_path) == {"rows": [[2026, 5, 5]], "bad": [2, 3]}

def test_wrong_values_are_refused(tmp_path):
    e = node("const c = fromConfig(EXAMPLES[0].config, EXAMPLES[0].csv); c.scenarios[0].weight = .5; c.scenarios[1].subst = [.3, .1, .2]; c.e0 = NaN; c.cohort.splice(3, 1); put(check(c))", tmp_path)
    assert len(e) == 4 and "130%" in e[-1]

def test_saved_values_run_in_python(tmp_path):
    k = node("const c = fromConfig(EXAMPLES[0].config, EXAMPLES[0].csv); c.scenarios[0].subst = [0, 0, 0]; c.scenarios[1].new = [.1, .1, .1]; put({...toConfig(c, 'x'), js: forecast(c, 100000).rows[14].median})", tmp_path)
    (tmp_path / "x_cohort.csv").write_text(k["csv"]); assert uf.run(k["json"], tmp_path)[-1]["median"] == pytest.approx(k["js"], abs=.35)
