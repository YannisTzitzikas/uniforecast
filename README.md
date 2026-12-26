# uniforecast

A dated and testable forecast of the number of new university students to 2040, for Greece and China, and a small model that you can use for **your own country, region or university**.

It accompanies the article *Demography or AI? A Method for Testable Long-Range Forecasts, Applied to University Entrants to 2040* (Y. Tzitzikas, 2026, manuscript).

![Forecast of entrants to Greek public universities](docs/greece.png)

## Read this first

- The number of young people is largely known: those who will enter in 2040 are already born.
- The effect of AI is **not** known. It enters as three scenarios (Renewal, Drift, Erosion) whose values and weights are **the author's judgement**, not estimates.
- The medians change little under other assumptions. The probabilities of extreme outcomes change a lot: see `generated/robust_table.tex`.

## Try it in the browser

Download the repository and open `gui/index.html`. It needs no installation and no internet connection, and it sends nothing anywhere. Give your own numbers, or start from Greece, China or Italy, and see at once:

- the full forecast next to demography only (the size of the generations changes, participation stays as it is), for every year,
- the median of each scenario,
- the probability of any statement of the form "fewer than X entrants in year Y".

"Save my values" writes the two files that `model/uniforecast.py` reads, and the page can open such files too. The page uses its own random draws, so its numbers can differ slightly from those of the Python program (`tests/test_gui.py` allows 0.5% of the entrants of the first year). After changing a configuration in `model/configs`, run `python gui/embed_examples.py`.

## Install

The rest needs Python.

Python 3.10 or later.

```
pip install -r model/requirements.txt
```

## Make your own forecast with Python

1. Copy `model/configs/template.json` and `model/configs/template_cohort.csv`.
2. In the CSV file, give the size of the entry cohort for each year. Two series are better than one: without and with migration.
3. In the JSON file, set the name of your cohort file, the entrants of the first year and, for each scenario, a weight and three values (lowest, most probable, highest):

| Key | Meaning |
|---|---|
| `part` | change of participation by the last year, for reasons other than AI |
| `subst` | share of would-be entrants who choose something else |
| `new` | adults and international students, as a share of the entrants of the first year |
| `weight` | probability of the scenario; the weights add up to 1 |

4. Run:

```
python model/uniforecast.py model/configs/yourfile.json
```

The scenario values in the template are those of Greece. They only show the format; replace them with your own. The optional keys `trough` and `recov` (demand for computing) are used only by `forecast.py`.

## Reproduce the paper

```
python model/forecast.py     # all numbers, tables and figures of the paper
python model/check.py        # independent second implementation, compared with the first
python model/discrimination.py          # when the evidence can tell the forecast from the benchmark
python model/robust_discrimination.py   # the same under other assumptions, and other benchmarks
python model/running_example.py         # the small running example of the article (invented numbers) and its figure
pip install pytest
python -m pytest -q
```

## Score the forecast

`model/statements.csv` has 20 statements with a date, a probability and a definition (some fields contain LaTeX). When outcomes are known, write a file with the columns `id,outcome` (1, 0, void or empty), optionally one with `country,year,entrants`, and run:

```
python model/score.py outcomes_statements.csv outcomes_entrants.csv
```

The forecast of version 1.0 is frozen. Later forecasts get a new version number and are scored separately.

## Files

| Folder | Content |
|---|---|
| `model/` | the programs, the data, the configurations and the statements |
| `generated/`, `figures/` | output of `forecast.py`; do not edit by hand |
| `gui/` | the forecast as a page for the browser |
| `tests/` | the configurations reproduce the published forecast, and the page agrees with the Python program (needs Node.js) |

![Entry cohorts by country, 2026 = 100](docs/cohorts.png)

## Licence and citation

Code: Apache License 2.0. Statements, configurations, tables and figures: CC BY 4.0. The demographic data come from Eurostat and the United Nations and keep their own terms. Details are in [NOTICE](NOTICE). Version 1.0 is archived at Zenodo: [https://doi.org/10.5281/zenodo.25669144](https://doi.org/10.5281/zenodo.25669144). To cite, see [CITATION.cff](CITATION.cff).
