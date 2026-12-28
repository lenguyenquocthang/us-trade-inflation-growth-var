# Reproducing the results

```bash
pip install -r requirements.txt
python run.py --data ../data/us_macro_1970_2021.csv --out results   # writes results/var_results.json
python make_figures.py                                             # writes results/figures/
```

`run.py` covers unit-root tests, lag selection, VAR(1) estimation, Granger tests (F, HC3 and subsamples), impulse responses with 5,000 residual bootstrap draws (seed 2021), three variance decompositions, residual diagnostics, Johansen tests, forecasts and the out-of-sample comparison.
