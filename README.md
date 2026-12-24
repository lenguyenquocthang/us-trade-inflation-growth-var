# US Exports, Imports, Inflation and Growth: a VAR Study, 1970–2021

A vector autoregression for **US exports, imports, CPI inflation and GDP growth (annual, 1970–2021, World Bank)**, with robustness checks by period, variable ordering and out-of-sample forecasting. Part of my [quant portfolio](https://github.com/lenguyenquocthang/quant-portfolio).

**Pages:** [Landing](https://lenguyenquocthang.github.io/us-trade-inflation-growth-var/) · [Scroll presentation](https://lenguyenquocthang.github.io/us-trade-inflation-growth-var/presentation/) · [Research report](https://lenguyenquocthang.github.io/us-trade-inflation-growth-var/report/)

## Model

$$y_t = c + \Phi_1 y_{t-1} + u_t,\qquad y_t = (\Delta EX_t,\ GDPG_t,\ \Delta ICP_t,\ \Delta IM_t)'$$

EX and IM are % of GDP; ICP and GDPG are % per year. EX, IM and ICP are differenced (ADF/KPSS). AIC, HQ and FPE choose one lag; BIC chooses zero. The model is stable (largest eigenvalue modulus 0.61), with 50 effective observations.

## Main findings

| Question | Result |
|---|---|
| Export shock → growth | +0.88 pp on impact [0.11; 1.52], −0.58 pp after one year [−1.11; −0.09]; insignificant at 5% from year two |
| Granger links | Four links near or below 5%; only GDPG → ΔICP passes Bonferroni (p < 0.001) |
| Stability over time | GDPG → ΔICP coefficient: +1.28 in 1972–1982 (11 observations), −0.04 from 1983 (p = 0.80) |
| Robust errors | With HC3 standard errors no link reaches 5% (White test p = 0.022 signals heteroskedasticity) |
| Exports vs imports | Share of ΔIM due to ΔEX: 69.2% (ΔEX first), 0.5% (ΔIM first), 29.8% (generalised); direction not identified |
| Forecasting, 2001–2021 | RMSE ratio to the historical mean: GDPG 0.99, ΔIM 1.06, ΔEX 1.14, ΔICP 1.42; no significant difference |

## Limitations

Small sample (50 observations, 20 coefficients) spanning regime changes; the 1983 split follows the path of inflation, not a break-point test; a reduced-form VAR does not identify causal effects; interest rates, the exchange rate and oil prices are omitted.

## Repository

| Path | Content |
|---|---|
| `presentation/` | Scroll presentation (VI/EN, light/dark) |
| `report/` | Research report (VI/EN) |
| `data/` | The four series and variable definitions |
| `reestimation/` | Python code, results (JSON) and figure |
| `SUMMARY.md` | One-page summary |

```bash
cd reestimation && pip install -r requirements.txt
python run.py
python make_figures.py
```

Data: World Bank Open Data (CC BY 4.0). Academic analysis, not investment advice.
