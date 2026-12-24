"""Reduced-form VAR for US exports, imports, inflation and GDP growth, 1970-2021.

Reproduces every number in the report and the presentation.
Usage: python run.py --data ../data/us_macro_1970_2021.csv --out results
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_arch
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.vector_ar.vecm import VECM, coint_johansen

warnings.filterwarnings("ignore")
LEVELS = ["EX", "IM", "ICP", "GDPG"]
ORDER = ["dEX", "GDPG", "dICP", "dIM"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path).set_index("Year")
    if df[LEVELS].isna().any().any():
        raise ValueError("Missing values in the level series")
    if not (np.diff(df.index) == 1).all():
        raise ValueError("Years must be consecutive")
    return df[LEVELS]


def transform(lv: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"dEX": lv.EX.diff(), "GDPG": lv.GDPG,
                         "dICP": lv.ICP.diff(), "dIM": lv.IM.diff()}).dropna()[ORDER]


def unit_roots(lv: pd.DataFrame) -> dict:
    out = {}
    for c in LEVELS:
        for tag, x in (("level", lv[c]), ("diff", lv[c].diff().dropna())):
            a = adfuller(x, autolag="BIC")
            ct = adfuller(x, regression="ct", autolag="BIC")
            k = kpss(x, regression="c", nlags="auto")
            out[f"{c}_{tag}"] = dict(adf=a[0], p=a[1], lags=int(a[2]), p_trend=ct[1], kpss_p=k[1])
    return out


def ma_coefs(A: np.ndarray, h: int) -> np.ndarray:
    psi = [np.eye(A.shape[0])]
    for _ in range(h):
        psi.append(psi[-1] @ A)
    return np.array(psi)


def fevd(A: np.ndarray, S: np.ndarray, h: int, perm: list[int] | None = None) -> np.ndarray:
    """Orthogonalised FEVD at horizon h (rows: explained, columns: shock)."""
    k = A.shape[0]
    perm = perm or list(range(k))
    inv = np.argsort(perm)
    L = np.linalg.cholesky(S[np.ix_(perm, perm)])
    th = np.array([p[np.ix_(perm, perm)] @ L for p in ma_coefs(A, h - 1)])
    v = (th ** 2).sum(0)
    v = v / v.sum(1, keepdims=True)
    return v[np.ix_(inv, inv)]


def gfevd(A: np.ndarray, S: np.ndarray, h: int) -> np.ndarray:
    """Pesaran-Shin generalised FEVD, rows normalised to one."""
    psi = ma_coefs(A, h - 1)
    num = np.array([(p @ S) ** 2 for p in psi]).sum(0) / np.diag(S)[None, :]
    den = np.array([np.diag(p @ S @ p.T) for p in psi]).sum(0)
    g = num / den[:, None]
    return g / g.sum(1, keepdims=True)


def boot_irf(D: pd.DataFrame, res, h: int = 10, n: int = 5000, seed: int = 2021) -> dict:
    """Residual bootstrap percentile bands of the orthogonalised IRF."""
    rng = np.random.default_rng(seed)
    A, c, U = res.coefs[0], res.intercept, res.resid.values
    U = U - U.mean(0)
    T, k = U.shape
    draws = np.empty((n, h + 1, k, k))
    for b in range(n):
        e = U[rng.integers(0, T, T)]
        y = np.empty((T + 1, k))
        y[0] = D.values[rng.integers(0, T + 1)]
        for t in range(T):
            y[t + 1] = c + A @ y[t] + e[t]
        X = np.column_stack([np.ones(T), y[:-1]])
        B, *_ = np.linalg.lstsq(X, y[1:], rcond=None)
        r = y[1:] - X @ B
        P = np.linalg.cholesky(r.T @ r / (T - k - 1))
        draws[b] = ma_coefs(B[1:].T, h) @ P
    q = np.quantile(draws, [.025, .16, .84, .975], axis=0)
    return dict(lo95=q[0], lo68=q[1], hi68=q[2], hi95=q[3])


def white_no_cross(res, D: pd.DataFrame) -> tuple[float, int, float]:
    """System White test (levels and squares of the lagged regressors)."""
    U = res.resid.values
    Z = D.values[:-1]
    T, k = U.shape
    ix = [(i, j) for i in range(k) for j in range(i, k)]
    Y = np.column_stack([U[:, i] * U[:, j] for i, j in ix])
    X = np.column_stack([np.ones(T), Z, Z ** 2])
    B, *_ = np.linalg.lstsq(X, Y, rcond=None)
    E1, E0 = Y - X @ B, Y - Y.mean(0)
    m = len(ix)
    LM = T * (m - np.trace(np.linalg.solve(E0.T @ E0, E1.T @ E1)))
    df = m * (X.shape[1] - 1)
    return float(LM), df, float(stats.chi2.sf(LM, df))


def oos(D: pd.DataFrame, first: int = 2001) -> dict:
    err, bench, yrs = [], [], []
    for y in range(first, int(D.index[-1]) + 1):
        tr = D.loc[: y - 1]
        f = VAR(tr).fit(1).forecast(tr.values[-1:], 1)[0]
        err.append(D.loc[y].values - f)
        bench.append(D.loc[y].values - tr.mean().values)
        yrs.append(y)
    e, b = np.array(err), np.array(bench)
    ratio = np.sqrt((e ** 2).mean(0) / (b ** 2).mean(0))
    dm = {}
    for i, v in enumerate(ORDER):
        d = e[:, i] ** 2 - b[:, i] ** 2
        n = len(d)
        t = d.mean() / np.sqrt(d.var(ddof=1) / n)  # h = 1: HLN factor is absorbed by the ddof
        dm[v] = dict(t=t, p=2 * stats.t.sf(abs(t), n - 1))
    return dict(n=len(yrs), ratio=dict(zip(ORDER, ratio)), rmse_var=dict(zip(ORDER, np.sqrt((e ** 2).mean(0)))), dm=dm)


def granger(res) -> dict:
    return {f"{b}->{a}": float(res.test_causality(a, [b], kind="f").pvalue)
            for a in ORDER for b in ORDER if a != b}


def granger_hc3(D: pd.DataFrame) -> dict:
    """Heteroskedasticity-robust (HC3, t) version of the same exclusion tests."""
    Y, X = D.iloc[1:], sm.add_constant(D.shift(1).iloc[1:])
    out = {}
    for a in ORDER:
        fit = sm.OLS(Y[a], X).fit(cov_type="HC3", use_t=True)
        out.update({f"{b}->{a}": float(fit.pvalues[b]) for b in ORDER if b != a})
    return out


def lm_serial(res, D: pd.DataFrame, h: int = 2) -> float:
    """Edgerton-Shukur F version of the LM test for residual autocorrelation at lag h."""
    U = res.resid.values
    T, k = U.shape
    X = np.column_stack([np.ones(T), D.values[:-1]])
    Z = np.column_stack([X, np.vstack([np.zeros((h, k)), U[:-h]])])
    E = U - Z @ np.linalg.lstsq(Z, U, rcond=None)[0]
    W = np.linalg.det(E.T @ E) / np.linalg.det(U.T @ U)
    r, s = k * k / 2 - 1, np.sqrt((k ** 4 - 4) / (2 * k * k - 5))
    N = T - X.shape[1] - k - .5
    return float(stats.f.sf((W ** (-1 / s) - 1) * (N * s - r) / k ** 2, k * k, N * s - r))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="../data/us_macro_1970_2021.csv")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    lv = load(a.data)
    D = transform(lv)
    R: dict = {}
    R["desc"] = {c: dict(mean=lv[c].mean(), median=lv[c].median(), sd=lv[c].std(), min=lv[c].min(), max=lv[c].max(),
                         ymin=int(lv[c].idxmin()), ymax=int(lv[c].idxmax())) for c in LEVELS}
    R["trade"] = dict(years_deficit=int((lv.IM > lv.EX).sum()), corr_levels=lv.EX.corr(lv.IM), corr_diffs=D.dEX.corr(D.dIM))
    R["unit_root"] = unit_roots(lv)
    sel = VAR(D).select_order(6)
    R["lag"] = dict(selected={k: int(v) for k, v in sel.selected_orders.items()},
                    ic={k: [float(x) for x in v] for k, v in sel.ics.items()})
    res = VAR(D).fit(1)
    A, S = res.coefs[0], res.sigma_u.values
    R["var"] = dict(nobs=int(res.nobs), const=res.intercept, A=A, se=res.stderr.values[1:].T, p=res.pvalues.values[1:].T,
                    r2={v: float(1 - (res.resid[v] ** 2).sum() / ((D[v].iloc[1:] - D[v].iloc[1:].mean()) ** 2).sum()) for v in ORDER},
                    eig=sorted(np.abs(np.linalg.eigvals(A)), reverse=True), corr_u=res.resid.corr().values)
    R["granger"] = granger(res)
    irf = ma_coefs(A, 10) @ np.linalg.cholesky(S)
    R["irf"] = dict(point=irf, **boot_irf(D, res))
    R["fevd10"] = dict(base=fevd(A, S, 10), reversed=fevd(A, S, 10, [3, 2, 1, 0]), generalised=gfevd(A, S, 10))
    LM, df, p = white_no_cross(res, D)
    R["diag"] = dict(white=dict(LM=LM, df=df, p=p), jb_p=float(res.test_normality().pvalue),
                     portmanteau_p=float(res.test_whiteness(8, adjusted=True).pvalue),
                     lm2_p=lm_serial(res, D),
                     arch2_p={v: float(het_arch(res.resid[v], nlags=2)[1]) for v in ORDER},
                     arch1_p={v: float(het_arch(res.resid[v], nlags=1)[1]) for v in ORDER})
    R["johansen"] = {f"lagdiff{k}": dict(trace=float(j.lr1[0]), cv95=float(j.cvt[0, 1]), trace1=float(j.lr1[1]))
                     for k in (1, 2, 3) for j in [coint_johansen(lv[["EX", "IM"]], 0, k)]}
    vm = VECM(lv[["EX", "IM"]], k_ar_diff=1, coint_rank=1, deterministic="co").fit()
    R["vecm"] = dict(beta=vm.beta.ravel(), alpha=vm.alpha.ravel())
    fc, se = res.forecast(D.values[-1:], 3), None
    ma = ma_coefs(A, 2)
    lvl, L0 = {}, lv.iloc[-1]
    cum = np.cumsum(fc, 0)
    for v, i in (("EX", 0), ("ICP", 2), ("IM", 3)):
        C = np.cumsum(ma, 0)
        var = [sum((C[m][i] @ S @ C[m][i]) for m in range(h + 1)) for h in range(3)]
        lvl[v] = dict(point=L0[v] + cum[:, i], se=np.sqrt(var))
    var = [sum((ma[m][1] @ S @ ma[m][1]) for m in range(h + 1)) for h in range(3)]
    lvl["GDPG"] = dict(point=fc[:, 1], se=np.sqrt(var))
    R["forecast"] = lvl
    R["oos"] = oos(D)
    # robustness
    rob = {"baseline": R["granger"], "to2019": granger(VAR(D.loc[:2019]).fit(1)), "from1983": granger(VAR(D.loc[1983:]).fit(1)),
           "lag2": granger(VAR(D).fit(2))}
    D2 = D.assign(dICP=lv.ICP.loc[D.index])
    rob["icp_level"] = granger(VAR(D2).fit(1))
    rob["hc3"] = granger_hc3(D)
    rob["hc3_from1983"] = granger_hc3(D.loc[1983:])
    R["robust"] = rob
    R["subsample_coef_GDPG_to_dICP"] = {k: float(VAR(d).fit(1).coefs[0][2, 1])
                                        for k, d in (("full", D), ("to1982", D.loc[:1982]), ("from1983", D.loc[1983:]))}

    def conv(o):
        if isinstance(o, dict):
            return {str(k): conv(v) for k, v in o.items()}
        if isinstance(o, np.ndarray):
            return conv(o.tolist())
        if isinstance(o, (list, tuple)):
            return [conv(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return round(float(o), 6)
        return int(o) if isinstance(o, np.integer) else o

    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "var_results.json").write_text(json.dumps(conv(R), indent=1))
    print("written", Path(a.out) / "var_results.json")


if __name__ == "__main__":
    main()
