# -*- coding: utf-8 -*-
"""
Paper1 —— 交互显著时的正确分量分报（v4.0，取代 v3 的错误分层实现）

v3 的"按 X 中位数二分后组内重新标准化"是对蓝图 §3.2 的误读：
分组截断暴露变异，产生 NHIS 低暴露组 CI 跨零的假象。作废。

本脚本按实验 Bot 原方案 §1.1 正确实现：
  NDE(x) = E[Y(1,M(x)) - Y(0,M(x))], x in {0,1}
  NIE(x) = E[Y(x,M(1)) - Y(x,M(0))], x in {0,1}
  TE     = E[Y(1,M(1)) - Y(0,M(0))]
其中 X=0 为样本均值、X=1 为均值+1SD（与主分析"每增1SD"口径一致）。
Outcome 模型含 X×Mk 交互项；M(0)/M(1) 由链式中介模型逐人预测。
线性 LPM 系统下 g-computation 为解析代入，无需 Monte Carlo 模拟。
"""
import os, json, time
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR  = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
SEED = 20261208
N_BOOT = 500
rng = np.random.default_rng(SEED)


def design(df, xcol, mcols, covs, fe_cols, with_inter=False):
    parts = [np.ones((len(df), 1))]
    for c in [xcol] + list(mcols) + list(covs):
        parts.append(df[[c]].values.astype(float))
    for c in fe_cols:
        parts.append(pd.get_dummies(df[c], drop_first=True).astype(float).values)
    if with_inter:
        for m in mcols:
            parts.append((df[xcol].values * df[m].values)[:, None])
    return np.hstack(parts)


def wls(X, y, w=None):
    if w is None:
        return np.linalg.solve(X.T @ X, X.T @ y)
    XtW = X.T * w[None, :]
    return np.linalg.solve(XtW @ X, XtW @ y)


def predict_at(D, beta, xval, Mval, k, with_inter):
    """把设计矩阵第1列(X)设为xval，M列设为Mval，交互列设为xval*Mval"""
    P = D.copy()
    P[:, 1] = xval
    for j in range(k):
        P[:, 2 + j] = Mval[:, j]
        if with_inter:
            P[:, D.shape[1] - k + j] = xval * Mval[:, j]
    return P @ beta


def gcomp(d, xcol, ycol, mcols, covs, fe_cols, wcol=None):
    """返回 NDE(0),NDE(1),NIE(0),NIE(1),TE（风险差）"""
    xsd = d[xcol].std(ddof=0)
    d = d.copy(); d["X_z"] = (d[xcol] - d[xcol].mean()) / xsd
    w = d[wcol].values.astype(float) if wcol else None
    y = d[ycol].values.astype(float)
    k = len(mcols)

    Dm1 = design(d, "X_z", [], covs, fe_cols)
    Dm2 = design(d, "X_z", mcols[:1], covs, fe_cols)
    Dm3 = design(d, "X_z", mcols[:2], covs, fe_cols)
    Dout = design(d, "X_z", mcols, covs, fe_cols, with_inter=True)
    Dred = design(d, "X_z", [], covs, fe_cols)

    b1 = wls(Dm1, d[mcols[0]].values, w)
    b2 = wls(Dm2, d[mcols[1]].values, w)
    b3 = wls(Dm3, d[mcols[2]].values, w)
    bo = wls(Dout, y, w)
    br = wls(Dred, y, w)

    M1_0 = predict_at(Dm1, b1, 0, np.empty((len(d), 0)), 0, False)
    M1_1 = predict_at(Dm1, b1, 1, np.empty((len(d), 0)), 0, False)
    M2_0 = predict_at(Dm2, b2, 0, np.column_stack([M1_0]), 1, False)
    M2_1 = predict_at(Dm2, b2, 1, np.column_stack([M1_1]), 1, False)
    M3_0 = predict_at(Dm3, b3, 0, np.column_stack([M1_0, M2_0]), 2, False)
    M3_1 = predict_at(Dm3, b3, 1, np.column_stack([M1_1, M2_1]), 2, False)

    M0 = np.column_stack([M1_0, M2_0, M3_0])
    M1 = np.column_stack([M1_1, M2_1, M3_1])

    Y11 = predict_at(Dout, bo, 1, M1, k, True)   # Y(1,M(1))
    Y10 = predict_at(Dout, bo, 1, M0, k, True)   # Y(1,M(0))
    Y01 = predict_at(Dout, bo, 0, M1, k, True)   # Y(0,M(1))
    Y00 = predict_at(Dout, bo, 0, M0, k, True)   # Y(0,M(0))

    return dict(
        NDE0=float(np.mean(Y10 - Y00)),
        NDE1=float(np.mean(Y11 - Y01)),
        NIE0=float(np.mean(Y01 - Y00)),
        NIE1=float(np.mean(Y11 - Y10)),
        TE=float(np.mean(Y11 - Y00)),
        TE_reduced=float(br[1]),
    )


def boot(d, xcol, ycol, mcols, covs, fe_cols, wcol, cluster_col, n_boot):
    def est(idx):
        dd = d.iloc[idx]
        xsd = dd[xcol].std(ddof=0)
        if not np.isfinite(xsd) or xsd == 0:
            return None
        try:
            return gcomp(dd, xcol, ycol, mcols, covs, fe_cols, wcol)
        except np.linalg.LinAlgError:
            return None
    P = gcomp(d, xcol, ycol, mcols, covs, fe_cols, wcol)
    keys = list(P.keys())
    B = {k: [] for k in keys}
    if cluster_col and d[cluster_col].nunique() < len(d):
        groups = list(d.groupby(cluster_col, sort=False).indices.values())
        K = len(groups)
        gen = lambda: np.concatenate([groups[j] for j in rng.integers(0, K, K)])
    else:
        gen = lambda: rng.integers(0, len(d), len(d))
    for _ in range(n_boot):
        r = est(gen())
        if r is None:
            continue
        for k in keys:
            B[k].append(r[k])
    out = {}
    for k in keys:
        arr = np.array(B[k])
        lo, hi = np.percentile(arr, [2.5, 97.5]) if len(arr) else (np.nan, np.nan)
        out[k] = (P[k], lo, hi, len(arr))
    return out


def main():
    rows = []
    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"))
    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"))
    specs = [
        ("CHARLS", c, "X_ind_lag", "Y_rehab_any",
         ["M1_cesd10", "M2_hypertension", "M3_stroke"], ["female","age","rural"], ["wave"], None, "ID"),
        ("NHIS", n, "X_ind", "Y_func_lim",
         ["M1_distress", "M2_hypertension", "M3_stroke"], ["age","female","race"], [], "weight", None),
    ]
    t0 = time.time()
    for name, df, x, y, ms, covs, fes, wcol, cluster in specs:
        need = [x, y] + ms + covs + fes + ([wcol] if wcol else [])
        d = df.dropna(subset=need).copy()
        r = boot(d, x, y, ms, covs, fes, wcol, cluster, N_BOOT)
        for k, (e, lo, hi, nb) in r.items():
            rows.append(dict(分析="交互gcomp分量", 队列=name, 分量=k,
                             指标="RD(pp)", 估计=round(e*100,3),
                             CI下限=round(lo*100,3), CI上限=round(hi*100,3),
                             有效bootstrap=nb, N=len(d),
                             备注="含X×M交互;X=均值→均值+1SD;NDE(x)/NIE(x)为固定中介在X=x水平的分量"))
        # 恒等式校验
        chk1 = r["NDE0"][0] + r["NIE1"][0] - r["TE"][0]
        chk2 = r["NDE1"][0] + r["NIE0"][0] - r["TE"][0]
        rows.append(dict(分析="恒等式校验", 队列=name, 分量="NDE0+NIE1-TE / NDE1+NIE0-TE",
                         指标="差(pp)", 估计=round(chk1*100,6), CI下限=round(chk2*100,6),
                         CI上限=0, 有效bootstrap=0, N=len(d),
                         备注="两式均应≈0，验证交互分解内部一致"))
        print(f"[{name}] N={len(d)} 用时{time.time()-t0:.1f}s  TE={r['TE'][0]*100:.3f}pp  "
              f"NDE0={r['NDE0'][0]*100:.3f} NDE1={r['NDE1'][0]*100:.3f}  "
              f"NIE0={r['NIE0'][0]*100:.3f} NIE1={r['NIE1'][0]*100:.3f}")

    out = pd.DataFrame(rows)
    path = os.path.join(OUTDIR, "交互分量_正确实现_v4.csv")
    out.to_csv(path, index=False, encoding="utf-8-sig")
    print("\n", out.to_string(index=False))
    print("\n输出:", path)


if __name__ == "__main__":
    main()
