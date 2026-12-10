# -*- coding: utf-8 -*-
"""
⚠️【作废声明 2026-12-08】本脚本的"按 X 中位数二分后组内重新标准化"是对蓝图 §3.2 的误读：
分组截断暴露变异，产生 NHIS 低组 CI 跨零的假象。正确实现见 `交互分量_正确实现_v4.py`。
本文件及 `交互分层与单段rho_v3.csv` 仅留档，不作为结论依据；其中单段 Imai rho 部分仍有参考价值。

Paper1 稳健性 —— 交互显著后的分层分量分解（v3.0，已作废）
蓝图 §3.2 规定：X×M 交互显著时，分 x=0 与 x=1 分别报告直接/序列分量。
v2 实测交互显著（CHARLS F=9.06；NHIS F=236），故补跑。

X 连续（波次内 z 标准化），此处按 X_z 中位数二分：
  低暴露组 X_z<=0（对应"x=0"参照）
  高暴露组 X_z>0 （对应"x=1"）
各组内仍用连续 X 跑完整 4 方程分解，报告每增 1 个组内 SD 的风险差。
另对每段 M_k→Y 做 Imai 风格单段 rho*（比合成中介更贴合链式），作为稳健性下限。
"""
import os, json
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR  = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
SEED = 20261208
N_BOOT = 300
rng = np.random.default_rng(SEED)


def design(df, xcol, mcols, covs, fe_cols):
    parts = [np.ones((len(df), 1))]
    for c in [xcol] + list(mcols) + list(covs):
        parts.append(df[[c]].values.astype(float))
    for c in fe_cols:
        parts.append(pd.get_dummies(df[c], drop_first=True).astype(float).values)
    return np.hstack(parts)


def wls(X, y, w=None):
    if w is None:
        return np.linalg.solve(X.T @ X, X.T @ y)
    XtW = X.T * w[None, :]
    return np.linalg.solve(XtW @ X, XtW @ y)


def decompose(df, xcol, ycol, mcols, covs, fe_cols, wcol=None):
    d = df.dropna(subset=[xcol, ycol] + mcols + covs + fe_cols +
                  ([wcol] if wcol else [])).copy()
    xsd = d[xcol].std(ddof=0)
    d["X_z"] = (d[xcol] - d[xcol].mean()) / xsd
    w = d[wcol].values.astype(float) if wcol else None
    y = d[ycol].values.astype(float)
    Dr = design(d, "X_z", [], covs, fe_cols)
    Df = design(d, "X_z", mcols, covs, fe_cols)
    D1 = design(d, "X_z", [], covs, fe_cols)
    D2 = design(d, "X_z", mcols[:1], covs, fe_cols)
    D3 = design(d, "X_z", mcols[:2], covs, fe_cols)
    br = wls(Dr, y, w); bf = wls(Df, y, w)
    b1 = wls(D1, d[mcols[0]].values, w)
    b2 = wls(D2, d[mcols[1]].values, w)
    b3 = wls(D3, d[mcols[2]].values, w)
    total, direct = br[1], bf[1]
    a1 = b1[1]; bb1, bb2 = b2[1], b2[2]; g1, g2, g3 = b3[1], b3[2], b3[3]
    t2, t3, t4 = bf[2], bf[3], bf[4]
    pm1 = t2*a1; pm2 = t3*(bb1+bb2*a1); pm3 = t4*(g1+g2*a1+g3*(bb1+bb2*a1))
    return dict(N=len(d), total=total, direct=direct, seq=total-direct,
                pm1=pm1, pm2=pm2, pm3=pm3), d, Dr, Df, D1, D2, D3, y, w


def boot_ci(d, xcol, ycol, mcols, covs, fe_cols, wcol, n_boot):
    def est(idx):
        dd = d.iloc[idx]
        ww = dd[wcol].values.astype(float) if wcol else None
        yy = dd[ycol].values.astype(float)
        # 组内重新标准化 X
        xsd = dd[xcol].std(ddof=0)
        if not np.isfinite(xsd) or xsd == 0:
            return None
        dd = dd.copy(); dd["X_z"] = (dd[xcol]-dd[xcol].mean())/xsd
        Dr = design(dd, "X_z", [], covs, fe_cols)
        Df = design(dd, "X_z", mcols, covs, fe_cols)
        D1 = design(dd, "X_z", [], covs, fe_cols)
        D2 = design(dd, "X_z", mcols[:1], covs, fe_cols)
        D3 = design(dd, "X_z", mcols[:2], covs, fe_cols)
        br = wls(Dr, yy, ww); bf = wls(Df, yy, ww)
        b1 = wls(D1, dd[mcols[0]].values, ww)
        b2 = wls(D2, dd[mcols[1]].values, ww)
        b3 = wls(D3, dd[mcols[2]].values, ww)
        t, dr = br[1], bf[1]
        return np.array([t, dr, t-dr])
    P = est(np.arange(len(d)))
    B = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(d), len(d))
        try:
            r = est(idx)
            if r is not None: B.append(r)
        except np.linalg.LinAlgError:
            pass
    B = np.array(B)
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    return dict(total=(P[0], lo[0], hi[0]), direct=(P[1], lo[1], hi[1]),
                seq=(P[2], lo[2], hi[2]), nb=len(B))


def single_stage_rho(d, mcol, ycol, xcol, covs, fe_cols, wcol=None):
    """单段 M_k→Y 的 Imai 风格 rho*：rho*=b*sigma_m/sigma_y"""
    w = d[wcol].values.astype(float) if wcol else None
    Dm, _ = (design(d, xcol, [mcol], covs, fe_cols), None)
    # 中介模型：M ~ X+C (对 M1) 或 M ~ X+上游M+C（此处简化为 X+C）
    Dm0 = design(d, xcol, [], covs, fe_cols)
    bm = wls(Dm0, d[mcol].values, w)
    em = d[mcol].values - Dm0 @ bm
    y = d[ycol].values.astype(float)
    by = wls(Dm, y, w)
    ey = y - Dm @ by
    b = by[2]  # mcol 系数（X_z 在第1列，mcol 在第2列）
    sm = np.sqrt(np.average(em**2, weights=w)) if w is not None else em.std(ddof=1)
    sy = np.sqrt(np.average(ey**2, weights=w)) if w is not None else ey.std(ddof=1)
    rho = abs(b) * sm / sy if sy > 0 else np.nan
    return b, rho, sm, sy


def main():
    rows = []
    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"))
    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"))
    specs = [
        ("CHARLS", c, "X_ind_lag", "Y_rehab_any",
         ["M1_cesd10", "M2_hypertension", "M3_stroke"], ["female","age","rural"], ["wave"], None),
        ("NHIS", n, "X_ind", "Y_func_lim",
         ["M1_distress", "M2_hypertension", "M3_stroke"], ["age","female","race"], [], "weight"),
    ]
    for name, df, x, y, ms, covs, fes, wcol in specs:
        res, d, *_ = decompose(df, x, y, ms, covs, fes, wcol)
        # 用完整样本的中位数二分（避免各组样本不同导致不可比）
        cut = d["X_z"].median()
        for grp, sub in [("低暴露组(x≈0)", d[d.X_z <= cut]), ("高暴露组(x≈1)", d[d.X_z > cut])]:
            sub = sub.copy()
            r, ds, *_ = decompose(sub, x, y, ms, covs, fes, wcol)
            ci = boot_ci(ds, x, y, ms, covs, fes, wcol, N_BOOT)
            for k in ["total", "direct", "seq"]:
                e, lo, hi = ci[k]
                rows.append(dict(分析="X分层分解", 队列=name, 分层=grp, 环节=k,
                                 指标="RD(pp)", 估计=round(e*100,3),
                                 CI下限=round(lo*100,3), CI上限=round(hi*100,3),
                                 N=r["N"], 有效bootstrap=ci["nb"],
                                 备注="X_z按全样本中位数二分；交互显著后按蓝图§3.2分报"))
            rows.append(dict(分析="X分层分解", 队列=name, 分层=grp, 环节="序列路径构成",
                             指标="pm1/pm2/pm3(pp)", 估计=round(r["pm1"]*100,3),
                             CI下限=round(r["pm2"]*100,3), CI上限=round(r["pm3"]*100,3),
                             N=r["N"], 有效bootstrap=ci["nb"], 备注="M1/M2/M3三条路径贡献"))

        # 单段 rho*（链式更贴合）
        for mk in ms:
            b, rho, sm, sy = single_stage_rho(d, mk, y, "X_z", covs, fes, wcol)
            rows.append(dict(分析="单段Imai-rho", 队列=name, 分层="全样本", 环节=f"{mk}→Y",
                             指标="rho*(单段)", 估计=round(rho,4),
                             CI下限=round(b,5), CI上限=round(sm/sy,4),
                             N=len(d), 有效bootstrap=0,
                             备注="单段一阶近似rho*=b*sigma_m/sigma_y；比合成中介更贴合链式；仅稳健性下限"))

    df = pd.DataFrame(rows)
    out = os.path.join(OUTDIR, "交互分层与单段rho_v3.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(df.to_string(index=False))
    print("\n输出:", out)


if __name__ == "__main__":
    main()
