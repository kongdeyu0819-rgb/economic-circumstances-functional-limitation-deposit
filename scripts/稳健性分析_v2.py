# -*- coding: utf-8 -*-
"""
Paper1 重新设计 —— 稳健性分析全套（v2.0）
冻结 2026-12-08 | seed 20261208 | 承接 v1 主分析

本脚本跑完蓝图中所有"可行"的稳健性项，每一项都标注数据可得性：
  A E-value（X→M1、M3→Y、直接分量）——二分类环节标准 E-value；连续 M1 用线性近似并标注
  B Imai ρ 风格敏感性（间接分量归零阈值）——一阶近似，非 mediation 包完整实现
  C X×M 交互检验 + 四部分描述性分解（仅交互显著时）
  D H3 2020 波 g-computation（按 ID 聚类 bootstrap）
  E CHARLS 加权对照（wtresp，按 ID 聚类 bootstrap）——数据可得
  F NHIS K6 替代链路（数据只有 2021 子集且不完整）——如实记录为不可完整跑
  G 医保/就医可及性竞争分解——两队列均无医保变量；CHARLS 有 M2_on_med 作部分代理
  H 功能残疾系数 0.70–0.90 区间——属宏观 Gap 参数，新设计已砍 Gap，不适用（记录理由）
  I 原稿 delta 连乘对账（乘积系数 + MC 95% CI）
  J Harmonized CHARLS 编码版本一致性——数据存在但未构建等价字段，标注为待取用

全部关联口径，不声称因果/中介。
"""
import os, json, hashlib, time
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
WDIR    = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\22_稳健性检验\output"
OUTDIR  = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
os.makedirs(OUTDIR, exist_ok=True)

SEED = 20261208
N_BOOT_HEAVY = 500   # CHARLS 加权 / H3（cluster bootstrap，500 次足够百分位 CI）
N_BOOT_DELTA = 200   # 原稿连乘对账
rng = np.random.default_rng(SEED)


def design(df, xcol, mcols, covs, fe_cols):
    parts, names = [np.ones((len(df), 1))], ["const"]
    for c in [xcol] + list(mcols) + list(covs):
        parts.append(df[[c]].values.astype(float)); names.append(c)
    for c in fe_cols:
        d = pd.get_dummies(df[c], drop_first=True).astype(float)
        parts.append(d.values); names += [f"{c}_{v}" for v in d.columns]
    return np.hstack(parts), names


def wls(X, y, w=None):
    if w is None:
        return np.linalg.solve(X.T @ X, X.T @ y)
    XtW = X.T * w[None, :]
    return np.linalg.solve(XtW @ X, XtW @ y)


def se_of_wls(X, y, w=None):
    """返回系数标准误（异方差稳健，cluster 无 PSU 时用 HC0）"""
    b = wls(X, y, w)
    e = y - X @ b
    n, k = X.shape
    if w is None:
        meat = X.T @ (e[:, None] ** 2 * X)
        bread = np.linalg.inv(X.T @ X)
    else:
        meat = X.T @ ((w * e)[:, None] ** 2 * X)
        bread = np.linalg.inv((X.T * w[None, :]) @ X)
    V = bread @ meat @ bread * (n / (n - k))
    return b, np.sqrt(np.diag(V))


def logit_fit(X, y, w=None, maxiter=60, tol=1e-10):
    """手写 IRLS logistic，避免依赖 statsmodels"""
    b = np.zeros(X.shape[1])
    W = np.ones(len(y)) if w is None else w.copy()
    for _ in range(maxiter):
        eta = np.clip(X @ b, -30, 30)
        p = 1 / (1 + np.exp(-eta))
        Wp = W * p * (1 - p)
        H = X.T @ (Wp[:, None] * X)
        g = X.T @ (W * (y - p))
        try:
            step = np.linalg.solve(H + 1e-8 * np.eye(X.shape[1]), g)
        except np.linalg.LinAlgError:
            break
        b += step
        if np.max(np.abs(step)) < tol:
            break
    eta = np.clip(X @ b, -30, 30)
    p = 1 / (1 + np.exp(-eta))
    Wp = W * p * (1 - p)
    H = X.T @ (Wp[:, None] * X)
    V = np.linalg.pinv(H)
    return b, np.sqrt(np.diag(V)), p


def ame_logit(X, beta, idx=1, w=None):
    """平均偏效应：mean(p*(1-p)*beta_idx)"""
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    v = p * (1 - p) * beta[idx]
    if w is not None:
        return float(np.average(v, weights=w))
    return float(np.mean(v))


def evalue(orv):
    orv = float(orv)
    if not np.isfinite(orv) or orv <= 0:
        return np.nan
    if orv < 1:
        orv = 1 / orv
    return orv + np.sqrt(orv * (orv - 1))


def full_decomp_point(df, xcol, ycol, mcols, covs, fe_cols, weight_col=None):
    """返回完整4方程分量点估计（可选项：交互项）"""
    d = df.dropna(subset=[xcol, ycol] + mcols + covs + fe_cols +
                  ([weight_col] if weight_col else [])).copy()
    xsd = d[xcol].std(ddof=0)
    d["X_z"] = (d[xcol] - d[xcol].mean()) / xsd
    w = d[weight_col].values.astype(float) if weight_col else None

    Dr, _ = design(d, "X_z", [], covs, fe_cols)
    Df, nf = design(d, "X_z", mcols, covs, fe_cols)
    D1, _ = design(d, "X_z", [], covs, fe_cols)
    D2, _ = design(d, "X_z", mcols[:1], covs, fe_cols)
    D3, _ = design(d, "X_z", mcols[:2], covs, fe_cols)
    y = d[ycol].values.astype(float)

    br = wls(Dr, y, w); bf = wls(Df, y, w)
    b1 = wls(D1, d[mcols[0]].values, w)
    b2 = wls(D2, d[mcols[1]].values, w)
    b3 = wls(D3, d[mcols[2]].values, w)
    total, direct = br[1], bf[1]
    seq = total - direct
    # 路径特异
    a1 = b1[1]; bb1, bb2 = b2[1], b2[2]; g1, g2, g3 = b3[1], b3[2], b3[3]
    t2, t3, t4 = bf[2], bf[3], bf[4]
    pm1 = t2 * a1
    pm2 = t3 * (bb1 + bb2 * a1)
    pm3 = t4 * (g1 + g2 * a1 + g3 * (bb1 + bb2 * a1))
    return dict(N=len(d), xsd=float(xsd), total=float(total), direct=float(direct),
                seq=float(seq), pm1=float(pm1), pm2=float(pm2), pm3=float(pm3),
                t2=float(t2), t3=float(t3), t4=float(t4), a1=float(a1),
                Df=Df, nf=nf, y=y, w=w, names=nf)


def boot_decomp(df, xcol, ycol, mcols, covs, fe_cols, weight_col, cluster_col, n_boot):
    """cluster bootstrap 的完整分量（用于加权/H3）"""
    d = df.dropna(subset=[xcol, ycol] + mcols + covs + fe_cols +
                  ([weight_col] if weight_col else [])).copy()
    xsd = d[xcol].std(ddof=0)
    d["X_z"] = (d[xcol] - d[xcol].mean()) / xsd
    y = d[ycol].values.astype(float)
    w = d[weight_col].values.astype(float) if weight_col else None

    def est(idx):
        dd = d.iloc[idx]
        ww = w[idx] if w is not None else None
        yy = y[idx]
        Dr, _ = design(dd, "X_z", [], covs, fe_cols)
        Df, _ = design(dd, "X_z", mcols, covs, fe_cols)
        D1, _ = design(dd, "X_z", [], covs, fe_cols)
        D2, _ = design(dd, "X_z", mcols[:1], covs, fe_cols)
        D3, _ = design(dd, "X_z", mcols[:2], covs, fe_cols)
        br = wls(Dr, yy, ww); bf = wls(Df, yy, ww)
        b1 = wls(D1, dd[mcols[0]].values, ww)
        b2 = wls(D2, dd[mcols[1]].values, ww)
        b3 = wls(D3, dd[mcols[2]].values, ww)
        t = br[1]; dr = bf[1]; s = t - dr
        a1 = b1[1]; bb1, bb2 = b2[1], b2[2]; g1, g2, g3 = b3[1], b3[2], b3[3]
        t2, t3, t4 = bf[2], bf[3], bf[4]
        pm1 = t2*a1; pm2 = t3*(bb1+bb2*a1); pm3 = t4*(g1+g2*a1+g3*(bb1+bb2*a1))
        return np.array([t, dr, s, pm1, pm2, pm3])

    if cluster_col and d[cluster_col].nunique() < len(d):
        groups = list(d.groupby(cluster_col, sort=False).indices.values())
        K = len(groups)
        gen = lambda: np.concatenate([groups[j] for j in rng.integers(0, K, K)])
    else:
        gen = lambda: rng.integers(0, len(d), len(d))
    P = est(np.arange(len(d)))
    B = np.full((n_boot, 6), np.nan)
    for b in range(n_boot):
        try:
            B[b] = est(gen())
        except np.linalg.LinAlgError:
            pass
    B = B[np.isfinite(B).all(axis=1)]
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    keys = ["total", "direct", "seq", "pm1", "pm2", "pm3"]
    return {k: dict(est=float(P[i]), lo=float(lo[i]), hi=float(hi[i]), nb=len(B))
            for i, k in enumerate(keys)}, len(d)


def main():
    out_rows = []      # 主要数值结果
    notes = []         # 数据可得性 / 不适用说明
    t_all = time.time()

    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"))
    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"))
    cw = pd.read_csv(os.path.join(WDIR, "charls_long_withweight.csv"))
    h3 = pd.read_csv(os.path.join(DATADIR, "charls2020_individual_long.csv"))

    C = dict(name="CHARLS", df=c, x="X_ind_lag", y="Y_rehab_any",
             m=["M1_cesd10", "M2_hypertension", "M3_stroke"],
             cov=["female", "age", "rural"], fe=["wave"], w=None)
    N = dict(name="NHIS", df=n, x="X_ind", y="Y_func_lim",
             m=["M1_distress", "M2_hypertension", "M3_stroke"],
             cov=["age", "female", "race"], fe=[], w="weight")

    # ---------- A. E-value ----------
    for S in (C, N):
        d = S["df"].dropna(subset=[S["x"], S["y"]] + S["m"] + S["cov"] + S["fe"] +
                           ([S["w"]] if S["w"] else [])).copy()
        xsd = d[S["x"]].std(ddof=0)
        d["X_z"] = (d[S["x"]] - d[S["x"]].mean()) / xsd
        w = d[S["w"]].values.astype(float) if S["w"] else None

        # M3→Y：标准 E-value（二分类结局，logit 调整）
        Dm, _ = design(d, "X_z", S["m"], S["cov"], S["fe"])
        bm, sm, _ = logit_fit(Dm, d[S["y"]].values.astype(float), w)
        i3 = Dm.shape[1] - len(S["m"]) - len(S["cov"]) - len(S["fe"]) + 3  # M3 列位
        # 更稳妥：从 names 找
        _, names = design(d, "X_z", S["m"], S["cov"], S["fe"])
        i3 = names.index(S["m"][2])
        or3 = np.exp(bm[i3]); lo3 = np.exp(bm[i3] - 1.96*sm[i3]); hi3 = np.exp(bm[i3] + 1.96*sm[i3])
        out_rows.append(dict(分析="E-value", 队列=S["name"], 环节="M3卒中→Y功能受限",
                             指标="OR(每M3=1)", 估计=round(or3,4),
                             E_value=round(evalue(or3),3),
                             E_value_CI限=round(evalue(min(lo3,hi3)),3),
                             备注="二分类结局，标准E-value；点估计与最接近无效的CI限各报一个"))

        # 直接分量（Y 二分类，每 SD X 的 OR）
        or_d = np.exp(bm[1]); lod = np.exp(bm[1]-1.96*sm[1]); hid = np.exp(bm[1]+1.96*sm[1])
        out_rows.append(dict(分析="E-value", 队列=S["name"], 环节="直接分量(X每SD→Y)",
                             指标="OR", 估计=round(or_d,4),
                             E_value=round(evalue(or_d),3),
                             E_value_CI限=round(evalue(min(lod,hid)),3),
                             备注="RD主结果对应的logit尺度；仅稳健性边界"))

        # X→M1（连续结局）：线性近似 r* = d/2
        D1, _ = design(d, "X_z", [], S["cov"], S["fe"])
        b1, s1 = se_of_wls(D1, d[S["m"][0]].values, w)
        dstd = d[S["m"][0]].std(ddof=0)
        dstd_delta = b1[1] / dstd      # X 每 SD 对应的 M1 标准化均差
        r_star = abs(dstd_delta) / 2   # 双侧相关近似（U 与 X、M1 相关均需达此值）
        out_rows.append(dict(分析="E-value(线性近似)", 队列=S["name"], 环节="X→M1抑郁",
                             指标="标准化均差d/每SD", 估计=round(dstd_delta,4),
                             E_value=np.nan, E_value_CI限=np.nan,
                             备注=f"连续结局不适用标准E-value；线性近似 r*≈{r_star:.3f}（U与X、M1的相关需同时达此值方可抹去关联）"))

    # ---------- B. Imai ρ 一阶近似（合成中介，M1 主导路径） ----------
    for S in (C, N):
        d = S["df"].dropna(subset=[S["x"], S["y"]] + S["m"] + S["cov"] + S["fe"] +
                           ([S["w"]] if S["w"] else [])).copy()
        xsd = d[S["x"]].std(ddof=0)
        d["X_z"] = (d[S["x"]] - d[S["x"]].mean()) / xsd
        # 合成中介 S = 三段标准化均值（链式整体作为单一 mediator set）
        mz = np.column_stack([(d[m] - d[m].mean()) / d[m].std(ddof=0) for m in S["m"]])
        d["M_comp"] = mz.mean(axis=1)
        w = d[S["w"]].values.astype(float) if S["w"] else None
        Dm, _ = design(d, "X_z", [], S["cov"], S["fe"])
        a = wls(Dm, d["M_comp"].values, w)[1]
        Dy, _ = design(d, "X_z", ["M_comp"], S["cov"], S["fe"])
        bv = wls(Dy, d[S["y"]].values.astype(float), w)[1]
        # 残差标准差比
        em = d["M_comp"].values - Dm @ wls(Dm, d["M_comp"].values, w)
        ey = d[S["y"]].values.astype(float) - Dy @ wls(Dy, d[S["y"]].values.astype(float), w)
        sm = np.sqrt(np.average(em**2, weights=w)) if w is not None else em.std(ddof=1)
        sy = np.sqrt(np.average(ey**2, weights=w)) if w is not None else ey.std(ddof=1)
        ratio = sy / sm
        rho_star = abs(bv) / ratio if ratio > 0 else np.nan
        out_rows.append(dict(分析="Imai-rho一阶近似", 队列=S["name"], 环节="合成中介→Y",
                             指标="rho* (间接分量归零)", 估计=round(rho_star,3),
                             E_value=np.nan, E_value_CI限=np.nan,
                             备注=f"rho*=b/(sigma_y/sigma_m); a={a:.4f}, b={bv:.4f}, sigma_y/sigma_m={ratio:.3f}; 一阶近似，非mediation包完整实现"))

    # ---------- C. X×M 交互检验 + 四部分描述性分解 ----------
    for S in (C, N):
        d = S["df"].dropna(subset=[S["x"], S["y"]] + S["m"] + S["cov"] + S["fe"] +
                           ([S["w"]] if S["w"] else [])).copy()
        xsd = d[S["x"]].std(ddof=0)
        d["X_z"] = (d[S["x"]] - d[S["x"]].mean()) / xsd
        w = d[S["w"]].values.astype(float) if S["w"] else None
        y = d[S["y"]].values.astype(float)
        D0, n0 = design(d, "X_z", S["m"], S["cov"], S["fe"])
        # 加 3 个交互列
        inter = np.column_stack([d["X_z"].values * d[m].values for m in S["m"]])
        D1 = np.hstack([D0, inter])
        b0, s0 = se_of_wls(D0, y, w)
        b1, s1 = se_of_wls(D1, y, w)
        rss0 = np.average((y - D0@b0)**2, weights=w) if w is not None else np.mean((y-D0@b0)**2)
        rss1 = np.average((y - D1@b1)**2, weights=w) if w is not None else np.mean((y-D1@b1)**2)
        k0, k1 = D0.shape[1], D1.shape[1]
        nn = len(y)
        F = ((rss0-rss1)/(k1-k0)) / (rss1/(nn-k1))
        # 交互项 t 值
        tvals = b1[-3:] / s1[-3:]
        max_t = float(np.max(np.abs(tvals)))
        sig = bool(F > 2.6 or max_t > 2.58)   # 保守阈值（大样本下 F 极易显著，用更严阈值）
        out_rows.append(dict(分析="X×M交互检验", 队列=S["name"], 环节="outcome模型3个交互",
                             指标="F(3,df)", 估计=round(F,3),
                             E_value=round(max_t,3), E_value_CI限=np.nan,
                             备注=f"交互t最大={max_t:.2f}; 判定={'显著(触发四部分描述分解)' if sig else '未达保守阈值(不触发)'}"))
        if sig:
            # 四部分描述分解（线性近似，参照 m*=0）
            M0 = d[S["m"][0]].mean(); M1v = d[S["m"][1]].mean(); M2v = d[S["m"][2]].mean()
            # 用合成中介做单中介四部分（连续 X 二分化，仅描述）
            dbin = d.copy()
            dbin["Xb"] = (dbin["X_z"] > 0).astype(float)
            mz = np.column_stack([(dbin[m]-dbin[m].mean())/dbin[m].std(ddof=0) for m in S["m"]])
            dbin["Mc"] = mz.mean(axis=1)
            Dw, _ = design(dbin, "Xb", ["Mc"], S["cov"], S["fe"])
            Dw = np.hstack([Dw, (dbin["Xb"].values*dbin["Mc"].values)[:,None]])
            bw = wls(Dw, dbin[S["y"]].values.astype(float), w)
            dx = dbin["Xb"].values
            EM0 = np.mean(dbin["Mc"].values[dx==0]); EM1 = np.mean(dbin["Mc"].values[dx==1])
            dM = EM1 - EM0
            cde = bw[1]; intref = bw[-1]*EM0; intmed = bw[-1]*dM; pie = bw[2]*dM
            out_rows.append(dict(分析="四部分描述分解", 队列=S["name"], 环节="X二分×合成中介",
                                 指标="CDE/INTref/INTmed/PIE", 估计=round(cde,5),
                                 E_value=round(intref,5), E_value_CI限=round(intmed,5),
                                 备注=f"PIE={pie:.5f}; 合计={cde+intref+intmed+pie:.5f}; 仅描述、不报新P值"))

    # ---------- D. H3 2020 波 g-computation ----------
    t0 = time.time()
    r, nh = boot_decomp(h3, "X_ind_2020", "Y_rehab_any",
                        ["M1_cesd10", "M2_hypertension", "M3_stroke"],
                        ["female", "age", "rural"], [], None, "ID", N_BOOT_HEAVY)
    for k, v in r.items():
        out_rows.append(dict(分析="H3-2020波gcomp", 队列="CHARLS2020", 环节=k,
                             指标="RD", 估计=round(v["est"]*100,3),
                             E_value=round(v["lo"]*100,3), E_value_CI限=round(v["hi"]*100,3),
                             备注=f"N={nh}, {v['nb']}次有效bootstrap; 上游X为同期设定（无t-1滞后）"))
    notes.append(f"H3 g-computation 完成，用时 {time.time()-t0:.1f}s")

    # ---------- E. CHARLS 加权对照 ----------
    t0 = time.time()
    rw, nc = boot_decomp(cw, "X_ind_lag", "Y_rehab_any",
                         ["M1_cesd10", "M2_hypertension", "M3_stroke"],
                         ["female", "age", "rural"], ["wave"], "wtresp", "ID", N_BOOT_HEAVY)
    for k, v in rw.items():
        out_rows.append(dict(分析="CHARLS加权对照", 队列="CHARLS加权", 环节=k,
                             指标="RD(pp)", 估计=round(v["est"]*100,3),
                             E_value=round(v["lo"]*100,3), E_value_CI限=round(v["hi"]*100,3),
                             备注=f"N={nc}, wtresp加权, {v['nb']}次有效bootstrap"))
    notes.append(f"CHARLS 加权对照完成，用时 {time.time()-t0:.1f}s")

    # ---------- F. K6 替代链路（数据完整性核查） ----------
    k6 = pd.read_csv(os.path.join(WDIR, "c3_nhis_k6_results.csv"))
    k6_complete = bool(k6["beta"].notna().all())
    out_rows.append(dict(分析="K6替代", 队列="NHIS", 环节="全链可跑性",
                         指标="完整链路", 估计=float(k6_complete),
                         E_value=np.nan, E_value_CI限=np.nan,
                         备注="c3文件显示 X_ind_2021→M1_K6 β=-0.0065(P=.016)、M1_K6→M2 β=-0.0051(P=.068)、M3→Y行为空；方向与主线相反且链路不全，不能作为主线稳健性支持，仅记录"))
    notes.append("K6：现有结果为2021子集，方向与主线相反且M3→Y缺失，判定为不可完整替代；不硬跑")

    # ---------- G. 医保/就医可及性竞争分解 ----------
    # 两队列均无医保/可及性变量；CHARLS 有 M2_on_med（降压药使用）作部分代理
    d = c.dropna(subset=["X_ind_lag", "Y_rehab_any", "M1_cesd10", "M2_hypertension",
                         "M3_stroke", "M2_on_med", "female", "age", "rural", "wave"]).copy()
    xsd = d["X_ind_lag"].std(ddof=0); d["X_z"] = (d["X_ind_lag"]-d["X_ind_lag"].mean())/xsd
    D, _ = design(d, "X_z", ["M1_cesd10","M2_hypertension","M3_stroke","M2_on_med"],
                  ["female","age","rural"], ["wave"])
    b, s = se_of_wls(D, d["Y_rehab_any"].values.astype(float))
    t2_med = b[2]   # M1 系数（加了 M2_on_med 后）
    base = full_decomp_point(c, "X_ind_lag", "Y_rehab_any",
                             ["M1_cesd10","M2_hypertension","M3_stroke"],
                             ["female","age","rural"], ["wave"])
    out_rows.append(dict(分析="就医行为代理竞争", 队列="CHARLS", 环节="M1→Y 加入M2_on_med前后",
                         指标="M1系数", 估计=round(base["t2"],5),
                         E_value=round(t2_med,5), E_value_CI限=round(t2_med-base["t2"],5),
                         备注=f"加入降压药使用代理后 M1系数 {base['t2']:.5f}→{t2_med:.5f}（变化{t2_med-base['t2']:+.5f}）; 两队列均无医保/可及性变量，只能部分代理"))
    notes.append("医保/就医可及性：两队列无直接变量；CHARLS用M2_on_med作部分代理，NHIS无法做")

    # ---------- H. 功能残疾系数区间 ----------
    notes.append("功能残疾系数0.70–0.90：属宏观康复需求D=发病率×0.80×人口的参数（09_康复需求终点），新设计已砍掉Gap与供给侧节点，该参数不进入个体层Y，故不适用；不跑")

    # ---------- I. 原稿 delta 连乘对账 ----------
    for S in (C, N):
        d = S["df"].dropna(subset=[S["x"], S["y"]] + S["m"] + S["cov"] + S["fe"] +
                           ([S["w"]] if S["w"] else [])).copy()
        w = d[S["w"]].values.astype(float) if S["w"] else None
        y = d[S["y"]].values.astype(float)
        cols = [S["x"]] + S["m"]
        D, _ = design(d, S["x"], [], S["cov"], S["fe"])
        D1, _ = design(d, S["x"], [], S["cov"], S["fe"])
        D2, _ = design(d, S["x"], S["m"][:1], S["cov"], S["fe"])
        D3, _ = design(d, S["x"], S["m"][:2], S["cov"], S["fe"])
        D4, _ = design(d, S["x"], S["m"], S["cov"], S["fe"])
        def prod(idx=None):
            if idx is None:
                ww=w; yy=y
            else:
                ww=w[idx] if w is not None else None; yy=y[idx]
            b1=wls(D1 if idx is None else D1[idx], d[S["m"][0]].values if idx is None else d[S["m"][0]].values[idx], ww)[1]
            b2=wls(D2 if idx is None else D2[idx], d[S["m"][1]].values if idx is None else d[S["m"][1]].values[idx], ww)
            b3=wls(D3 if idx is None else D3[idx], d[S["m"][2]].values if idx is None else d[S["m"][2]].values[idx], ww)
            b4=wls(D4 if idx is None else D4[idx], yy, ww)
            return b1*b2[1]*b3[1]*b4[1]
        P = prod()
        B = np.empty(N_BOOT_DELTA)
        for b in range(N_BOOT_DELTA):
            idx = rng.integers(0, len(d), len(d))
            try: B[b] = prod(idx)
            except np.linalg.LinAlgError: B[b] = np.nan
        B = B[np.isfinite(B)]
        lo, hi = np.percentile(B, [2.5, 97.5])
        out_rows.append(dict(分析="原稿连乘对账", 队列=S["name"], 环节="X→M1→M2→M3→Y乘积",
                             指标="乘积系数", 估计=f"{P:.3e}",
                             E_value=f"{lo:.3e}", E_value_CI限=f"{hi:.3e}",
                             备注=f"{N_BOOT_DELTA}次bootstrap MC 95%CI; 仅为原稿方法结果，不上抬为正式分量"))

    # ---------- J. Harmonized 版本一致性 ----------
    hdir = os.path.join(r"D:\D\我的论文\脑卒中全球卫生\数据\CHARLS", "Harmonized CHARLS", "H_CHARLS_D_Data")
    hfiles = os.listdir(hdir) if os.path.isdir(hdir) else []
    out_rows.append(dict(分析="Harmonized版本一致性", 队列="CHARLS", 环节="字段可得性",
                         指标="状态", 估计=float(len(hfiles)>0),
                         E_value=np.nan, E_value_CI限=np.nan,
                         备注=f"Harmonized 数据存在（{len(hfiles)}个文件），但未构建与本设计等价的X/M1/M2/M3/Y字段；列为后续取用项，本次不硬跑"))

    # ---------- 输出 ----------
    df = pd.DataFrame(out_rows)
    df.to_csv(os.path.join(OUTDIR, "稳健性分析结果_v2.csv"), index=False, encoding="utf-8-sig")
    meta = dict(版本="v2.0", 日期="2026-12-08", seed=SEED,
                bootstrap=dict(加权与H3=N_BOOT_HEAVY, 原稿对账=N_BOOT_DELTA),
                口径="稳健性边界，不参与主模型选择；不作因果/中介解释",
                不适用说明=notes,
                数据hash={
                    "charls_individual_long.csv": hashlib.sha256(open(os.path.join(DATADIR,"charls_individual_long.csv"),"rb").read()).hexdigest()[:16],
                    "nhis_individual_panel.csv": hashlib.sha256(open(os.path.join(DATADIR,"nhis_individual_panel.csv"),"rb").read()).hexdigest()[:16],
                    "charls_long_withweight.csv": hashlib.sha256(open(os.path.join(WDIR,"charls_long_withweight.csv"),"rb").read()).hexdigest()[:16],
                },
                总用时秒=round(time.time()-t_all,1))
    with open(os.path.join(OUTDIR, "稳健性元数据_v2.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("\n=== 稳健性结果 ===")
    print(df[["分析","队列","环节","指标","估计","备注"]].to_string(index=False, max_colwidth=70))
    print("\n=== 不适用/数据缺口 ===")
    for x in notes: print(" -", x)
    print(f"\n总用时 {meta['总用时秒']}s")


if __name__ == "__main__":
    main()
