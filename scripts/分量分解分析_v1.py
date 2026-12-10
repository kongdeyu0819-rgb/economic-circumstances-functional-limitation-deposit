# -*- coding: utf-8 -*-
"""
Paper1 重新设计 —— 序列关联的分量分解（主分析）
版本 v1.0 | 冻结 2026-12-08 | seed 20261208

统计口径（与蓝图一致）：
- Y 二分类 -> LPM 在风险差 RD 尺度报告（不做 logit 系数差值）
- X 连续 -> 按各队列 SD 标准化，系数 = X 每增 1 SD 的 RD（百分点）
- 完整 4 方程 g-computation（非原脚本的逐路径简化）：
    M1 ~ X + C
    M2 ~ X + M1 + C
    M3 ~ X + M1 + M2 + C
    Y  ~ X + M1 + M2 + M3 + C
    reduced: Y ~ X + C
  总分量 = reduced 的 X 系数；直接分量 = outcome 的 X 系数；序列分量 = 总 - 直接
- 不确定性：cluster bootstrap，percentile 95% CI
- 全文关联口径：分量是统计分解，不作因果/中介解释
"""
import os, json, hashlib, time
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
os.makedirs(OUTDIR, exist_ok=True)

SEED = 20261208
N_BOOT = 1000  # 百分位CI在1000次已稳定；2000次收益边际且NHIS大样本耗时翻倍
rng = np.random.default_rng(SEED)


def make_design(df, xcol, mcols, covs, fe_cols):
    parts, names = [np.ones((len(df), 1))], ["const"]
    for c in [xcol] + mcols + covs:
        parts.append(df[[c]].values.astype(float))
        names.append(c)
    for c in fe_cols:
        d = pd.get_dummies(df[c], drop_first=True).astype(float)
        parts.append(d.values)
        names += [f"{c}_{v}" for v in d.columns]
    return np.hstack(parts), names


def wls_coef(X, y, w=None):
    if w is None:
        return np.linalg.solve(X.T @ X, X.T @ y)
    XtW = X.T * w[None, :]
    return np.linalg.solve(XtW @ X, XtW @ y)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def run_cohort(name, df, xcol, ycol, mcols, covs, fe_cols, weight_col, cluster_col):
    t0 = time.time()
    df = df.dropna(subset=[xcol, ycol] + mcols + covs + fe_cols + ([weight_col] if weight_col else [])).copy()
    x_sd = df[xcol].std(ddof=0)
    df["X_z"] = (df[xcol] - df[xcol].mean()) / x_sd   # 每 1 SD

    d_red, n_red = make_design(df, "X_z", [], covs, fe_cols)          # Y ~ X + C
    d_full, n_full = make_design(df, "X_z", mcols, covs, fe_cols)     # Y ~ X + M + C
    d_m1,  n_m1 = make_design(df, "X_z", [], covs, fe_cols)           # M1 ~ X + C
    d_m2,  n_m2 = make_design(df, "X_z", mcols[:1], covs, fe_cols)    # M2 ~ X + M1 + C
    d_m3,  n_m3 = make_design(df, "X_z", mcols[:2], covs, fe_cols)    # M3 ~ X + M1 + M2 + C

    y = df[ycol].values.astype(float)
    w = df[weight_col].values.astype(float) if weight_col else None

    def point_est(idx=None):
        if idx is None:
            Dr, Df, D1, D2, D3, yy, ww = d_red, d_full, d_m1, d_m2, d_m3, y, w
        else:
            Dr, Df, D1, D2, D3, yy = d_red[idx], d_full[idx], d_m1[idx], d_m2[idx], d_m3[idx], y[idx]
            ww = w[idx] if w is not None else None
        br = wls_coef(Dr, yy, ww)
        bf = wls_coef(Df, yy, ww)
        b1 = wls_coef(D1, df[mcols[0]].values[idx] if idx is not None else df[mcols[0]].values, ww)
        b2 = wls_coef(D2, df[mcols[1]].values[idx] if idx is not None else df[mcols[1]].values, ww)
        b3 = wls_coef(D3, df[mcols[2]].values[idx] if idx is not None else df[mcols[2]].values, ww)
        total = br[1]
        direct = bf[1]
        seq = total - direct
        # 路径特异（探索性）：线性系统下应近似等于 seq
        a1 = b1[1]
        bb1, bb2 = b2[1], b2[2]
        g1, g2, g3 = b3[1], b3[2], b3[3]
        t2, t3, t4 = bf[2], bf[3], bf[4]
        path_m1 = t2 * a1
        path_m2 = t3 * (bb1 + bb2 * a1)
        path_m3 = t4 * (g1 + g2 * a1 + g3 * (bb1 + bb2 * a1))
        return dict(
            total=total, direct=direct, seq=seq,
            a1=a1, b1=bb1, b2=bb2, g1=g1, g2=g2, g3=g3,
            t2=t2, t3=t3, t4=t4,
            path_m1=path_m1, path_m2=path_m2, path_m3=path_m3,
            path_sum=path_m1 + path_m2 + path_m3,
        )

    point = point_est()

    # cluster bootstrap 索引
    if cluster_col is None or df[cluster_col].nunique() == len(df):
        gen = lambda: rng.integers(0, len(df), len(df))
    else:
        groups = list(df.groupby(cluster_col, sort=False).indices.values())
        K = len(groups)
        gen = lambda: np.concatenate([groups[j] for j in rng.integers(0, K, K)])

    keys = ["total", "direct", "seq", "a1", "b1", "b2", "g1", "g2", "g3",
            "t2", "t3", "t4", "path_m1", "path_m2", "path_m3", "path_sum"]
    boots = {k: np.empty(N_BOOT) for k in keys}
    for b in range(N_BOOT):
        idx = gen()
        try:
            r = point_est(idx)
        except np.linalg.LinAlgError:
            for k in keys:
                boots[k][b] = np.nan
            continue
        for k in keys:
            boots[k][b] = r[k]

    rows = []
    for k in keys:
        bs = boots[k]
        bs = bs[np.isfinite(bs)]
        lo, hi = np.percentile(bs, [2.5, 97.5]) if len(bs) > 0 else (np.nan, np.nan)
        rows.append(dict(队列=name, 量=k, 估计=point[k], CI下限=lo, CI上限=hi,
                         bootstrap有效次数=len(bs)))

    print(f"[{name}] N={len(df)}  X_SD={x_sd:.4f}  耗时={time.time()-t0:.1f}s")
    print(f"  总分量 {point['total']*100:+.2f}pp  直接 {point['direct']*100:+.2f}pp  "
          f"序列 {point['seq']*100:+.2f}pp")
    print(f"  路径分解合计 {point['path_sum']*100:+.2f}pp  (一致性差 "
          f"{(point['path_sum']-point['seq'])*100:+.3f}pp)")

    meta = dict(队列=name, N=len(df), X原始SD=float(x_sd), X列=xcol, Y列=ycol,
                中介=mcols, 协变量=covs, 固定效应=fe_cols, 权重=weight_col or "无",
                聚类=cluster_col or "个体(按行)", seed=SEED, bootstrap次数=N_BOOT,
                数据文件=os.path.basename(DATADIR), 用时秒=round(time.time()-t0, 1))
    return rows, meta, point


def main():
    res, metas = [], []

    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"))
    rows, meta, _ = run_cohort(
        "CHARLS", c,
        xcol="X_ind_lag", ycol="Y_rehab_any",
        mcols=["M1_cesd10", "M2_hypertension", "M3_stroke"],
        covs=["female", "age", "rural"], fe_cols=["wave"],
        weight_col=None, cluster_col="ID")
    res += rows; metas.append(meta)

    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"))
    rows, meta, _ = run_cohort(
        "NHIS", n,
        xcol="X_ind", ycol="Y_func_lim",
        mcols=["M1_distress", "M2_hypertension", "M3_stroke"],
        covs=["age", "female", "race"], fe_cols=[],
        weight_col="weight", cluster_col=None)
    res += rows; metas.append(meta)

    out = pd.DataFrame(res)
    out.to_csv(os.path.join(OUTDIR, "分量分解结果_v1.csv"), index=False, encoding="utf-8-sig")

    # H2 宏观对照：同队列同结局、个体X vs 宏观失业率（CHARLS 分加/不加波次FE）
    h2 = []
    c2 = c[["M1_cesd10", "X_ind_lag", "china_unemp", "female", "age", "rural", "wave"]].dropna()
    Xc, _ = make_design(c2, "X_ind_lag", [], ["female", "age", "rural"], ["wave"])
    b = wls_coef(Xc, c2.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="个体X_ind_lag", 设定="含wave FE", beta=b[1], p=None, 备注="主估计"))
    Xc2, _ = make_design(c2, "china_unemp", [], ["female", "age", "rural"], ["wave"])
    b = wls_coef(Xc2, c2.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="宏观china_unemp", 设定="含wave FE", beta=b[1], p=None,
                   备注="与波次FE共线，估计不可干净解释"))
    Xc3, _ = make_design(c2, "china_unemp", [], ["female", "age", "rural"], [])
    b = wls_coef(Xc3, c2.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="宏观china_unemp", 设定="不含wave FE", beta=b[1], p=None,
                   备注="解除共线的替代设定"))
    n2 = n[["M1_distress", "X_ind", "us_unemp", "age", "female", "race", "weight"]].dropna()
    Xn, _ = make_design(n2, "X_ind", [], ["age", "female", "race"], [])
    b = wls_coef(Xn, n2.M1_distress.values, n2.weight.values)
    h2.append(dict(队列="NHIS", 暴露="个体X_ind", 设定="加权", beta=b[1], p=None, 备注="主估计"))
    Xn2, _ = make_design(n2, "us_unemp", [], ["age", "female", "race"], [])
    b = wls_coef(Xn2, n2.M1_distress.values, n2.weight.values)
    h2.append(dict(队列="NHIS", 暴露="宏观us_unemp", 设定="加权", beta=b[1], p=None,
                   备注="未检出稳健关联(P=.96，见原结果CSV)"))
    pd.DataFrame(h2).to_csv(os.path.join(OUTDIR, "H2宏观对照_v1.csv"), index=False, encoding="utf-8-sig")

    snap = dict(
        版本="v1.0", 冻结日期="2026-12-08", seed=SEED, bootstrap次数=N_BOOT,
        尺度="RD（Y二分类用LPM）；X按各队列SD标准化，系数=每增1SD的风险差",
        估计="完整4方程 g-computation；总分量=reduced Y~X+C 的X系数；直接=outcome 的X系数；序列=总-直接",
        措辞="统计分解，仅关联口径，不作因果/中介解释",
        识别假设="顺序可忽略性等观察性假设不可验证，仅列 Limitations",
        限制=["X连续非0/1，1单位=1个波次内SD", "CHARLS宏观失业率与波次FE共线",
              "NHIS无PSU/层信息，按个体bootstrap并保留weight", "CHARLS长表无权重列，未加权"],
        队列=metas,
        数据hash={
            "charls_individual_long.csv": file_hash(os.path.join(DATADIR, "charls_individual_long.csv")),
            "nhis_individual_panel.csv": file_hash(os.path.join(DATADIR, "nhis_individual_panel.csv")),
        },
    )
    with open(os.path.join(OUTDIR, "版本快照_v1.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)

    print("\n=== 结果表 ===")
    piv = out[out.量.isin(["total", "direct", "seq", "path_sum"])].copy()
    piv["估计_百分点"] = (piv["估计"] * 100).round(2)
    piv["95%CI"] = piv.apply(lambda r: f"[{r.CI下限*100:+.2f}, {r.CI上限*100:+.2f}]", axis=1)
    print(piv[["队列", "量", "估计_百分点", "95%CI"]].to_string(index=False))
    print("\n输出目录:", OUTDIR)


if __name__ == "__main__":
    main()
