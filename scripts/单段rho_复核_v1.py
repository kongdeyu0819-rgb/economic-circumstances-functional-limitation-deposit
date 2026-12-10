# -*- coding: utf-8 -*-
"""
单段 Imai rho 独立复算 v1（2026-12-08）

用途
----
把论文1 表3 里报过的"单段 Imai rho"（M_k→Y，k=1,2,3）用一份**干净脚本**独立重算：
  - 不含任何按 X 分层 / 中位数二分 / 组内重新标准化的逻辑（旧脚本 v3 的作废部分一律不复现）；
  - 目的是 (a) 复现旧文件中仍有参考价值的 rho 数值、(b) 补报旧文件漏掉的 M1→Y；
  - 另给每个 rho 配 95% 区间（聚类 / 行级 bootstrap，百分位法）。

口径（与旧实现 交互分层补跑_v3.py 的 single_stage_rho 逐行等价，但重写、无分层）
  中介模型  M_k ~ X_z + 协变量 (+FE)          -> bm, em = M_k - Dm0 @ bm
  结局模型  Y   ~ X_z + M_k + 协变量 (+FE)     -> by, ey = Y - Dm @ by
  b        = by[ M_k 的系数 ]
  sigma_m  = 残差标准差(em)     无权重用 ddof=1 标准差；有权重 sqrt(sum w e^2 / sum w)
  sigma_y  = 残差标准差(ey)     同上
  rho      = |b| * sigma_m / sigma_y

样本：沿用主分析 dropna 口径（X、Y、M1、M2、M3、协变量、wave、weight 全部非缺失）。
只读原始数据；不写任何既有文件；输出到 分析结果/ 下的两个新文件（_v1）。

运行：/c/Python314/python.exe 单段rho_复核_v1.py
"""
import os
import time
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"

SEED = 20261208
N_BOOT = 300                       # 每个单元格的 bootstrap 重抽次数（聚类/行级）
TOL_REPRO = 1e-3                   # 复现容差（与旧文件 4 位小数比对）

# 旧文件 交互分层与单段rho_v3.csv 中"单段Imai-rho"行的 rho 值（仅用于复现校验，不参与任何计算）
OLD_RHO = {
    ("CHARLS", "M1_cesd10"): 0.2871,
    ("CHARLS", "M2_hypertension"): 0.0709,
    ("CHARLS", "M3_stroke"): 0.1043,
    ("NHIS", "M1_distress"): 0.3083,
    ("NHIS", "M2_hypertension"): 0.1578,
    ("NHIS", "M3_stroke"): 0.0875,
}
OLD_N = {"CHARLS": 35209, "NHIS": 485310}


# ----------------------------------------------------------------------------- 设计矩阵
def build_design(df, xcol, mcols, covs, fe_cols):
    """返回 (Z, names)。列顺序：const, X_z, M1..Mk, 协变量, FE 哑变量(第一水平为参照)。
    与旧脚本 design() 语义一致（旧脚本用 pd.get_dummies(drop_first=True)，此处手写等价实现，
    便于按列名取系数、避免位置索引出错）。"""
    names = ["const", xcol] + list(mcols) + list(covs)
    parts = [np.ones((len(df), 1)), df[[xcol]].values.astype(float)]
    for c in list(mcols) + list(covs):
        parts.append(df[[c]].values.astype(float))
    fe_names = []
    for c in fe_cols:
        levels = sorted(pd.unique(df[c].dropna()))     # 与 get_dummies 一致：排序后去第一个
        for lv in levels[1:]:
            nm = f"{c}_{lv}"
            fe_names.append(nm)
            names.append(nm)
            parts.append((df[c].values == lv).astype(float).reshape(-1, 1))
    return np.hstack(parts), names, fe_names


# ----------------------------------------------------------------------------- 加权最小二乘
def wls(X, y, w=None):
    """与旧脚本 wls() 等价：正规方程直接解（只用于点估计/一致性校验）。"""
    if w is None:
        return np.linalg.solve(X.T @ X, X.T @ y)
    XtW = X.T * w[None, :]
    return np.linalg.solve(XtW @ X, XtW @ y)


def sigma_unweighted(e):
    return float(e.std(ddof=1))


def sigma_weighted(e, w):
    return float(np.sqrt(np.average(e ** 2, weights=w)))


# ----------------------------------------------------------------------------- 直接拟合（点估计 + 校验旧实现）
def direct_stage(Z, names, w, y, mv, out_cols, med_cols, weighted, mname):
    """直接按旧脚本方式拟合两个方程，返回 (b, sigma_m, sigma_y, rho)。
    out_cols 为结局模型的列名列表（含 mname），med_cols 为中介模型的列名列表。"""
    sub_o = [names.index(c) for c in out_cols]
    sub_m = [names.index(c) for c in med_cols]
    Xo, Xm = Z[:, sub_o], Z[:, sub_m]
    by = wls(Xo, y, w if weighted else None)
    bm = wls(Xm, mv, w if weighted else None)
    ey = y - Xo @ by
    em = mv - Xm @ bm
    sm = sigma_weighted(em, w) if weighted else sigma_unweighted(em)
    sy = sigma_weighted(ey, w) if weighted else sigma_unweighted(ey)
    b = float(by[out_cols.index(mname)])
    rho = abs(b) * sm / sy if sy > 0 else np.nan
    return b, sm, sy, rho


# ----------------------------------------------------------------------------- 聚合（供 bootstrap 复用）
def aggregates(Z, wv, vecs):
    """A = Z'(wZ), g[v] = Z'(w v), s[v] = w·v^2"""
    Zw = Z * wv[:, None]
    A = Zw.T @ Z
    g = {k: Zw.T @ v for k, v in vecs.items()}
    s = {k: float(wv @ (v * v)) for k, v in vecs.items()}
    return A, g, s


def stage_from_agg(A, g, s, sub_o, sub_m, wsum, weighted, mname, out_cols):
    io, im = np.ix_(sub_o, sub_o), np.ix_(sub_m, sub_m)
    by = np.linalg.solve(A[io], g["y"][sub_o])
    bm = np.linalg.solve(A[im], g[mname][sub_m])
    ssr_y = float(by @ A[io] @ by - 2 * by @ g["y"][sub_o] + s["y"])
    ssr_m = float(bm @ A[im] @ bm - 2 * bm @ g[mname][sub_m] + s[mname])
    if ssr_y <= 0 or ssr_m <= 0:
        return None
    den = wsum if weighted else max(wsum - 1.0, 1.0)
    sy = np.sqrt(ssr_y / den)
    sm = np.sqrt(ssr_m / den)
    b = float(by[out_cols.index(mname)])
    if sy <= 0:
        return None
    return b, sm, sy, abs(b) * sm / sy


# ----------------------------------------------------------------------------- 单队列
def run_cohort(tag, df, xcol, ycol, mcols, covs, fe_cols, wcol,
               cluster_col, cluster_label, cluster_reason, n_boot=N_BOOT, seed=SEED,
               sensitivity=False):
    t0 = time.time()
    need = [xcol, ycol] + list(mcols) + list(covs) + list(fe_cols) + ([wcol] if wcol else [])
    d = df.dropna(subset=need).copy()
    # 暴露 z 标准化（与旧脚本一致：在全分析样本上 ddof=0）。注：rho 对 X 的尺度不变，
    # 因此 X_z 的标准化范围（全样本/波次内）不影响 rho —— 见说明 md。
    xsd = d[xcol].std(ddof=0)
    d["X_z"] = (d[xcol] - d[xcol].mean()) / xsd

    Z, names, fe_names = build_design(d, "X_z", mcols, covs, fe_cols)
    n = len(d)
    weighted = wcol is not None
    w = d[wcol].values.astype(float) if weighted else np.ones(n)
    Y = d[ycol].values.astype(float)
    Mv = {k: d[k].values.astype(float) for k in mcols}
    vecs = {"y": Y}
    vecs.update(Mv)

    cov_plus_fe = list(covs) + fe_names
    base = ["const", "X_z"] + cov_plus_fe

    # 聚类代码
    if cluster_col is None:
        codes = np.arange(n)
        n_clusters = n
    else:
        codes, _ = pd.factorize(d[cluster_col].values)
        n_clusters = int(codes.max()) + 1

    A0, g0, s0 = aggregates(Z, w, vecs)
    wsum0 = float(w.sum())

    rows = []
    sens_rows = []
    for mname in mcols:
        out_cols = base + [mname]                      # Y ~ X + Mk + covs + FE
        med_cols = base                                # Mk ~ X + covs + FE（主口径：不含上游 M）
        sub_o = [names.index(c) for c in out_cols]
        sub_m = [names.index(c) for c in med_cols]

        # 点估计：直接拟合（透明、与旧实现逐行等价）
        b, sm, sy, rho = direct_stage(Z, names, w, Y, Mv[mname], out_cols, med_cols, weighted, mname)
        # 校验：聚合路径必须给出同一个数
        chk = stage_from_agg(A0, g0, s0, sub_o, sub_m, wsum0, weighted, mname, out_cols)
        assert chk is not None and abs(chk[3] - rho) < 1e-10, (tag, mname, chk, rho)

        # bootstrap
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            cnt = np.bincount(rng.integers(0, n_clusters, n_clusters), minlength=n_clusters)
            wv = w * cnt[codes]
            if wv.sum() <= 0:
                continue
            Ab, gb, sb = aggregates(Z, wv, vecs)
            try:
                r = stage_from_agg(Ab, gb, sb, sub_o, sub_m, float(wv.sum()), weighted, mname, out_cols)
            except np.linalg.LinAlgError:
                r = None
            if r is not None and np.isfinite(r[3]):
                boots.append(r[3])
        boots = np.array(boots)
        if len(boots) >= 10:
            lo, hi = np.percentile(boots, [2.5, 97.5])
        else:
            lo = hi = np.nan

        old = OLD_RHO.get((tag, mname))
        repro = "-"
        if old is not None:
            repro = "是" if abs(round(rho, 4) - old) <= TOL_REPRO else "否"
        note = f"聚类单位={cluster_label}（簇数{n_clusters}）"
        if old is not None and repro == "否":
            note += f"；旧值{old:.4f}，差{rho - old:+.4f}"

        rows.append(dict(队列=tag, 环节=f"{mname}→Y", b=round(b, 6),
                         sigma_m=round(sm, 6), sigma_y=round(sy, 6), rho=round(rho, 4),
                         CI下限=round(lo, 4) if np.isfinite(lo) else "",
                         CI上限=round(hi, 4) if np.isfinite(hi) else "",
                         有效bootstrap=len(boots), N=n, 是否复现旧值=repro, 备注=note))

        # 敏感性：中介模型纳入上游 M（仅稳健性，不进主表）
        if sensitivity:
            up = [m for m in mcols[:mcols.index(mname)] if m != mname]
            med_cols_s = base + up if up else base
            sub_m_s = [names.index(c) for c in med_cols_s]
            bs, sms, sys, rhos = direct_stage(Z, names, w, Y, Mv[mname], out_cols,
                                             med_cols_s, weighted, mname)
            sens_rows.append(dict(队列=tag, 环节=f"{mname}→Y",
                                  中介模型上级M=("+".join(up) if up else "无"),
                                  b=round(b, 6), sigma_m=round(sms, 6), sigma_y=round(sys, 6),
                                  rho_主口径=round(rho, 4), rho_含上游M=round(rhos, 4),
                                  Δrho=round(rhos - rho, 4), N=n))
    print(f"[{tag}] N={n} 簇={n_clusters} 用时{time.time()-t0:.1f}s")
    return rows, sens_rows, dict(tag=tag, N=n, n_clusters=n_clusters,
                                 cluster_label=cluster_label, cluster_reason=cluster_reason,
                                 weighted=weighted, fe=list(fe_cols),
                                 n_boot=n_boot)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"), low_memory=False)
    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"), low_memory=False)

    all_rows, all_sens, meta = [], [], []

    # CHARLS：FE=wave，无权重，聚类=ID（个体跨波次重复，必须按个体重抽）
    r, s, m = run_cohort(
        "CHARLS", c, "X_ind_lag", "Y_rehab_any",
        ["M1_cesd10", "M2_hypertension", "M3_stroke"],
        ["female", "age", "rural"], ["wave"], None,
        cluster_col="ID", cluster_label="个体ID(ID)",
        cluster_reason="CHARLS 为同一样本跨 2013/2015/2018 三轮随访的面板数据，同一 ID 出现多行且"
                       "wave 固定变量与个体内相关均存在；按 ID 整簇重抽可保留个体内重复结构、"
                       "并使 wave 各水平在每个重抽样本中都存在（避免哑变量塌陷）。",
        sensitivity=True)
    all_rows += r; all_sens += s; meta.append(m)

    # NHIS：无 FE，权重=weight。
    # 主区间：行级（个体）重抽 —— 数据交付版无个体标识(SEQNO) 也无 STRATA/PSU，实为重复横断面；
    # 敏感性：按 year 整簇重抽（仅 19 簇，低于 30，百分位区间偏窄/不稳，仅作对照）。
    r, s, m = run_cohort(
        "NHIS", n, "X_ind", "Y_func_lim",
        ["M1_distress", "M2_hypertension", "M3_stroke"],
        ["age", "female", "race"], [], "weight",
        cluster_col=None, cluster_label="行级(个体)",
        cluster_reason="交付版 nhis_individual_panel.csv 无个体标识(SEQNO)、无 STRATA/PSU，"
                       "各年为独立横断面抽样（19 年 × 约 3 万人），个体不可跨年链接，"
                       "故主区间按行级(个体)重抽，相当于把每行视为独立个体；"
                       "代价是忽略 NHIS 复杂抽样设计的方差膨胀，区间可能偏窄。"
                       "年份整簇重抽仅 19 簇、远低于 30 的经验下限，单列敏感性表。",
        sensitivity=True)
    all_rows += r; all_sens += s; meta.append(m)

    # 年份聚类敏感性（仅 NHIS）
    r, s, m = run_cohort(
        "NHIS", n, "X_ind", "Y_func_lim",
        ["M1_distress", "M2_hypertension", "M3_stroke"],
        ["age", "female", "race"], [], "weight",
        cluster_col="year", cluster_label="年份(year)",
        cluster_reason="把 year 当作设计/时间簇整簇重抽；仅 19 簇，百分位区间不稳，只作对照。",
        seed=SEED + 1, sensitivity=False)
    year_rows = r
    meta.append(m)

    out = pd.DataFrame(all_rows)
    out_path = os.path.join(OUTDIR, "单段rho_复核_v1.csv")
    out.to_csv(out_path, index=False, encoding="utf-8-sig")

    sens_path = os.path.join(OUTDIR, "单段rho_复核_敏感性_v1.csv")
    pd.DataFrame(all_sens).to_csv(sens_path, index=False, encoding="utf-8-sig")

    yr_path = os.path.join(OUTDIR, "单段rho_复核_年份聚类_v1.csv")
    pd.DataFrame(year_rows).to_csv(yr_path, index=False, encoding="utf-8-sig")

    print(out.to_string(index=False))
    print("\n敏感性(含上游M)：")
    print(pd.DataFrame(all_sens).to_string(index=False))
    print("\n年份聚类：")
    print(pd.DataFrame(year_rows).to_string(index=False))
    print("\n输出:", out_path)
    print("输出:", sens_path)
    print("输出:", yr_path)
    for m in meta:
        print(f"[meta] {m}")


if __name__ == "__main__":
    main()
