# -*- coding: utf-8 -*-
"""
nhis_design_v1.py —— NHIS 复杂抽样设计的 design-based 方差（补齐原"缺口"）

背景
----
原始 IPUMS extract (nhis_00065.csv.gz) 自带 STRATA / PSU / PERWEIGHT / SAMPWEIGHT。
2026-12-10 重建 `33_build_nhis_individual.py` 后，个体面板已保留 serial/pernum/strata/psu/sampweight，
因此"无 PSU/STRATA 可用"这一限制不再成立，方差可按设计计算。

设计结构（实测）
----
2000-2015：每年 STRATA 300~339 层，PSU 取值仅 2 个 → 每层 2 个 PSU 的成对设计；
2016-2023：每年 52 层，每层约 20 个 PSU（2016 年抽样 redesign）。
跨年合并（分析窗口 2000-2018）时各年为独立抽样，故：
  层(stratum_h) = year × strata
  簇(cluster)   = year × strata × psu
权重：PERWEIGHT（主）。SAMPWEIGHT 仅当年单年分析用，跨年池化不作为主权重。

本脚本产出
----
1) 主关联 Y_func_lim ~ X_z + age + female + race + year FE 的
   - 点估计、常规(WLS iid) SE、按 year 聚类 SE（原稿口径）、design-based Taylor SE
   - 设计效应 deff = (SE_design/SE_iid)^2
2) 三个单段环节 (M1/M2/M3 → Y) 的 ρ 点值 + PSU 簇 bootstrap 95%CI
   （替代原先的行级重抽；行级 CI 同时给出以便比较）
3) 汇总表 → 分析结果/nhis_design_v1.csv

方法要点
----
Taylor 线性化（WLS）：V = (X'WX)^-1 [Σ_h n_h/(n_h-1) Σ_{c∈h} (U_c - Ū_h)(U_c - Ū_h)'] (X'WX)^-1,
U_c = Σ_{i∈c} w_i x_i e_i。
bootstrap：按簇有放回抽 n_cl 个簇，用簇级充分统计量 (X'WX, X'Wy, y'Wy) 重建估计，
不重扫 48 万行；残差平方和由 RSS = y'Wy - 2β'X'Wy + β'(X'WX)β 得到。

运行：/c/Python314/python.exe nhis_design_v1.py
"""
import os
import time
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
PANEL = os.path.join(DATADIR, "nhis_individual_panel.csv")
N_BOOT = 300
SEED = 20261210

os.makedirs(OUTDIR, exist_ok=True)
t0 = time.time()

# ---------------- 1. 读数据，沿用主分析 dropna 口径 ----------------
need = ["X_ind", "Y_func_lim", "M1_distress", "M2_hypertension", "M3_stroke",
        "age", "female", "race", "weight", "strata", "psu", "year"]
df = pd.read_csv(PANEL, low_memory=False)
print("面板行数:", len(df), "| 列:", [c for c in ["strata", "psu", "sampweight"] if c in df.columns])
d = df.dropna(subset=need).copy()
n = len(d)
print("分析样本 N =", n)

# 暴露：全样本 z 标准化（与 单段rho_复核_v1.py 一致；rho 对 X 尺度不变）
x = d["X_ind"].values.astype(float)
xz = (x - x.mean()) / x.std(ddof=0)
d["X_z"] = xz
w = d["weight"].values.astype(float)

# 设计编码
cl_key = pd.MultiIndex.from_frame(d[["year", "strata", "psu"]])
cl_code, cl_uniques = pd.factorize(cl_key)
n_cl = len(cl_uniques)
h_key = pd.MultiIndex.from_frame(d[["year", "strata"]])
h_code, h_uniques = pd.factorize(h_key)
n_h = len(h_uniques)
# 层是簇的属性：把观测级层编码映射到簇级（同簇内 year×strata 唯一，取值一致）
cl_h = np.zeros(n_cl, dtype=int)
cl_h[cl_code] = h_code
print(f"层数 = {n_h} | 簇数 = {n_cl}")

# 每年簇结构概览
struct = (d.groupby(["year", "strata"]).size().reset_index(name="n_psu")
            .groupby("year")["n_psu"].agg(["count", "sum"]))
print("\n每年 (层数, 簇数)：")
print(struct.to_string())


# ---------------- 2. 工具函数 ----------------
def wls_components(X, y, w):
    """返回 (X'WX, X'Wy, y'Wy, Σw)"""
    Xw = X * w[:, None]
    return Xw.T @ X, Xw.T @ y, float(np.sum(w * y * y)), float(w.sum())


def wls_beta(A, B):
    return np.linalg.solve(A, B)


def rss_from_moments(yWy, B, beta, A):
    return float(yWy - 2.0 * beta @ B + beta @ (A @ beta))


def taylor_cov(X, e, w, cl_code, h_code, n_cl, n_h):
    k = X.shape[1]
    u = (X * w[:, None]) * e[:, None]
    U = np.column_stack([np.bincount(cl_code, weights=u[:, j], minlength=n_cl) for j in range(k)])
    cnt = np.bincount(h_code, minlength=n_h).astype(float)
    Ubar = np.column_stack([np.bincount(h_code, weights=U[:, j], minlength=n_h) for j in range(k)])
    Ubar = Ubar / np.maximum(cnt, 1.0)[:, None]
    D = U - Ubar[h_code]
    fac = cnt / np.maximum(cnt - 1.0, 1.0)          # n_h/(n_h-1)
    V = (D * fac[h_code][:, None]).T @ D
    bread = np.linalg.inv(X.T @ (X * w[:, None]))
    return bread @ V @ bread, cnt


def cluster_moments(X, y, w, cl_code, n_cl):
    """按簇累加充分统计量，供簇 bootstrap 重建估计。"""
    k = X.shape[1]
    Xw = X * w[:, None]
    A = np.zeros((n_cl, k, k))
    for a in range(k):
        for b in range(a, k):
            v = np.bincount(cl_code, weights=Xw[:, a] * X[:, b], minlength=n_cl)
            A[:, a, b] = v
            A[:, b, a] = v
    B = np.column_stack([np.bincount(cl_code, weights=Xw[:, j] * y, minlength=n_cl) for j in range(k)])
    C = np.bincount(cl_code, weights=w * y * y, minlength=n_cl)
    Ws = np.bincount(cl_code, weights=w, minlength=n_cl)
    return A, B, C, Ws


# ---------------- 3. 主关联模型 ----------------
# 与 34_nhis_individual_mechanism.py / 单段rho_复核_v1.py 同口径：协变量 age + female + race，不含 year FE
# （year 作为抽样分层进入方差计算，但不进入模型；稿件 R6 报的即此设定）
X = np.column_stack([np.ones(n), xz, d["age"].values, d["female"].values, d["race"].values])
names = ["const", "X_z", "age", "female", "race"]
A, B, yWy, wsum = wls_components(X, d["Y_func_lim"].values.astype(float), w)
beta = wls_beta(A, B)
resid = d["Y_func_lim"].values - X @ beta
rss = rss_from_moments(yWy, B, beta, A)
dfree = n - X.shape[1]
s2 = rss / dfree

bread = np.linalg.inv(A)
se_iid = np.sqrt(np.diag(bread * s2))
# 按 year 聚类（原稿口径）
u = (X * w[:, None]) * resid[:, None]
yc = pd.factorize(d["year"])[0]
Uy = np.column_stack([np.bincount(yc, weights=u[:, j], minlength=d["year"].nunique())
                      for j in range(X.shape[1])])
my = len(Uy)
Vy = (Uy - Uy.mean(0)).T @ (Uy - Uy.mean(0)) * my / (my - 1)
cov_year = bread @ Vy @ bread
se_year = np.sqrt(np.diag(cov_year))

cov_tay, cnt_h = taylor_cov(X, resid, w, cl_code, cl_h, n_cl, n_h)
se_tay = np.sqrt(np.diag(cov_tay))
df_design = n_cl - n_h
print(f"\n主关联（df_design = {int(df_design)}）:")
i = names.index("X_z")
print(f"  β(X_z) = {beta[i]:+.4f}  | iid SE {se_iid[i]:.5f} | year 聚类 SE {se_year[i]:.5f} | "
      f"design SE {se_tay[i]:.5f}")
tcrit = 1.96
print(f"  design 95%CI = [{beta[i]-tcrit*se_tay[i]:+.4f}, {beta[i]+tcrit*se_tay[i]:+.4f}]"
      f"  deff = {(se_tay[i]/se_iid[i])**2:.2f}")

# ---------------- 4. 单段 ρ：点值 + 两种 bootstrap ----------------
covs = ["age", "female", "race"]
Xc = d[covs].values.astype(float)
Y = d["Y_func_lim"].values.astype(float)
rng = np.random.default_rng(SEED)


def stage_setup(mcol, upstream=None):
    M = d[mcol].values.astype(float)
    Xm = np.column_stack([np.ones(n), xz, Xc]) if upstream is None else \
         np.column_stack([np.ones(n), xz, Xc] + [d[u].values.astype(float) for u in upstream])
    Xo = np.column_stack([np.ones(n), xz, M, Xc])
    return M, Xm, Xo


def stage_rho(Xm, Xo, M, Y, A_m, B_m, C_m, Ws_m, A_o, B_o, C_o, Ws_o, draw):
    if draw is not None:
        Am, Bm = A_m[draw].sum(0), B_m[draw].sum(0)
        Ao, Bo = A_o[draw].sum(0), B_o[draw].sum(0)
        Wsm, Wso = Ws_m[draw].sum(), Ws_o[draw].sum()
    else:
        Am, Bm, Wsm = A_m.sum(0), B_m.sum(0), Ws_m.sum()
        Ao, Bo, Wso = A_o.sum(0), B_o.sum(0), Ws_o.sum()
    bm = np.linalg.solve(Am, Bm)
    bo = np.linalg.solve(Ao, Bo)
    # 残差平方和由矩量重建
    rss_m = float(C_m[(draw if draw is not None else slice(None))].sum()
                  - 2 * bm @ Bm + bm @ (Am @ bm))
    rss_o = float(C_o[(draw if draw is not None else slice(None))].sum()
                  - 2 * bo @ Bo + bo @ (Ao @ bo))
    sm = np.sqrt(rss_m / Wsm)
    sy = np.sqrt(rss_o / Wso)
    b = bo[2]                                    # Xo 第 3 列 = M
    return abs(b) * sm / sy, b, sm, sy


def run_stage(mcol, upstream, label):
    M, Xm, Xo = stage_setup(mcol, upstream)
    A_m, B_m, C_m, Ws_m = cluster_moments(Xm, M, w, cl_code, n_cl)
    A_o, B_o, C_o, Ws_o = cluster_moments(Xo, Y, w, cl_code, n_cl)
    rho, b, sm, sy = stage_rho(Xm, Xo, M, Y, A_m, B_m, C_m, Ws_m, A_o, B_o, C_o, Ws_o, None)
    # PSU 簇 bootstrap
    rhos_cl = np.empty(N_BOOT)
    for k in range(N_BOOT):
        draw = rng.integers(0, n_cl, n_cl)
        rhos_cl[k] = stage_rho(Xm, Xo, M, Y, A_m, B_m, C_m, Ws_m,
                               A_o, B_o, C_o, Ws_o, draw)[0]
    # 行级对照：直接引用 单段rho_复核_v1.csv 的既有区间（同口径，避免重复 48 万行 × 300 次重拟合）
    ci_cl = np.percentile(rhos_cl, [2.5, 97.5])
    ci_row = ROW_CI.get(label, (np.nan, np.nan))
    print(f"  {label:16s} ρ={rho:.4f}  b={b:+.5f} σm={sm:.4f} σy={sy:.4f} | "
          f"PSU簇CI [{ci_cl[0]:.4f},{ci_cl[1]:.4f}] | 行级CI [{ci_row[0]:.4f},{ci_row[1]:.4f}]")
    return dict(指标=label, rho=round(rho, 4), b=round(b, 5), sigma_m=round(sm, 4),
                sigma_y=round(sy, 4), CI_lo_psu=round(ci_cl[0], 4), CI_hi_psu=round(ci_cl[1], 4),
                CI_lo_row=round(ci_row[0], 4), CI_hi_row=round(ci_row[1], 4),
                boot_sd_psu=round(rhos_cl.std(ddof=1), 4), boot_sd_row=np.nan)


print("\n单段 ρ（design-based PSU 簇 bootstrap vs 原行级）：")
# 原行级 bootstrap 区间（来自 单段rho_复核_v1.csv，作同口径对照）
_prev = pd.read_csv(os.path.join(OUTDIR, "单段rho_复核_v1.csv"))
_prev = _prev[_prev["队列"] == "NHIS"]
ROW_CI = {r["环节"]: (float(r["CI下限"]), float(r["CI上限"])) for _, r in _prev.iterrows()}
rows = []
# 主口径：中介方程 M_k ~ X + 协变量（不含上游 M），与表 3 报告值同口径
rows.append(run_stage("M1_distress", None, "M1_distress→Y"))
rows.append(run_stage("M2_hypertension", None, "M2_hypertension→Y"))
rows.append(run_stage("M3_stroke", None, "M3_stroke→Y"))

res = pd.DataFrame(rows)
out = os.path.join(OUTDIR, "nhis_design_v1.csv")
res.to_csv(out, index=False, encoding="utf-8-sig")
print("\n>>> 已保存:", out)

# ---------------- 5. 主关联：两种权重口径各算一次 design SE ----------------
def main_design(ww, tag):
    Aa, Bb, yWy_a, _ = wls_components(X, Y, ww)
    bb = wls_beta(Aa, Bb)
    ee = Y - X @ bb
    rss_a = rss_from_moments(yWy_a, Bb, bb, Aa)
    se_i = np.sqrt(np.diag(np.linalg.inv(Aa) * (rss_a / (n - X.shape[1]))))
    cov_a, _ = taylor_cov(X, ee, ww, cl_code, cl_h, n_cl, n_h)
    se_t = np.sqrt(np.diag(cov_a))
    j = names.index("X_z")
    print(f"  主关联[{tag}] β={bb[j]:+.5f} | iid SE {se_i[j]:.5f} | design SE {se_t[j]:.5f} "
          f"| design 95%CI [{bb[j]-1.96*se_t[j]:+.4f}, {bb[j]+1.96*se_t[j]:+.4f}] | deff {(se_t[j]/se_i[j])**2:.2f}")
    return dict(指标=f"主关联 β(X_z) 每1SD（{tag}）", rho=np.nan, b=round(float(bb[j]), 5),
                sigma_m=np.nan, sigma_y=np.nan,
                CI_lo_psu=round(float(bb[j]-1.96*se_t[j]), 4),
                CI_hi_psu=round(float(bb[j]+1.96*se_t[j]), 4),
                CI_lo_row=np.nan, CI_hi_row=np.nan,
                boot_sd_psu=round(float(se_t[j]), 5),
                boot_sd_row=round(float((se_t[j]/se_i[j])**2), 2))


print("\n主关联：两种权重口径 × design-based 方差")
m_unw = pd.DataFrame([main_design(np.ones(n), "未加权 OLS=表5 现口径")])
m_w = pd.DataFrame([main_design(w, "加权 WLS=表3 口径")])

out = os.path.join(OUTDIR, "nhis_design_v1.csv")
pd.concat([m_unw, m_w, res]).to_csv(out, index=False, encoding="utf-8-sig")
print("\n>>> 已保存:", out)
print(f"用时 {time.time()-t0:.1f}s")
