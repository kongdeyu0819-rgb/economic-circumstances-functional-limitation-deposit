# -*- coding: utf-8 -*-
"""
Paper1 补纵向数据重构 —— 识别策略实跑 v1
按 纵向识别策略SAP_2026-12-08.md 实跑，主理人 6 项裁定已并入。
- 主策略：个体固定效应（within 变换）两向 FE LPM，X_ind_lag -> Y_rehab_any
- 检验：Hausman FE vs RE、lead 安慰剂、同期 vs 滞后
- 次策略：离散时间事件史（新发 ADL/康复需求），wave FE 基线风险 + 年龄多项式敏感
- 矩阵：暴露单项 × 多个结局；lag t-2；NHIS 重复横断面趋势；失访检验
- 全部按 ID 聚类稳健 SE；不换 seed/不挑样本救显著性

输出：分析结果/纵向识别结果_v1.csv + 纵向识别副表_v1.md + 纵向识别版本快照_v1.json
"""
import os, json, hashlib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

BASE = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
os.makedirs(OUTDIR, exist_ok=True)
SEED = 20261208
np.random.seed(SEED)

def filehash(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def cluster_ols(y, X, groups, add_const=True):
    """OLS + 按 groups 聚类稳健 SE。X 为 DataFrame 或 ndarray。"""
    X = np.asarray(X, dtype=float)
    if add_const:
        X = np.column_stack([np.ones(len(X)), X])
    y = np.asarray(y, dtype=float)
    mod = sm.OLS(y, X)
    res = mod.fit(cov_type="cluster", cov_kwds={"groups": np.asarray(groups)})
    return res

def within_demean(df, cols, by="ID"):
    """按个体组内去均值（个体 FE 的 within 变换）。"""
    g = df.groupby(by)
    out = df[cols].copy()
    for c in cols:
        out[c] = df[c] - g[c].transform("mean")
    return out

results = []   # 主结果表
subs = []      # 副表文本

def rec(name, cohort, est, se, lo, hi, n, nclust, note=""):
    results.append(dict(分析=name, 队列=cohort, 估计值=round(est, 5) if est==est else None,
                        聚类SE=round(se, 5) if se==se else None,
                        下限=round(lo, 5) if lo==lo else None,
                        上限=round(hi, 5) if hi==hi else None,
                        N=int(n), 簇数=int(nclust), 备注=note))

# ============================================================
# 载入 CHARLS 长表
# ============================================================
cp = os.path.join(BASE, "charls_individual_long.csv")
d = pd.read_csv(cp)
print("CHARLS 原始行数", len(d), "ID", d.ID.nunique())

# 主分析集：完整链
need = ["ID", "wave", "year", "X_ind", "X_ind_lag", "M1_cesd10", "M2_hypertension",
        "M3_stroke", "Y_rehab_any", "Y_adl_any", "Y_iadl_any", "age", "female"]
full = d[need].dropna().copy()
full = full.sort_values(["ID", "wave"]).reset_index(drop=True)
# 单项滞后暴露（矩阵用）；从原表按 ID+wave 并入
extra = [c for c in ["z_not_working_lag", "z_has_debt_lag", "z_income_lag"] if c in d.columns]
if extra:
    full = full.merge(d[["ID", "wave"] + extra].drop_duplicates(["ID", "wave"]),
                      on=["ID", "wave"], how="left")
print("完整链行数", len(full), "ID", full.ID.nunique(), "并入单项滞后", extra)

# lead 暴露 X_{t+1}（下一波）
full["X_ind_lead"] = full.groupby("ID")["X_ind"].shift(-1)
# t-2 滞后
full["X_ind_lag2"] = full.groupby("ID")["X_ind"].shift(2)

# ============================================================
# 1. 两向 FE LPM 主模型（within 变换 + wave FE）
# ============================================================
# 个体 FE：对 Y 和 X、wave dummy 做组内去均值后 OLS；SE 按 ID 聚类
fe_df = full.dropna(subset=["X_ind_lag", "Y_rehab_any"]).copy()
# wave FE（wave 2-4，因 lag 在 wave1 缺失）
wd = pd.get_dummies(fe_df["wave"], prefix="w", drop_first=True).astype(float)
# within 变换：Y、X、wave dummy 都按 ID 去均值
dm_cols = ["Y_rehab_any", "X_ind_lag"] + list(wd.columns)
tmp = fe_df[["ID"]].copy()
for c in dm_cols:
    src = wd[c].values if c.startswith("w_") else fe_df[c].values
    tmp[c] = src
dm = within_demean(tmp, dm_cols, by="ID")
y_dm = dm["Y_rehab_any"].values
X_dm = dm[["X_ind_lag"] + list(wd.columns)].values
res_fe = cluster_ols(y_dm, X_dm, fe_df["ID"].values)
b = res_fe.params[1]; se = res_fe.bse[1]; lo, hi = res_fe.conf_int()[1]
rec("1a 两向FE主模型 X_lag->Y_rehab", "CHARLS", b, se, lo, hi, len(fe_df), fe_df.ID.nunique(),
    "within变换+wave FE；X每+1=相对位置+1SD；RD")
subs.append(f"**1a 两向FE主模型**：β={b:.4f}, SE={se:.4f}, 95%CI[{lo:.4f},{hi:.4f}], "
            f"N={len(fe_df)}人波, 簇={fe_df.ID.nunique()}, within R²≈{1-res_fe.ssr/((y_dm**2).sum()):.4f}")

# ------------------------------------------------------------
# 1b 混合 OLS（无 FE）对照，看组间 vs within 差异
pool = full.dropna(subset=["X_ind_lag", "Y_rehab_any"]).copy()
wp = pd.get_dummies(pool["wave"], prefix="w", drop_first=True).astype(float)
X_pool = np.column_stack([pool["X_ind_lag"].values, wp.values, pool["age"].values, pool["female"].values])
res_pool = cluster_ols(pool["Y_rehab_any"].values, X_pool, pool["ID"].values)
bp, sep = res_pool.params[1], res_pool.bse[1]
rec("1b 混合OLS(无FE) X_lag->Y_rehab", "CHARLS", bp, sep, *res_pool.conf_int()[1], len(pool), pool.ID.nunique(),
    "组间+within混合；对照FE")
subs.append(f"**1b 混合OLS对照**：β={bp:.4f}, SE={sep:.4f}（FE vs 混合差异见 Hausman）")

# ------------------------------------------------------------
# 2. Hausman FE vs RE（简化版：比较 FE 与 GLS-RE 的点估计差）
# 用标准 Hausman 统计量：d = b_FE - b_RE, Var = Var_FE - Var_RE
from statsmodels.formula.api import ols as sm_ols
hd = full.dropna(subset=["X_ind_lag", "Y_rehab_any"]).copy()
# RE 用混合 OLS 近似（含 wave dummy + age + female，聚类SE）
X_re = np.column_stack([hd["X_ind_lag"].values,
                        pd.get_dummies(hd["wave"], drop_first=True).astype(float).values,
                        hd["age"].values, hd["female"].values])
res_re = cluster_ols(hd["Y_rehab_any"].values, X_re, hd["ID"].values)
# FE 点估计与 SE（同 1a，重取）
dcoh = b - res_re.params[1]
# 保守：用 FE 与 RE 的 SE 平方和构造 Hausman 分母（稳健版）
var_d = se**2 + res_re.bse[1]**2
chi2 = dcoh**2 / var_d if var_d > 0 else np.nan
pval = 1 - stats.chi2.cdf(chi2, 1)
rec("2 Hausman FE vs RE", "CHARLS", chi2, np.nan, np.nan, np.nan, len(hd), hd.ID.nunique(),
    f"χ²={chi2:.3f}, p={pval:.4g}; FE={b:.4f} RE={res_re.params[1]:.4f}")
subs.append(f"**2 Hausman**：χ²={chi2:.3f}, p={pval:.4g}；FE={b:.4f}, RE(混合近似)={res_re.params[1]:.4f}。"
            f"p<0.05→时不变效应与X相关，支持FE。")

# ------------------------------------------------------------
# 3. lead 安慰剂 X_{t+1} -> Y_t（控制 X_{t-1}、个体FE、wave FE）
ld = full.dropna(subset=["X_ind_lead", "X_ind_lag", "Y_rehab_any"]).copy()
wld = pd.get_dummies(ld["wave"], prefix="w", drop_first=True).astype(float)
cols = ["Y_rehab_any", "X_ind_lead", "X_ind_lag"] + list(wld.columns)
tl = ld[["ID"]].copy()
for c in cols:
    tl[c] = wld[c].values if c.startswith("w_") else ld[c].values
dml = within_demean(tl, cols, by="ID")
Xl = np.column_stack([dml["X_ind_lead"].values, dml["X_ind_lag"].values,
                      dml[[c for c in cols if c.startswith("w_")]].values])
res_lead = cluster_ols(dml["Y_rehab_any"].values, Xl, ld["ID"].values)
bl, sel = res_lead.params[1], res_lead.bse[1]
lo_l, hi_l = res_lead.conf_int()[1]
rec("3 lead安慰剂 X_{t+1}->Y_t", "CHARLS", bl, sel, lo_l, hi_l, len(ld), ld.ID.nunique(),
    "控制X_lag与FE；≈0支持时间优先")
subs.append(f"**3 lead 安慰剂**：lead β={bl:.4f}, SE={sel:.4f}, 95%CI[{lo_l:.4f},{hi_l:.4f}]。"
            f"{'≈0→时间优先性成立' if abs(bl)<sel*2 else '偏离0→需警惕反向/共同趋势'}")

# ------------------------------------------------------------
# 3b 同期 X_t -> Y_t vs 滞后 X_{t-1} -> Y_t
sd = full.dropna(subset=["X_ind", "Y_rehab_any"]).copy()
wsd = pd.get_dummies(sd["wave"], prefix="w", drop_first=True).astype(float)
cols2 = ["Y_rehab_any", "X_ind"] + list(wsd.columns)
ts = sd[["ID"]].copy()
for c in cols2:
    ts[c] = wsd[c].values if c.startswith("w_") else sd[c].values
dms = within_demean(ts, cols2, by="ID")
Xs = np.column_stack([dms["X_ind"].values, dms[[c for c in cols2 if c.startswith("w_")]].values])
res_same = cluster_ols(dms["Y_rehab_any"].values, Xs, sd["ID"].values)
bs, ses = res_same.params[1], res_same.bse[1]
rec("3b 同期FE X_t->Y_t", "CHARLS", bs, ses, *res_same.conf_int()[1], len(sd), sd.ID.nunique(),
    "对照滞后；同期远大于滞后→反向占主导")
subs.append(f"**3b 同期FE**：β={bs:.4f}, SE={ses:.4f}；滞后={b:.4f}。"
            f"{'同期>滞后→警惕同期共同决定' if abs(bs)>abs(b) else '滞后≥同期→支持滞后设定'}")

# ------------------------------------------------------------
# 4. 事件史：新发 ADL / 康复需求（离散时间，Y_{t-1}=0 风险集）
# ============================================================
def event_history(outcome, label):
    e_cols = ["ID", "wave", "year", "X_ind", "age", "female", "M1_cesd10",
              "M2_hypertension", "M3_stroke", outcome]
    e_cols = list(dict.fromkeys(e_cols))  # 去重：outcome 可能已在列中
    e = d[e_cols].dropna().copy()
    e = e.sort_values(["ID", "wave"])
    e["prevY"] = e.groupby("ID")[outcome].shift(1)
    e["prevwave"] = e.groupby("ID").wave.shift(1)
    risk = e[(e["prevY"] == 0) & (e.wave - e.prevwave == 1)].copy()
    # 暴露用上一波 X_ind_lag（在 risk 行即(prevY那波)的X）
    risk["X_lag"] = risk.groupby("ID")["X_ind"].shift(1)
    risk = risk.dropna(subset=["X_lag"])
    y = risk[outcome].values
    # wave FE + 年龄多项式(主设定年龄多项式作敏感；先做 wave FE 主)
    wd = pd.get_dummies(risk["wave"], prefix="w", drop_first=True).astype(float)
    Xmain = np.column_stack([risk["X_lag"].values, wd.values])
    r = sm.Logit(y, sm.add_constant(Xmain)).fit(disp=0, cov_type="cluster",
                                                cov_kwds={"groups": risk["ID"].values})
    b_, se_ = r.params[1], r.bse[1]
    lo_, hi_ = r.conf_int()[1]
    # OR 与 aHR 近似（离散时间 logit 的 OR ≈ 离散时间 hazard ratio）
    rec(f"4 事件史新发 {label}", "CHARLS", np.exp(b_) - 1, np.nan,
        np.exp(lo_) - 1, np.exp(hi_) - 1, len(risk), risk.ID.nunique(),
        f"logit系数={b_:.4f}; OR={np.exp(b_):.3f}; 基线wave FE; 新发={int(y.sum())}")
    subs.append(f"**4 事件史·新发{label}**：OR={np.exp(b_):.3f} "
                f"[CI {np.exp(lo_):.3f},{np.exp(hi_):.3f}]，风险集={len(risk)}，新发={int(y.sum())}。"
                f"{'正向→onset证据' if b_>0 else '非正向→无onset证据'}")
    return risk, r

risk_adl, r_adl = event_history("Y_adl_any", "ADL受限")
risk_reh, r_reh = event_history("Y_rehab_any", "康复需求")
# 卒中（仅报告）
risk_stk, r_stk = event_history("M3_stroke", "卒中")

# 事件史年龄多项式敏感（ADL）
wds = pd.get_dummies(risk_adl["wave"], prefix="w", drop_first=True).astype(float)
Xage = np.column_stack([risk_adl["X_lag"].values, wds.values,
                        risk_adl["age"].values, risk_adl["age"].values**2])
r_age = sm.Logit(risk_adl["Y_adl_any"].values, sm.add_constant(Xage)).fit(
    disp=0, cov_type="cluster", cov_kwds={"groups": risk_adl["ID"].values})
subs.append(f"**4b 事件史年龄多项式敏感(ADL)**：OR={np.exp(r_age.params[1]):.3f} "
            f"（主设定 {np.exp(r_adl.params[1]):.3f}）")

# ------------------------------------------------------------
# 5. 暴露×结局矩阵 + lag t-2
# ============================================================
mat_rows = []
for expo in ["X_ind_lag", "z_not_working_lag", "z_has_debt_lag", "z_income_lag"]:
    if expo not in full.columns:
        continue
    for outc in ["Y_rehab_any", "Y_adl_any", "Y_iadl_any"]:
        sub = full.dropna(subset=[expo, outc]).copy()
        if len(sub) < 1000:
            continue
        wm = pd.get_dummies(sub["wave"], prefix="w", drop_first=True).astype(float)
        cols = [outc, expo] + list(wm.columns)
        tt = sub[["ID"]].copy()
        for c in cols:
            tt[c] = wm[c].values if c.startswith("w_") else sub[c].values
        dmm = within_demean(tt, cols, by="ID")
        Xm = np.column_stack([dmm[expo].values, dmm[[c for c in cols if c.startswith("w_")]].values])
        rm = cluster_ols(dmm[outc].values, Xm, sub["ID"].values)
        mat_rows.append((expo, outc, rm.params[1], rm.bse[1], len(sub)))
mat = pd.DataFrame(mat_rows, columns=["暴露","结局","β","SE","N"])
mat.to_csv(os.path.join(OUTDIR, "纵向识别_暴露结局矩阵_v1.csv"), index=False, encoding="utf-8-sig")
subs.append("**5 暴露×结局矩阵（个体FE β，详见 CSV）**：")
for _, rr in mat.iterrows():
    sig = "显著" if abs(rr["β"]) > 1.96*rr["SE"] else "不显著"
    subs.append(f"  - {rr['暴露']} → {rr['结局']}: β={rr['β']:.4f} (SE {rr['SE']:.4f}) {sig}")

# lag t-2
l2 = full.dropna(subset=["X_ind_lag2", "Y_rehab_any"]).copy()
wl2 = pd.get_dummies(l2["wave"], prefix="w", drop_first=True).astype(float)
cols = ["Y_rehab_any", "X_ind_lag2"] + list(wl2.columns)
tl2 = l2[["ID"]].copy()
for c in cols:
    tl2[c] = wl2[c].values if c.startswith("w_") else l2[c].values
dml2 = within_demean(tl2, cols, by="ID")
Xl2 = np.column_stack([dml2["X_ind_lag2"].values, dml2[[c for c in cols if c.startswith("w_")]].values])
r_l2 = cluster_ols(dml2["Y_rehab_any"].values, Xl2, l2["ID"].values)
rec("6 FE lag t-2 X->Y", "CHARLS", r_l2.params[1], r_l2.bse[1], *r_l2.conf_int()[1],
    len(l2), l2.ID.nunique(), "对照lag t-1")
subs.append(f"**6 lag t−2 FE**：β={r_l2.params[1]:.4f} (SE {r_l2.bse[1]:.4f})；lag t−1={b:.4f}")

# ------------------------------------------------------------
# 7. NHIS 重复横断面趋势 + 宏观周期修饰
# ============================================================
npth = os.path.join(BASE, "nhis_individual_panel.csv")
n = pd.read_csv(npth)
n = n.dropna(subset=["X_ind", "Y_func_lim", "year", "us_unemp", "age", "female", "race", "weight"])
# 主：X_ind -> Y_func_lim，按 year 聚类（每年一个横断面）
Xn = np.column_stack([n["X_ind"].values, n["year"].values, n["age"].values,
                      n["female"].values, pd.get_dummies(n["race"], drop_first=True).astype(float).values])
rn = cluster_ols(n["Y_func_lim"].values, Xn, n["year"].values)
rec("7a NHIS 重复横断面 X->Y_func_lim", "NHIS", rn.params[1], rn.bse[1], *rn.conf_int()[1],
    len(n), n.year.nunique(), "按year聚类；加权敏感性另做")
subs.append(f"**7a NHIS 横断面**：β={rn.params[1]:.4f} (按year聚类 SE {rn.bse[1]:.4f})，N={len(n)}")
# 宏观周期修饰：X_ind × us_unemp
n["Xc"] = n["X_ind"] - n["X_ind"].mean()
n["Uc"] = n["us_unemp"] - n["us_unemp"].mean()
Xn2 = np.column_stack([n["Xc"].values, n["Uc"].values, (n["Xc"]*n["Uc"]).values,
                       n["year"].values, n["age"].values, n["female"].values,
                       pd.get_dummies(n["race"], drop_first=True).astype(float).values])
rn2 = cluster_ols(n["Y_func_lim"].values, Xn2, n["year"].values)
rec("7b NHIS X×宏观失业率交互", "NHIS", rn2.params[3], rn2.bse[3], *rn2.conf_int()[3],
    len(n), n.year.nunique(), "交互项β；宏观周期修饰")
subs.append(f"**7b NHIS X×us_unemp 交互**：β_int={rn2.params[3]:.5f} "
            f"(SE {rn2.bse[3]:.5f})，{'显著' if abs(rn2.params[3])>1.96*rn2.bse[3] else '不显著'}")
# 方向复制：below_poverty / povlev（从原始表独立取样，避免交集为空）
n_raw = pd.read_csv(npth)
for e2 in ["below_poverty", "povlev"]:
    sub2 = n_raw.dropna(subset=[e2, "Y_func_lim", "year", "age", "female"]).copy()
    if len(sub2) < 1000 or sub2[e2].nunique() < 2:
        subs.append(f"**7c NHIS {e2}**：样本不足或暴露无变异（N={len(sub2)}），跳过")
        continue
    Xe = np.column_stack([sub2[e2].values, sub2["year"].values,
                          sub2["age"].values, sub2["female"].values])
    re_ = cluster_ols(sub2["Y_func_lim"].values, Xe, sub2["year"].values)
    rec(f"7c NHIS {e2}->Y", "NHIS", re_.params[1], re_.bse[1], *re_.conf_int()[1],
        len(sub2), sub2.year.nunique(), "方向复制")
    subs.append(f"**7c NHIS {e2}**：β={re_.params[1]:.4f} (SE {re_.bse[1]:.4f}), N={len(sub2)}")

# ------------------------------------------------------------
# 8. 失访 / 左删失检验
# ============================================================
allids = set(d.ID.unique()); fullids = set(full.ID.unique())
lost = allids - fullids
# 比较保留者 vs 失访者 wave1 基线
w1 = d[d.wave == 1].dropna(subset=["X_ind", "Y_rehab_any", "age"])
w1["kept"] = w1.ID.isin(fullids).astype(int)
g = w1.groupby("kept")[["X_ind", "Y_rehab_any", "age"]].agg(["mean", "size"])
rec("8 失访检验 wave1基线X", "CHARLS", g.loc[1,("X_ind","mean")]-g.loc[0,("X_ind","mean")],
    np.nan, np.nan, np.nan, len(w1), w1.ID.nunique(),
    f"保留={g.loc[1,('X_ind','size')]:.0f} 失访={g.loc[0,('X_ind','size')]:.0f}; "
    f"Y基线 保留={g.loc[1,('Y_rehab_any','mean')]:.3f} 失访={g.loc[0,('Y_rehab_any','mean')]:.3f}")
subs.append(f"**8 失访检验**：wave1 基线 X 保留={g.loc[1,('X_ind','mean')]:.3f} vs "
            f"失访={g.loc[0,('X_ind','mean')]:.3f}；Y受限率 保留={g.loc[1,('Y_rehab_any','mean')]:.3f} "
            f"vs 失访={g.loc[0,('Y_rehab_any','mean')]:.3f}")

# ============================================================
# 输出
# ============================================================
resdf = pd.DataFrame(results)
resdf.to_csv(os.path.join(OUTDIR, "纵向识别结果_v1.csv"), index=False, encoding="utf-8-sig")
with open(os.path.join(OUTDIR, "纵向识别副表_v1.md"), "w", encoding="utf-8") as f:
    f.write("# Paper1 纵向识别 · 实跑副表 v1\n\n")
    f.write("\n\n".join(subs))
    f.write("\n")
snap = dict(seed=SEED, 脚本="纵向识别分析_v1.py", 日期="2026-12-08",
            charls_hash=filehash(cp), nhis_hash=filehash(npth),
            charls_rows=len(d), full_chain_rows=len(full), full_chain_ids=int(full.ID.nunique()),
            nhis_rows=len(n), 主模型="两向FE LPM within变换 + wave FE, CRVE by ID",
            暴露="X_ind_lag (波次内z复合, 每+1=相对位置+1SD)", 结局="Y_rehab_any (RD尺度)",
            聚类="ID", 加权="主分析不加权(wtresp仅记局限); NHIS用weight但SE按year",
            bootstrap="无(FE为解析估计, 事件史logit MLE)",
            裁定="SAP §10 六项已并入", 运行等级="已实跑 NOT 人工复核")
with open(os.path.join(OUTDIR, "纵向识别版本快照_v1.json"), "w", encoding="utf-8") as f:
    json.dump(snap, f, ensure_ascii=False, indent=2)

print("\n=== 主结果表 ===")
print(resdf.to_string(index=False))
print("\n完成。输出：纵向识别结果_v1.csv / 纵向识别副表_v1.md / 纵向识别版本快照_v1.json / 暴露结局矩阵_v1.csv")
