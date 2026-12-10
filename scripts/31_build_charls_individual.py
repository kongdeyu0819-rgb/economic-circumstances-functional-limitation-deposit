# -*- coding: utf-8 -*-
"""
31_build_charls_individual.py
路线②延伸 —— CHARLS 个体层经济暴露组装
用 个体失业/收入/负债 替代国家失业率，构造个体层经济困顿指数 X_ind，
与主线 X 复合(失业+政府债务−卫生支出)逐维平行，仅下沉到个体层。
滞后暴露(X_ind_lag = t-1 波)用于规避反向因果。
输出：output/charls_individual_long.csv
红线：仅个体层补充验证，不触碰主面板 X复合/Y=康复需求/Gap/D-S/双路径/D2H。
      X_ind 是个体层经济困顿指数，与主线政府债务维度是不同层级的平行类比，绝不互相替换。
"""
import os, re
import numpy as np
import pandas as pd

DTA = r"D:\D\我的论文\脑卒中全球卫生\数据\CHARLS\Harmonized CHARLS\H_CHARLS_D_Data\H_CHARLS_D_Data.dta"
UNEMP = r"D:\D\我的论文\脑卒中全球卫生\数据\宏观情境\chn_unemp_national.csv"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
os.makedirs(OUTDIR, exist_ok=True)
OUT = os.path.join(OUTDIR, "charls_individual_long.csv")
WAVE_YEAR = {1: 2011, 2: 2013, 3: 2015, 4: 2018}

BASE = ["ID", "ragender", "raeduc_c", "rabyear", "communityID", "r1rural2"]
MEAS = ["cesd10", "hibpe", "rxhibp_c", "stroke", "adla_c", "adlab_c", "adlwa", "adlfive", "iadla"]
EXPO = ["work", "itearn", "jhours_c", "peninc"]   # 波次前缀 r{w}
HDEBT = ["h1adebt", "h2adebt", "h3adebt", "h4adebt"]  # 家庭负债(前缀 h)

print(">>> 读取 dta 列名 ...")
reader = pd.read_stata(DTA, iterator=True)
head = reader.read(1)
all_cols = list(head.columns)

use_base = [c for c in BASE if c in all_cols]
sel_r = []
for c in all_cols:
    m = re.match(r"^r(\d)(.+)$", c)
    if m and (m.group(2) in MEAS or m.group(2) in EXPO):
        sel_r.append(c)
h_cols = [c for c in HDEBT if c in all_cols]
usecols = use_base + sel_r + h_cols
print(f"    基准列: {use_base}; r波次列数: {len(sel_r)}; h负债列: {h_cols}")

df = pd.read_stata(DTA, columns=usecols)
print(f"    宽格式: {df.shape[0]} 人 × {df.shape[1]} 列")

# ---------- reshape 长格式 (r 前缀测量) ----------
long = df.melt(id_vars=use_base, value_vars=sel_r, var_name="var", value_name="val")
long["wave"] = long["var"].str.extract(r"^r(\d)").astype(int)
long["meas"] = long["var"].str.extract(r"^r\d(.+)$")
wide = long.pivot_table(index=use_base + ["wave"], columns="meas",
                        values="val", aggfunc="first").reset_index()
wide["year"] = wide["wave"].map(WAVE_YEAR)
# ---------- 家庭负债(h 前缀)单独 reshape 后并入 ----------
if h_cols:
    lh = df.melt(id_vars=use_base, value_vars=h_cols, var_name="var", value_name="adebt")
    lh["wave"] = lh["var"].str.extract(r"^h(\d)").astype(int)
    had = lh.pivot_table(index=use_base + ["wave"], values="adebt", aggfunc="first").reset_index()
    wide = wide.merge(had, on=use_base + ["wave"], how="left")
print(f"    长面板: {wide.shape[0]} 行 (人-波次) × {wide.shape[1]} 列")

# ---------- 链接国家失业率(仅作对比锚点，非主暴露) ----------
unemp = pd.read_csv(UNEMP)
if "chn_unemp_rate" in unemp.columns:
    unemp = unemp.rename(columns={"chn_unemp_rate": "china_unemp"})
elif "unemployment_rate" in unemp.columns:
    unemp = unemp.rename(columns={"unemployment_rate": "china_unemp"})
elif "value" in unemp.columns:
    unemp = unemp.rename(columns={"value": "china_unemp"})
wide = wide.merge(unemp[["year", "china_unemp"]], on="year", how="left")

# ---------- 派生 M1/M2/M3/Y (同 27) ----------
def clean_cesd(v):
    v = pd.to_numeric(v, errors="coerce")
    return v.where((v >= 0) & (v <= 30))
def label_bin(v, yes=("yes", "是"), no=("no", "否")):
    s = pd.Series(v)
    num = pd.to_numeric(s, errors="coerce")
    out = np.full(len(s), np.nan)
    out = np.where(num == 1, 1.0, out)
    out = np.where(num == 2, 0.0, out)
    low = s.astype(str).str.strip().str.lower()
    out = np.where(low.str.contains("|".join(yes)), 1.0, out)
    out = np.where(low.str.contains("|".join(no)), 0.0, out)
    return out
def adl_flag(v):
    v = pd.to_numeric(v, errors="coerce")
    return np.where(v > 0, 1, 0)

wide["M1_cesd10"] = clean_cesd(wide["cesd10"])
wide["M2_hypertension"] = label_bin(wide["hibpe"])
wide["M2_on_med"] = label_bin(wide["rxhibp_c"])
wide["M3_stroke"] = label_bin(wide["stroke"])
adl_vars = ["adla_c", "adlab_c", "adlwa", "adlfive"]
adl_mat = np.column_stack([adl_flag(wide[v]) for v in adl_vars])
wide["Y_adl_any"] = np.where(adl_mat.sum(axis=1) > 0, 1, 0)
wide["Y_iadl_any"] = np.where(pd.to_numeric(wide["iadla"], errors="coerce") > 0, 1, 0)
wide["Y_rehab_any"] = np.where((wide["Y_adl_any"] == 1) | (wide["Y_iadl_any"] == 1), 1, 0)

# ---------- 个体层经济暴露 ----------
# 就业: r{l}work '1.yes'= working
gwork = wide["work"].astype(str).str.strip().str.lower()
wide["employed"] = np.where(gwork.str.contains("yes"), 1.0,
                  np.where(gwork.str.contains("no"), 0.0, np.nan))
wide["not_working"] = np.where(wide["employed"].isna(), np.nan, 1.0 - wide["employed"])
# 收入: r{l}itearn 个体收入 -> log 连续
inc = pd.to_numeric(wide["itearn"], errors="coerce")
wide["income_raw"] = inc
wide["income_log"] = np.log1p(inc.clip(lower=0))
# 负债: h{l}adebt 家庭负债额 -> 有负债二值
debt = pd.to_numeric(wide["adebt"], errors="coerce")
wide["has_debt"] = np.where(debt > 0, 1.0, np.where(debt == 0, 0.0, np.nan))

# 各分量按波次内 z 标准化(队列内同年可比)
def zw(s, by):
    return s.groupby(by, group_keys=False).transform(lambda x: (x - x.mean()) / x.std(ddof=0))
wide["z_not_working"] = zw(wide["not_working"], wide["wave"])
wide["z_income"] = zw(wide["income_log"], wide["wave"])
wide["z_has_debt"] = zw(wide["has_debt"], wide["wave"])
# 个体层经济困顿指数: 失业 + 负债 − 收入能力，与主线 X 复合逐维平行
wide["X_ind"] = wide["z_not_working"] + wide["z_has_debt"] - wide["z_income"]

# 滞后暴露 (t-1 波 X_ind / 分量)，wave1 无滞后
wide = wide.sort_values(["ID", "wave"])
for c in ["X_ind", "z_not_working", "z_has_debt", "z_income", "not_working", "has_debt", "income_log"]:
    wide[c + "_lag"] = wide.groupby("ID")[c].shift(1)

# 协变量
glow = wide["ragender"].astype(str).str.strip().str.lower()
wide["female"] = np.where(glow.str.contains("woman"), 1.0,
                np.where(glow.str.contains("man"), 0.0, np.nan))
wide["age"] = wide["year"] - pd.to_numeric(wide["rabyear"], errors="coerce")
rnum = pd.to_numeric(wide["r1rural2"], errors="coerce")
low_rur = wide["r1rural2"].astype(str).str.strip().str.lower()
wide["rural"] = np.where(low_rur.str.contains("rural"), 1.0,
                np.where(low_rur.str.contains("urban"), 0.0,
                np.where(rnum == 2, 1.0, np.where(rnum == 1, 0.0, np.nan))))
wide["province"] = wide["communityID"].astype(str).str[:2]

# ---------- 体检 ----------
print("\n=== 个体暴露分布 ===")
for c in ["employed", "not_working", "has_debt", "income_log", "X_ind"]:
    s = wide[c].dropna()
    print(f"  {c:14s} 非空={len(s):6d} ({100*len(s)/len(wide):.1f}%)  "
          f"均值={s.mean():.3f}  SD={s.std():.3f}")
print("\n=== 滞后暴露可用行(用于 L1' 主估计) ===")
print("  X_ind_lag 非空:", int(wide["X_ind_lag"].notna().sum()),
      " (wave>=2 的人-波次)")

print("\n=== 每波 X_ind 均值 / 失业率 / 康复需求率 ===")
print(wide.groupby("year").agg(
    n=("ID", "size"), X_ind=("X_ind", "mean"),
    not_working=("not_working", "mean"), has_debt=("has_debt", "mean"),
    rehab=("Y_rehab_any", "mean"), unemp=("china_unemp", "first")
).round(3).to_string())

keep = ["ID", "wave", "year", "province", "female", "age", "rural", "raeduc_c",
        "china_unemp",
        "M1_cesd10", "M2_hypertension", "M2_on_med", "M3_stroke",
        "Y_adl_any", "Y_iadl_any", "Y_rehab_any",
        "employed", "not_working", "income_log", "has_debt",
        "z_not_working", "z_income", "z_has_debt", "X_ind",
        "X_ind_lag", "z_not_working_lag", "z_has_debt_lag", "z_income_lag"]
wide[keep].to_csv(OUT, index=False)
print(f"\n>>> 已保存: {OUT}  行数={len(wide)}")
