# -*- coding: utf-8 -*-
"""
35_build_charls2020_sensitivity.py
构建 2020 原始 CHARLS 个体层敏感性分析面板（路线②延伸）。
变量映射（已用 pyreadstat 校验标签）：
  M1 抑郁(CESD-10) : dc016..dc025 (10项, 反项 dc020 hopeful / dc023 happy), 每项1-4 -> (5-x)反项 -> -1 -> 求和0-30
  M2 高血压        : zdisease_1_ ==1  (DA007[1], 与 Harmonized da007_1_=hibpe 同序)
  M3 卒中          : zdisease_8_ ==1  (DA007[8], 同 da007_8_=stroke)
  Y  康复需求      : 任一 ADL/IADL 困难 db* in {2,3,4} (db018==5 视为不适用, 排除)
  X_ind_2020(2分量): z(not_working) - z(income_log)
       not_working = 1 - xworking            (xworking: 1=在业)
       income_log  = log1p(ga002)            (ga002: 工资奖金金额, -1=缺失; 仅为工资奖金, 非完整 itearn)
  [债务分量 h{w}adebt 在2020原始波无对应总负债变量 -> 按三审 caveat 显式省略]
  协变量: female=(xrgender==2), age=xrage, rural=(ba009==1 农业户口)
输出: 建模步骤/20_个体队列机制组装/output/charls2020_individual_long.csv
"""
import os, numpy as np, pandas as pd, pyreadstat

BASE = r"D:\D\我的论文\脑卒中全球卫生\数据\CHARLS\2020"
OUT  = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output\charls2020_individual_long.csv"
os.makedirs(os.path.dirname(OUT), exist_ok=True)

def load(name):
    df, meta = pyreadstat.read_dta(os.path.join(BASE, name))
    return df

# --- 1. Health: M1 / M2 / M3 / Y ---
health = load("Health_Status_and_Functioning.dta")
ID = "ID"

# CESD-10 构建
cesd_items = [f"dc0{i}" for i in range(16, 26)]          # dc016..dc025
reversed   = {"dc020", "dc023"}                            # hopeful / happy
def cesd10_row(row):
    vals = []
    for it in cesd_items:
        v = row[it]
        if pd.isna(v) or v not in (1,2,3,4):
            return np.nan
        v = 5 - v if it in reversed else v
        vals.append(v - 1)                                 # 0-3
    return float(sum(vals))
health["M1_cesd10"] = health.apply(cesd10_row, axis=1)

# M2 / M3 (确诊慢病列表 DA007)
health["M2_hypertension"] = (health["zdisease_1_"] == 1).astype(float)
health["M3_stroke"]       = (health["zdisease_8_"] == 1).astype(float)

# Y: 任一 ADL/IADL 困难
adl_cols = ["db001","db003","db005","db007","db009","db011","db012",
            "db014","db016","db018","db020","db022"]
def rehab_any(row):
    for c in adl_cols:
        v = row[c]
        if pd.isna(v):
            continue
        if c == "db018":
            if v in (2,3,4):
                return 1.0
        else:
            if v in (2,3,4):
                return 1.0
    return 0.0
health["Y_rehab_any"] = health.apply(rehab_any, axis=1)

H = health[[ID, "M1_cesd10", "M2_hypertension", "M3_stroke", "Y_rehab_any"]].copy()

# --- 2. Work: not_working ---
work = load("Work_Retirement.dta")[[ID, "xworking"]].copy()
work["not_working"] = (work["xworking"] == 0).astype(float)

# --- 3. Individual income: ga002 ---
inc = load("Individual_Income.dta")[[ID, "ga002"]].copy()
inc = inc.rename(columns={"ga002": "income_raw"})
inc["income_raw"] = inc["income_raw"].astype(float)
print("  DEBUG ga002: ==-1:", (inc["income_raw"]==-1).sum(),
      " isna:", inc["income_raw"].isna().sum(),
      " >0:", (inc["income_raw"]>0).sum(),
      " describe:", inc["income_raw"].describe().to_dict())
inc["income_log"] = np.where(inc["income_raw"] == -1, np.nan,
                             np.log1p(inc["income_raw"].clip(lower=0)))

# --- 4. Demographics ---
demo = load("Demographic_Background.dta")[[ID, "xrgender", "xrage", "ba009"]].copy()
demo["female"] = (demo["xrgender"] == 2).astype(float)
demo["age"]    = demo["xrage"].astype(float)
demo["rural"]  = (demo["ba009"] == 1).astype(float)

# --- 5. 合并 (inner on ID) ---
df = (H.merge(work, on=ID, how="inner")
        .merge(inc, on=ID, how="inner")
        .merge(demo, on=ID, how="inner"))
df["wave"] = 2020

# --- 6. within-wave z 标准化, 构造 X_ind_2020 ---
# 就业分量(与主线 X_ind 的 not_working 同构, 100% 可得) -> 主敏感性
# 收入分量(ga002)2020原始波缺失率~75% -> 仅作低功效补充; 债务分量无对应变量 -> 省略
df["z_not_working"] = (df["not_working"] - df["not_working"].mean()) / df["not_working"].std()
df["z_income"]      = (df["income_log"]  - df["income_log"].mean())  / df["income_log"].std()
df["X_ind_2020"]      = df["z_not_working"]                       # 主: 就业通道
df["X_ind_2020_full"] = df["z_not_working"] - df["z_income"]      # 补充: 含收入(低功效)

keep = [ID, "wave", "M1_cesd10", "M2_hypertension", "M3_stroke", "Y_rehab_any",
        "X_ind_2020", "X_ind_2020_full", "not_working", "income_log",
        "z_not_working", "z_income", "female", "age", "rural"]
out = df[keep].dropna(subset=["M1_cesd10","M2_hypertension","M3_stroke","Y_rehab_any",
                               "X_ind_2020","female","age","rural"]).reset_index(drop=True)
print("  (补充 full 版因收入缺失, 有效 N 较小, 单独 dropna 后另存)")
out_full = df[keep].dropna(subset=["M1_cesd10","M2_hypertension","M3_stroke","Y_rehab_any",
                                   "X_ind_2020_full","female","age","rural"]).reset_index(drop=True)
out_full.to_csv(OUT.replace("charls2020_individual_long.csv","charls2020_individual_long_full.csv"), index=False)
out.to_csv(OUT, index=False)

print(f"2020 敏感性面板行数: {len(out)}")
print(f"  M1(cesd10) 均值={out.M1_cesd10.mean():.2f}  抑郁(>=10)占比={ (out.M1_cesd10>=10).mean()*100:.1f}%")
print(f"  M2(高血压) 占比={out.M2_hypertension.mean()*100:.1f}%")
print(f"  M3(卒中)   占比={out.M3_stroke.mean()*100:.2f}%")
print(f"  Y(康复需求)占比={out.Y_rehab_any.mean()*100:.1f}%")
print(f"  not_working 占比={out.not_working.mean()*100:.1f}%")
print(f"  X_ind_2020 均值={out.X_ind_2020.mean():.3f} sd={out.X_ind_2020.std():.3f}")
print(f">>> 已保存: {OUT}")
