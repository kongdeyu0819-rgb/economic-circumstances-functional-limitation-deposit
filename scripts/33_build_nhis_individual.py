# -*- coding: utf-8 -*-
"""
33_build_nhis_individual.py
路线②个体层 —— NHIS 美国队列 个体经济暴露面板 (对照 CHARLS 31)
将 extract66 的新变量(EMPSTAT/FAMTOTINC/POVERTY/POORYN/POVLEV) 合并回 extract65
(65 是 66 的子集, left join 保持 65 基数与 29/30 一致), 构建个体层经济困顿指数,
输出 个体-年 长面板。
链: X_ind(个体经济困顿) -> M1(心理困扰) -> M2(高血压) -> M3(卒中) -> Y(功能受限)
红线: 仅个体层补充验证, 不触主面板 X复合/Y=康复需求/Gap=D-S/双路径/D2H。
变量编码(IPUMS NHIS 实测):
  EMPSTAT: 1xx=就业(100/110/111/112/120), 2xx=未就业(200/210-217/220), 0/9xx=缺失
           -> not_working = (200<=EMPSTAT<=299)=1 ; (100<=EMPSTAT<=199)=0 ; 其余NaN
  POORYN: 1=脱贫线之上, 2=贫困线之下, 9/NaN=缺失 -> below_poverty=(==2)=1 ; (==1)=0
  POVLEV: 连续 家庭收入/贫困线 比(如3.33=3.33倍); <=0 视为NaN(供敏感性)
  FAMTOTINC: 仅~4%非空 -> 主索引弃用(写局限)
  ASAD/ANERVOUS/ARESTLESS: 0-5频率(同29) 合成M1
  HYPERTENEV/STROKEV: 1=No 2=Yes ; FLANY:10=有 91=无 ; CLIMSTROKE:1=是 2=否
设计: 因 NHIS 纯横断面(无人跨年追踪), 无 t-1 滞后; X_ind 与 M1 同年(同期)。
      X_ind = z(not_working) + z(below_poverty)   (各按 YEAR 内 z 标准化, 平行 CHARLS 31 按波次内z)
      X_ind_sens = X_ind - z(log POVLEV)          (收入-需求比连续敏感性)
"""
import os
import numpy as np
import pandas as pd

SRC65 = r"D:\D\我的论文\脑卒中全球卫生\数据\IPUMS NHIS\nhis_00065.csv.gz"
SRC66 = r"D:\D\我的论文\脑卒中全球卫生\数据\IPUMS NHIS\nhis_00066.csv\nhis_00066.csv"
UNEMP  = r"D:\D\我的论文\脑卒中全球卫生\数据\宏观情境\us_unemp_national.csv"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUT = os.path.join(OUTDIR, "nhis_individual_panel.csv")
os.makedirs(OUTDIR, exist_ok=True)

# ---------- 1. 读 65(机制+主键), 读 66(暴露+主键) ----------
print(">>> 读 extract65 (机制+主键) ...")
d65 = pd.read_csv(SRC65, compression="gzip", low_memory=False,
                  usecols=["YEAR","SERIAL","PERNUM","STRATA","PSU","SAMPWEIGHT","PERWEIGHT",
                           "AGE","SEX","RACEA",
                           "ASAD","ANERVOUS","ARESTLESS","HYPERTENEV","STROKEV",
                           "FLANY","CLIMSTROKE"])
print("    65 行数:", len(d65))

print(">>> 读 extract66 (暴露+主键) ...")
d66 = pd.read_csv(SRC66, low_memory=False,
                  usecols=["YEAR","SERIAL","PERNUM","EMPSTAT","FAMTOTINC",
                           "POVERTY","POORYN","POVLEV"])
print("    66 行数:", len(d66))

# ---------- 2. left join 66暴露 并回 65 (保持65基数) ----------
print(">>> 合并 (65 <- 66 暴露) ...")
df = d65.merge(d66, on=["YEAR","SERIAL","PERNUM"], how="left")
print("    合并后行数:", len(df), "(应=65行数)", "(暴露缺失行数:",
      int(df["EMPSTAT"].isna().sum()), ")")

# ---------- 3. M1 合成 (同29) ----------
def freq(v):
    v = pd.to_numeric(v, errors="coerce")
    return v.where(v.between(0, 5))
z = pd.DataFrame(index=df.index)
for c in ["ASAD","ANERVOUS","ARESTLESS"]:
    s = freq(df[c]); mu, sd = s.mean(), s.std()
    z[c + "_z"] = (s - mu) / sd
valid_cnt = z.notna().sum(axis=1)
df["M1_distress"] = np.where(valid_cnt >= 2, z.mean(axis=1, skipna=True), np.nan)

# ---------- 4. M2/M3/Y ----------
def dx(v):
    v = pd.to_numeric(v, errors="coerce")
    return np.where(v == 2, 1.0, np.where(v == 1, 0.0, np.nan))
df["M2_hypertension"] = dx(df["HYPERTENEV"])
df["M3_stroke"] = dx(df["STROKEV"])
def fl(v):
    v = pd.to_numeric(v, errors="coerce")
    return np.where(v == 10, 1.0, np.where(v == 91, 0.0, np.nan))
df["Y_func_lim"] = fl(df["FLANY"])
df["Y_stroke_lim"] = dx(df["CLIMSTROKE"])

# ---------- 5. 个体经济暴露分量 ----------
emp = pd.to_numeric(df["EMPSTAT"], errors="coerce")
df["not_working"] = np.where(emp.between(200, 299), 1.0,
                      np.where(emp.between(100, 199), 0.0, np.nan))
pov = pd.to_numeric(df["POORYN"], errors="coerce")
df["below_poverty"] = np.where(pov == 2, 1.0,
                        np.where(pov == 1, 0.0, np.nan))
df["povlev"] = pd.to_numeric(df["POVLEV"], errors="coerce")
df.loc[df["povlev"] <= 0, "povlev"] = np.nan   # 0=无收入, log不可用

# ---------- 6. 个体困顿指数 (按 YEAR 内 z 标准化, 平行 CHARLS 31) ----------
for col in ["not_working", "below_poverty"]:
    g = df.groupby("YEAR")[col]
    df[col + "_z"] = (df[col] - g.transform("mean")) / g.transform("std")
df["X_ind"] = df["not_working_z"] + df["below_poverty_z"]
# 替代操作化(独立子样本): POVLEV(连续收入/贫困比) 与 POORYN 互斥填充,
# 不能叠加, 故另建 X_ind_povlev = z(not_working) - z(log POVLEV) (高=富->减项)
g2 = df.groupby("YEAR")["povlev"]
df["log_povlev_z"] = ((np.log(df["povlev"]) - g2.transform("mean")) / g2.transform("std"))
df["X_ind_povlev"] = df["not_working_z"] - df["log_povlev_z"]

# ---------- 7. 协变量 + 宏观锚点(同年链接, 作对比) ----------
df["age"] = pd.to_numeric(df["AGE"], errors="coerce")
df["female"] = np.where(pd.to_numeric(df["SEX"], errors="coerce") == 2, 1.0, 0.0)
df["race"] = pd.to_numeric(df["RACEA"], errors="coerce")
df["weight"] = pd.to_numeric(df["PERWEIGHT"], errors="coerce")
unemp = pd.read_csv(UNEMP)
for cand in ["us_unemp_national_rate", "us_unemp_rate", "unemployment_rate", "value"]:
    if cand in unemp.columns:
        unemp = unemp.rename(columns={cand: "us_unemp"}); break
unemp["year"] = pd.to_numeric(unemp["year"], errors="coerce")
df["year"] = pd.to_numeric(df["YEAR"], errors="coerce")
df = df.merge(unemp[["year", "us_unemp"]], on="year", how="left")

# ---------- 8. 限制到 M1 可用窗口(2000-2018) ----------
df = df.dropna(subset=["M1_distress"]).copy()
print(">>> M1 可用后行数:", len(df))
print(">>> X_ind 非空:", int(df["X_ind"].notna().sum()),
      " | X_ind_povlev 非空:", int(df["X_ind_povlev"].notna().sum()))

# ---------- 9. 输出 ----------
# IPUMS 抽样设计变量随行保留, 供 design-based 方差 (Taylor 线性化 / PSU 簇 bootstrap) 使用:
#   strata = 抽样层 (2000-2015 每层 2 PSU; 2016 起 52 层, 每层多 PSU)
#   psu    = 层内初级抽样单元 (跨年合并须以 year×strata×psu 为簇)
#   sampweight = 当年个体抽样权重 (敏感性), perweight 为主分析权重
df = df.rename(columns={"SERIAL": "serial", "PERNUM": "pernum", "STRATA": "strata",
                        "PSU": "psu", "SAMPWEIGHT": "sampweight"})
keep = ["year","age","female","race","weight",
        "M1_distress","M2_hypertension","M3_stroke","Y_func_lim","Y_stroke_lim",
        "not_working","below_poverty","povlev","X_ind","X_ind_povlev","us_unemp",
        "serial","pernum","strata","psu","sampweight"]
out = df[keep].copy()
out.to_csv(OUT, index=False)
print(">>> 已保存:", OUT, " 行数:", len(out))

# ---------- 10. 体检 ----------
print("\n=== 派生变量非空率 / 患病率 ===")
for c in ["M1_distress","M2_hypertension","M3_stroke","Y_func_lim","Y_stroke_lim",
          "not_working","below_poverty","X_ind","X_ind_povlev"]:
    s = out[c].dropna()
    if c in ["M2_hypertension","M3_stroke","Y_func_lim","Y_stroke_lim","not_working","below_poverty"]:
        print(f"  {c:16s} 非空={len(s):>9} ({100*len(s)/len(out):5.1f}%)  率={s.mean():.3f}")
    else:
        print(f"  {c:16s} 非空={len(s):>9} ({100*len(s)/len(out):5.1f}%)  均值={s.mean():.3f}")
print("\n=== X_ind 描述 ===")
print(out["X_ind"].describe())
print("=== X_ind_povlev 描述 ===")
print(out["X_ind_povlev"].describe())
print("=== not_working / below_poverty 交叉 ===")
print(pd.crosstab(out["not_working"].dropna(), out["below_poverty"].dropna()))
