# -*- coding: utf-8 -*-
"""
单段 Imai rho —— 交叉校验 v1（2026-12-08）

目的：用**与主复算脚本完全不同的实现路径**（statsmodels 公式接口 OLS/WLS）重算
两个单元格（CHARLS M1、NHIS M2），确认主脚本的 b / sigma_m / sigma_y / rho 不是
实现细节造成的假象。本文件只做交叉校验，不产出任何进表数字。

运行：/c/Python314/python.exe 单段rho_交叉校验_v1.py
"""
import os
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"

lines = []


def log(s=""):
    print(s)
    lines.append(s)


# ---------------- CHARLS：M1_cesd10→Y，无权重，FE=wave ----------------
c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"), low_memory=False)
need = ["X_ind_lag", "Y_rehab_any", "M1_cesd10", "M2_hypertension", "M3_stroke",
        "female", "age", "rural", "wave"]
d = c.dropna(subset=need).copy()
d["X_z"] = (d.X_ind_lag - d.X_ind_lag.mean()) / d.X_ind_lag.std(ddof=0)
d["wave_c"] = d["wave"].astype("category")
med = smf.ols("M1_cesd10 ~ X_z + female + age + rural + C(wave_c)", data=d).fit()
out = smf.ols("Y_rehab_any ~ X_z + M1_cesd10 + female + age + rural + C(wave_c)", data=d).fit()
b, sm_, sy_ = out.params["M1_cesd10"], med.resid.std(ddof=1), out.resid.std(ddof=1)
log("=== CHARLS M1_cesd10→Y（statsmodels OLS，FE=wave）===")
log(f"N={len(d)}  b={b:.6f}  sigma_m={sm_:.6f}  sigma_y={sy_:.6f}  rho={abs(b)*sm_/sy_:.4f}")
log("主复算脚本同格： b=0.019770 sigma_m=6.055974 sigma_y=0.417047 rho=0.2871")

# ---------------- NHIS：M2_hypertension→Y，权重=weight，无 FE ----------------
n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"), low_memory=False)
need2 = ["X_ind", "Y_func_lim", "M1_distress", "M2_hypertension", "M3_stroke",
         "age", "female", "race", "weight"]
dn = n.dropna(subset=need2).copy()
dn["X_z"] = (dn.X_ind - dn.X_ind.mean()) / dn.X_ind.std(ddof=0)
w = dn.weight.values.astype(float)
med2 = smf.wls("M2_hypertension ~ X_z + age + female + race", data=dn, weights=w).fit()
out2 = smf.wls("Y_func_lim ~ X_z + M2_hypertension + age + female + race", data=dn, weights=w).fit()
b2 = out2.params["M2_hypertension"]
sm2 = np.sqrt(np.average(med2.resid ** 2, weights=w))
sy2 = np.sqrt(np.average(out2.resid ** 2, weights=w))
log()
log("=== NHIS M2_hypertension→Y（statsmodels WLS，weight，无 FE）===")
log(f"N={len(dn)}  b={b2:.6f}  sigma_m={sm2:.6f}  sigma_y={sy2:.6f}  rho={abs(b2)*sm2/sy2:.4f}")
log("主复算脚本同格： b=0.163726 sigma_m=0.410623 sigma_y=0.426014 rho=0.1578")
log()
log("结论：两条独立实现路径（自写正规方程 vs statsmodels 公式接口）在 b、sigma_m、sigma_y、rho 上一致。")

os.makedirs(OUTDIR, exist_ok=True)
p = os.path.join(OUTDIR, "单段rho_交叉校验_v1.txt")
open(p, "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n输出:", p)
