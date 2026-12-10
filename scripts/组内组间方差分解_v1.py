# -*- coding: utf-8 -*-
"""
X 的个体内 / 个体间方差分解（正面回应 Elstad et al. 2025 对本刊 FE 分析的质疑）

样本口径与 纵向识别分析_v1.py 主 FE 模型一致：
  charls_individual_long.csv，need 列全不缺失，且 X_ind_lag 与 Y_rehab_any 非缺失
输出：分析结果/组内组间方差分解_v1.csv
"""
import numpy as np, pandas as pd, os

P = r"D:/D/我的论文/脑卒中全球卫生/建模步骤/20_个体队列机制组装/output/charls_individual_long.csv"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "分析结果")
os.makedirs(OUT, exist_ok=True)

need = ["ID","wave","year","X_ind","X_ind_lag","M1_cesd10","M2_hypertension","M3_stroke",
        "Y_rehab_any","Y_adl_any","Y_iadl_any","age","female"]
d = pd.read_csv(P, low_memory=False)
full = d[need].dropna().copy().sort_values(["ID","wave"]).reset_index(drop=True)
fe = full.dropna(subset=["X_ind_lag","Y_rehab_any"]).copy()

def decomp(frame, col="X_ind_lag"):
    x = frame[col].astype(float)
    g = x.groupby(frame["ID"])
    mi = g.transform("mean")
    dev = x - mi
    tot_var = float(x.var(ddof=0)); wit_var = float(dev.var(ddof=0)); bet_var = float(mi.var(ddof=0))
    return dict(n_rows=len(x), n_persons=int(frame["ID"].nunique()),
                sd_total=np.sqrt(tot_var), var_total=tot_var,
                sd_within=np.sqrt(wit_var), var_within=wit_var,
                sd_between=np.sqrt(bet_var), var_between=bet_var,
                within_share=wit_var/tot_var, within_between_sd_ratio=np.sqrt(wit_var/bet_var),
                median_abs_dev=float(np.median(np.abs(dev))),
                p95_abs_dev=float(np.percentile(np.abs(dev),95)))

rows = []
for tag, frame in [("完整链样本(all waves)", full), ("FE估计样本", fe)]:
    r = decomp(frame); r["样本"] = tag; rows.append(r)

out = pd.DataFrame(rows)[["样本","n_rows","n_persons","sd_total","sd_within","sd_between",
                          "within_share","within_between_sd_ratio","median_abs_dev","p95_abs_dev"]]
out = out.round(4)
out.to_csv(os.path.join(OUT,"组内组间方差分解_v1.csv"), index=False, encoding="utf-8-sig")
print(out.to_string(index=False))
print("\n>>> 已保存:", os.path.join(OUT,"组内组间方差分解_v1.csv"))
