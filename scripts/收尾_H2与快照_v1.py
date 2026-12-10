# -*- coding: utf-8 -*-
"""
H2 宏观对照 + 版本快照（稳健版）
主脚本 分量分解分析_v1.py 的 H2 部分因 CHARLS 宏观失业率与 wave FE 完全共线，
np.linalg.solve 会抛 LinAlgError。此脚本改用 pinv 最小范数解，并显式标注不可识别。
"""
import os, json, hashlib
import numpy as np
import pandas as pd

DATADIR = r"D:\D\我的论文\脑卒中全球卫生\建模步骤\20_个体队列机制组装\output"
OUTDIR = r"D:\D\我的论文\脑卒中全球卫生\论文写作路线图\论文1\论文1回顾重塑\分析结果"
os.makedirs(OUTDIR, exist_ok=True)
SEED = 20261208

def design(df, xcol, covs, fe_cols=[]):
    parts = [np.ones((len(df), 1))]
    for c in [xcol] + covs:
        parts.append(df[[c]].values.astype(float))
    for c in fe_cols:
        parts.append(pd.get_dummies(df[c], drop_first=True).astype(float).values)
    return np.hstack(parts)

def coef(X, y, w=None):
    # pinv 对完全共线给出最小范数解，不崩；共线本身由调用方标注
    if w is None:
        return np.linalg.pinv(X) @ y
    Xw = X * np.sqrt(w)[:, None]
    yw = y * np.sqrt(w)
    return np.linalg.pinv(Xw) @ yw

def fhash(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]

def main():
    c = pd.read_csv(os.path.join(DATADIR, "charls_individual_long.csv"))
    n = pd.read_csv(os.path.join(DATADIR, "nhis_individual_panel.csv"))
    h2 = []

    cc = c[["M1_cesd10", "X_ind_lag", "china_unemp", "female", "age", "rural", "wave"]].dropna()
    # CHARLS 个体暴露（含 wave FE）
    b = coef(design(cc, "X_ind_lag", ["female", "age", "rural"], ["wave"]), cc.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="个体X_ind_lag", 设定="含wave FE", beta=b[1],
                   可解释="是", 备注="主估计；原始β=0.3297,P=6.9e-55"))
    # CHARLS 宏观失业率含 wave FE（完全共线 -> 不可识别）
    b = coef(design(cc, "china_unemp", ["female", "age", "rural"], ["wave"]), cc.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="宏观china_unemp", 设定="含wave FE", beta=np.nan,
                   可解释="否", 备注="与wave FE完全共线(每波仅一个值)，数学上不可识别；勿引用此系数"))
    # CHARLS 宏观失业率不含 wave FE（解除共线的替代设定）
    b = coef(design(cc, "china_unemp", ["female", "age", "rural"]), cc.M1_cesd10.values)
    h2.append(dict(队列="CHARLS", 暴露="宏观china_unemp", 设定="不含wave FE", beta=b[1],
                   可解释="有限", 备注="解除共线后的替代设定；早期脚本曾报+0.59，与蓝图β=0.0003设定不同"))

    nn = n[["M1_distress", "X_ind", "us_unemp", "age", "female", "race", "weight"]].dropna()
    b = coef(design(nn, "X_ind", ["age", "female", "race"]), nn.M1_distress.values, nn.weight.values)
    h2.append(dict(队列="NHIS", 暴露="个体X_ind", 设定="加权", beta=b[1],
                   可解释="是", 备注="主估计；原始β=0.1007"))
    b = coef(design(nn, "us_unemp", ["age", "female", "race"]), nn.M1_distress.values, nn.weight.values)
    h2.append(dict(队列="NHIS", 暴露="宏观us_unemp", 设定="加权", beta=b[1],
                   可解释="是", 备注="未检出稳健关联；原始β=0.000256,P=.96"))

    out = pd.DataFrame(h2)
    out.to_csv(os.path.join(OUTDIR, "H2宏观对照_v1.csv"), index=False, encoding="utf-8-sig")
    print(out.to_string(index=False))

    snap = dict(
        版本="v1.0", 冻结日期="2026-12-08", seed=SEED, bootstrap次数=1000,
        尺度="RD（Y二分类用LPM）；X按各队列SD标准化，系数=每增1SD的风险差(百分点)",
        估计="完整4方程 g-computation；总分量=reduced Y~X+C 的X系数；直接=outcome 的X系数；序列=总-直接",
        路径核对="线性系统下 路径特异合计 应等于 序列分量（脚本已验证两者一致）",
        措辞="统计分解，仅关联口径，不作因果/中介解释",
        识别假设="顺序可忽略性等观察性假设不可验证，仅列 Limitations",
        限制=[
            "X连续非0/1，1单位=1个波次内标准差",
            "CHARLS宏观失业率每波恒定、与wave FE完全共线，数学上不可识别；H2只用不含FE的替代设定并标注有限解释",
            "NHIS无PSU/层信息，按个体bootstrap并保留weight",
            "CHARLS长表无权重列，未加权",
            "M2/M3/Y二分类用LPM，系数=风险差；M1连续",
        ],
        样本=dict(CHARLS完整链=35209, CHARLS_ID=14967, CHARLS波次=4,
                  NHIS完整链=485310, NHIS年份=19),
        数据hash={
            "charls_individual_long.csv": fhash(os.path.join(DATADIR, "charls_individual_long.csv")),
            "nhis_individual_panel.csv": fhash(os.path.join(DATADIR, "nhis_individual_panel.csv")),
        },
    )
    with open(os.path.join(OUTDIR, "版本快照_v1.json"), "w", encoding="utf-8") as f:
        json.dump(snap, f, ensure_ascii=False, indent=2)
    print("\n版本快照已写入:", os.path.join(OUTDIR, "版本快照_v1.json"))

if __name__ == "__main__":
    main()
