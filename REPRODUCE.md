# Execution order

All scripts are Python 3 with `numpy`, `pandas` and `statsmodels`. Paths are set at the
top of each script (`DATADIR`, `OUTDIR`) as absolute Windows paths; edit them to your
local layout before running. Random seed is `20261208` unless stated otherwise.

## 0. Input panel

`scripts/33_build_nhis_individual.py` rebuilds the NHIS individual panel from the IPUMS
extract `nhis_00065.csv.gz`, carrying `serial`, `pernum`, `strata`, `psu` and `sampweight`
through to the output. The CHARLS long panel (`charls_individual_long.csv`) is assembled
from the harmonised CHARLS release; the construction script is not part of this deposit
because it reads restricted wave files, but every variable used is named in the
manuscript's Methods and in Table 1.

## 1. Main decomposition

```
python scripts/分量分解分析_v1.py        # total / direct / sequential components, 1000 cluster bootstrap
python scripts/交互分量_正确实现_v4.py    # correct interaction reporting (replaces v3)
python scripts/收尾_H2与快照_v1.py        # H2 macro contrast (pinv, non-identifiable flagged) + snapshot
```

Outputs: `results/分量分解结果_v1.csv`, `results/交互分量_正确实现_v4.csv`,
`results/H2宏观对照_v1.csv`, `results/版本快照_v1.json`.

## 2. Within-person identification

```
python scripts/纵向识别分析_v1.py         # person FE, lead, concurrent, lag t-2, event history
python scripts/组内组间方差分解_v1.py     # within/between variance of the exposure
```

Outputs: `results/纵向识别结果_v1.csv`, `results/纵向识别副表_v1.md`,
`results/组内组间方差分解_v1.csv`.

## 3. Robustness and sensitivity

```
python scripts/稳健性分析_v2.py           # weighted, 2020 wave, alternative constructs, E-values
python scripts/单段rho_复核_v1.py         # single-segment Imai rho with 300 cluster bootstrap
python scripts/单段rho_交叉校验_v1.py     # independent re-implementation (statsmodels formula API)
```

Outputs: `results/稳健性分析结果_v2.csv`, `results/单段rho_复核_v1.csv`,
`results/单段rho_复核_年份聚类_v1.csv`, `results/单段rho_复核_敏感性_v1.csv`,
`results/单段rho_交叉校验_v1.txt`.

## 4. NHIS design-based variance

```
python scripts/nhis_design_v1.py          # Taylor linearisation + PSU cluster bootstrap
```

Outputs: `results/nhis_design_v1.csv`.

## 5. Figures

```
python figures/recipe_figure1.py
python figures/fig2_upper_panel_recipe.py
python figures/fig2_panel_ab_recipe.py
```

## Reading order for the result notes

`results/结果解读与结论_v1.md` → `results/纵向识别判读与结论_v1.md` →
`results/单段rho_复核说明_v1.md` → `results/nhis_design_说明_v1.md`.
