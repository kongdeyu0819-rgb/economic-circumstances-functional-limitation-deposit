# Between-person or within-person? — data and code deposit

Companion repository for a two-cohort study of whether the between-person
association between economic circumstances and functional limitation holds
within persons. The manuscript is under review; author and affiliation details
are withheld here to avoid interfering with peer review.

## What this deposit contains

| Directory | Contents |
|---|---|
| `scripts/` | Python analysis code, in the order listed in `REPRODUCE.md`. Covers panel assembly for both cohorts (`31_`, `33_`, `35_`), g-computation component decomposition, within-person fixed effects and event-history models, sensitivity bounds (E-value, single-segment Imai rho), within/between variance decomposition, and design-based variance for the NHIS complex sample. |
| `results/` | Derived result tables and reading notes referenced in the manuscript: component decomposition, within-person specification ladder, event-history robustness, single-segment rho recheck and its cross-check, variance decomposition, NHIS design effects, version snapshots. |
| `figures/` | Python recipes for Figure 1 and Figure 2. |

## Data sources

Individual-level data are **not** redistributed in this deposit.

- **CHARLS** (China Health and Retirement Longitudinal Study), Peking University.
  Public release available to registered users at http://charls.pku.edu.cn. The deposit
  reads the Harmonized CHARLS file `H_CHARLS_D_Data.dta` (waves 1 to 4) and the raw
  2020 release.
- **NHIS** (National Health Interview Survey), US National Center for Health Statistics.
  Public-use files at https://www.cdc.gov/nchs/nhis/; harmonised extracts via IPUMS NHIS
  at https://nhis.ipums.org. The analysis uses the IPUMS extract `nhis_00065`, whose
  columns include `STRATA`, `PSU`, `PERWEIGHT` and `SAMPWEIGHT`, so the complex sample
  design is available at record level.

## A note on one superseded script

`scripts/交互分层补跑_v3.py` (interaction stratification, v3) is retained for the record
only. Its median-split restandardisation truncated exposure variation and produced a
spurious null in the low-exposure NHIS group. The correct implementation is
`scripts/交互分量_正确实现_v4.py`, which is what the manuscript reports. The rho values
in `results/交互分层与单段rho_v3.csv` remain usable; the stratified components do not.

## Licence

MIT (see `LICENSE`). Derived tables may be reused with citation of the article.
