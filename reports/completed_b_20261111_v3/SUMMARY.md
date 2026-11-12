# SAFE GRID completed approved evaluation

This report records frozen validation choices and the authorized H1/H2 scoring. It does not establish journal acceptance, a public DOI or authorship consent.

Approved plan SHA-256: `87cab68c5f8c804ee10f1538beb16a3909f8b948cb8cdafc2eeb0c1f053c7d23`. The separate author freeze record approves the selected-arm CS.4 amendment; the unchanged plan retains its original pending-approval text.

Validation is descriptive after selection. H1 is the primary evaluation; H2 is the specified later-year robustness assessment. There was no holdout-driven tuning.

The full isolated suite passed 171 tests with zero failures and two existing NumPy horizon warnings after the joined-origin verifier correction. Test log: [pytest_final.txt](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/holdout_preparation/pytest_final.txt>)

An initial verification attempt stopped on duplicate renamed origin columns. The corrected checker additionally asserts that weather/task origins agree; predictions and model settings were unchanged. H2 remained sealed until H1 verification passed.

Standalone validation acceptance evidence: [BENCHMARK_VALIDATION.md](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/holdout_preparation/BENCHMARK_VALIDATION.md>)

## val

### Full history in DF out and forecast weather

| arm | median | ci_lower | ci_upper | harm_share_vs_local_lgbm | harm_share_gt2pct_vs_local_lgbm |
| --- | --- | --- | --- | --- | --- |
| centralized | 0.044628 | 0.039694 | 0.053028 | 0.950000 | 0.950000 |
| ditto | 0.042746 | 0.036625 | 0.050283 | 0.950000 | 0.950000 |
| eia_df | 0.035749 | 0.028473 | 0.053271 | 0.400000 | 0.400000 |
| fedavg | 0.058084 | 0.052015 | 0.064811 | 1.000000 | 1.000000 |
| local | 0.042786 | 0.036184 | 0.047442 | 0.800000 | 0.750000 |
| local_lgbm | 0.039454 | 0.034330 | 0.045252 | 0.000000 | 0.000000 |
| pooled_lgbm | 0.041647 | 0.036919 | 0.045216 | 0.800000 | 0.700000 |
| seasonal_naive | 0.096511 | 0.087815 | 0.104938 | 1.000000 | 1.000000 |

[leakage_ladder.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/leakage/tables/leakage_ladder.csv>)

### All leakage cells and timing effects

| cell | centralized | ditto | eia_df | fedavg | local | local_lgbm | pooled_lgbm | seasonal_naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dfin_wfcst | 0.035121 | 0.030689 | 0.035749 | 0.036859 | 0.029620 | 0.030487 | 0.030347 | 0.096511 |
| dfin_wnone | 0.035118 | 0.031450 | 0.035749 | 0.036149 | 0.030184 | 0.030933 | 0.031087 | 0.096511 |
| dfin_wobs | 0.033796 | 0.029432 | 0.035749 | 0.035641 | 0.028884 | 0.029052 | 0.029357 | 0.096511 |
| dfout_wfcst | 0.044628 | 0.042746 | 0.035749 | 0.058084 | 0.042786 | 0.039454 | 0.041647 | 0.096511 |
| dfout_wnone | 0.057699 | 0.052879 | 0.035749 | 0.060220 | 0.053002 | 0.049214 | 0.049069 | 0.096511 |
| dfout_wobs | 0.043259 | 0.039142 | 0.035749 | 0.055836 | 0.038983 | 0.036149 | 0.037745 | 0.096511 |
| legacy_rowshift | 0.033966 | 0.028878 | 0.035749 | 0.035699 | 0.027022 | 0.028719 | 0.028958 | 0.096511 |

Fixed local LightGBM contrasts; ratios use the stated numerator/denominator:

| effect | numerator | denominator | median | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- |
| DF_wobs | dfin_wobs | dfout_wobs | 0.763409 | 0.694683 | 0.878699 |
| DF_wfcst | dfin_wfcst | dfout_wfcst | 0.747123 | 0.707564 | 0.865511 |
| DF_wnone | dfin_wnone | dfout_wnone | 0.606711 | 0.488660 | 0.719339 |
| weather_oracle_dfin | dfin_wobs | dfin_wfcst | 0.974513 | 0.928865 | 0.985483 |
| weather_oracle_dfout | dfout_wobs | dfout_wfcst | 0.970112 | 0.916204 | 0.987365 |
| weather_value_dfin | dfin_wfcst | dfin_wnone | 0.984237 | 0.949573 | 1.008687 |
| weather_value_dfout | dfout_wfcst | dfout_wnone | 0.784770 | 0.757632 | 0.825740 |
| lag | legacy_rowshift | dfin_wobs | 0.996912 | 0.992860 | 1.000649 |

All arm and quality-screened timing contrasts: [effects.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/leakage/tables/effects.csv>)

### Operator forecast claim inflation

| cell | screen | pooled_improvement_pct | median_ba_improvement_pct | bas_beating_df | n_bas |
| --- | --- | --- | --- | --- | --- |
| dfin_wobs | all | 34.645087 | 27.365323 | 18 | 20 |
| dfin_wobs | quality_screened | 37.140475 | 27.448355 | 18 | 20 |
| dfin_wfcst | all | 32.477937 | 26.873965 | 17 | 20 |
| dfin_wfcst | quality_screened | 34.828156 | 26.807719 | 17 | 20 |
| dfin_wnone | all | 31.654105 | 24.543099 | 15 | 20 |
| dfin_wnone | quality_screened | 33.965623 | 24.527218 | 15 | 20 |
| dfout_wobs | all | 5.218400 | -0.144901 | 10 | 20 |
| dfout_wobs | quality_screened | 5.060059 | -7.656601 | 9 | 20 |
| dfout_wfcst | all | 0.700524 | -9.593435 | 8 | 20 |
| dfout_wfcst | quality_screened | 0.179802 | -15.477716 | 8 | 20 |
| dfout_wnone | all | -24.552117 | -37.420739 | 6 | 20 |
| dfout_wnone | quality_screened | -27.143135 | -40.940188 | 6 | 20 |
| legacy_rowshift | all | 34.979972 | 27.348631 | 18 | 20 |
| legacy_rowshift | quality_screened | 37.506377 | 27.406593 | 18 | 20 |

These percentages use a potentially later-information comparator, not a matched-cutoff superiority test. Remaining arms: [claim_inflation.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/leakage/tables/claim_inflation.csv>)

### Cold start decomposition

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | TG | 1.069430 | 0.991252 | 1.183122 | 0.300000 |
| 30 | FC | 0.998329 | 0.968479 | 1.022871 | 0.300000 |
| 30 | PE | 1.004429 | 0.997548 | 1.006978 | 0.000000 |
| 30 | NFB | 1.098874 | 1.066197 | 1.161665 | 0.200000 |
| 90 | TG | 0.915452 | 0.833818 | 0.951176 | 0.800000 |
| 90 | FC | 1.072831 | 1.017409 | 1.124656 | 0.650000 |
| 90 | PE | 0.999373 | 0.972817 | 1.017390 | 0.350000 |
| 90 | NFB | 1.024567 | 0.945967 | 1.069211 | 0.350000 |
| 365 | TG | 0.965432 | 0.930917 | 0.977869 | 0.750000 |
| 365 | FC | 0.998538 | 0.978354 | 1.012909 | 0.150000 |
| 365 | PE | 1.023129 | 1.012737 | 1.047661 | 0.100000 |
| 365 | NFB | 1.026601 | 1.008086 | 1.034292 | 0.200000 |

Gain ratios TG/PE/NFB use harm <0.98; FC is an error ratio with harm >1.02. Seed means precede per-date ratios, date means within BA precede BA inference.

[decomposition.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/cold_start/val/decomposition.csv>)

### Per BA cold start at 30 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 1.007911 | 0.959646 | 1.009020 | 0.891587 |
| BPAT | 1.468926 | 1.005815 | 1.008258 | 1.337187 |
| CISO | 1.032321 | 0.998180 | 0.992471 | 1.090373 |
| CPLE | 1.175795 | 0.934815 | 1.004751 | 1.175386 |
| DUK | 0.945453 | 1.001829 | 0.988128 | 1.096754 |
| ERCO | 0.974592 | 0.998479 | 1.004433 | 0.931331 |
| FPC | 1.178750 | 1.110976 | 1.004424 | 1.092817 |
| FPL | 1.172352 | 0.977312 | 1.007160 | 1.145645 |
| ISNE | 0.926208 | 1.241268 | 0.998115 | 0.946797 |
| LGEE | 1.092034 | 0.871932 | 1.012802 | 1.253919 |
| MISO | 0.925380 | 0.948468 | 1.006795 | 1.147944 |
| NEVP | 0.916631 | 0.678674 | 0.996232 | 1.074613 |
| NYIS | 0.867985 | 1.012556 | 1.000623 | 1.057780 |
| PACE | 1.252241 | 1.061664 | 1.009331 | 1.131941 |
| PJM | 1.044635 | 0.891987 | 0.997817 | 1.266891 |
| PSCO | 1.046827 | 1.033187 | 1.006699 | 1.100993 |
| SOCO | 1.211016 | 1.272600 | 0.991391 | 1.000335 |
| SRP | 1.187494 | 1.350933 | 0.997280 | 0.971282 |
| SWPP | 1.244425 | 0.989671 | 0.990910 | 1.250452 |
| TVA | 1.219584 | 0.982145 | 1.019500 | 1.230011 |

### Per BA cold start at 90 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.658812 | 0.925722 | 0.965773 | 0.822133 |
| BPAT | 1.183430 | 1.027491 | 1.021359 | 1.201779 |
| CISO | 0.955506 | 1.074802 | 0.986426 | 1.042172 |
| CPLE | 0.823055 | 1.008191 | 1.016255 | 1.023016 |
| DUK | 0.835531 | 1.041031 | 0.960433 | 1.026118 |
| ERCO | 0.902413 | 1.150656 | 0.975424 | 0.852498 |
| FPC | 1.118223 | 1.648328 | 1.018525 | 0.921868 |
| FPL | 0.996627 | 1.369184 | 0.985192 | 0.912224 |
| ISNE | 0.829535 | 0.993431 | 0.914592 | 1.017204 |
| LGEE | 0.885075 | 1.018531 | 1.027730 | 1.064299 |
| MISO | 0.967546 | 1.103289 | 0.998404 | 1.097852 |
| NEVP | 0.754067 | 1.016287 | 1.000343 | 0.989834 |
| NYIS | 0.832105 | 1.230832 | 0.896568 | 0.970067 |
| PACE | 1.103237 | 1.110779 | 0.902622 | 1.226841 |
| PJM | 0.857472 | 1.138532 | 0.970210 | 1.029553 |
| PSCO | 0.928490 | 0.891183 | 1.004498 | 1.126774 |
| SOCO | 0.827328 | 1.107728 | 1.152250 | 0.897534 |
| SRP | 0.943953 | 1.387660 | 1.004463 | 0.837003 |
| SWPP | 0.934135 | 0.864314 | 1.036034 | 1.145176 |
| TVA | 0.946846 | 1.070859 | 1.049795 | 1.074122 |

### Per BA cold start at 365 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.963731 | 0.996477 | 1.000482 | 1.034937 |
| BPAT | 0.981890 | 1.018171 | 1.051071 | 1.033269 |
| CISO | 0.972339 | 0.977362 | 0.969239 | 1.045187 |
| CPLE | 0.928849 | 0.978203 | 1.050342 | 1.019712 |
| DUK | 0.967132 | 1.025086 | 1.029665 | 1.022315 |
| ERCO | 0.959055 | 1.024803 | 1.014324 | 1.000889 |
| FPC | 0.991230 | 1.008774 | 1.026840 | 1.031409 |
| FPL | 0.851457 | 1.004477 | 1.047518 | 0.968603 |
| ISNE | 0.932985 | 0.978506 | 1.015848 | 1.019037 |
| LGEE | 1.008237 | 1.000600 | 1.047804 | 1.048975 |
| MISO | 0.983196 | 1.017044 | 1.018992 | 1.030887 |
| NEVP | 0.856266 | 0.927854 | 0.995324 | 1.002621 |
| NYIS | 0.976858 | 0.986136 | 1.019418 | 1.048401 |
| PACE | 0.920294 | 1.179766 | 1.181447 | 0.967631 |
| PJM | 0.978880 | 1.004696 | 1.046703 | 1.042436 |
| PSCO | 0.937419 | 0.974457 | 1.006443 | 1.013552 |
| SOCO | 0.973145 | 1.017932 | 1.066784 | 1.033647 |
| SRP | 0.702315 | 0.947870 | 1.011149 | 0.931742 |
| SWPP | 0.576548 | 0.786020 | 0.906550 | 0.841294 |
| TVA | 1.003529 | 0.990582 | 1.070647 | 1.094139 |

All per-arm nMAE/MASE/peak scores: [per_ba.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/cold_start/val/per_ba.csv>)

### Fixed local and pooled hybrid control

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | fed_hybrid_over_pooled_hybrid | 1.007518 | 0.984314 | 1.022928 | 0.300000 |
| 30 | pooled_hybrid_over_local | 0.906788 | 0.862492 | 0.978856 | 0.250000 |
| 30 | local_over_pooled_hybrid | 1.128616 | 1.042434 | 1.187919 | 0.150000 |
| 90 | fed_hybrid_over_pooled_hybrid | 1.035053 | 0.995384 | 1.075261 | 0.550000 |
| 90 | pooled_hybrid_over_local | 0.969967 | 0.916996 | 1.018745 | 0.300000 |
| 90 | local_over_pooled_hybrid | 1.060803 | 1.005231 | 1.104316 | 0.200000 |
| 365 | fed_hybrid_over_pooled_hybrid | 0.997830 | 0.991542 | 1.002821 | 0.050000 |
| 365 | pooled_hybrid_over_local | 0.970869 | 0.965029 | 0.991596 | 0.200000 |
| 365 | local_over_pooled_hybrid | 1.030433 | 1.011157 | 1.036872 | 0.200000 |

## H1

### Full history in DF out and forecast weather

| arm | median | ci_lower | ci_upper | harm_share_vs_local_lgbm | harm_share_gt2pct_vs_local_lgbm |
| --- | --- | --- | --- | --- | --- |
| centralized | 0.049510 | 0.043179 | 0.055235 | 0.800000 | 0.800000 |
| ditto | 0.046308 | 0.041909 | 0.052584 | 0.900000 | 0.850000 |
| eia_df | 0.039722 | 0.027074 | 0.080516 | 0.400000 | 0.400000 |
| fedavg | 0.060236 | 0.053575 | 0.069789 | 1.000000 | 0.950000 |
| local | 0.046483 | 0.041306 | 0.053212 | 0.750000 | 0.700000 |
| local_lgbm | 0.044153 | 0.040628 | 0.048785 | 0.000000 | 0.000000 |
| pooled_lgbm | 0.045966 | 0.042552 | 0.049394 | 0.650000 | 0.500000 |
| seasonal_naive | 0.098450 | 0.091208 | 0.118105 | 1.000000 | 1.000000 |

[leakage_ladder.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/leakage/tables/leakage_ladder.csv>)

### All leakage cells and timing effects

| cell | centralized | ditto | eia_df | fedavg | local | local_lgbm | pooled_lgbm | seasonal_naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dfin_wfcst | 0.033633 | 0.029492 | 0.039722 | 0.033234 | 0.028315 | 0.030860 | 0.029271 | 0.098450 |
| dfin_wnone | 0.033031 | 0.029070 | 0.039722 | 0.032855 | 0.029006 | 0.029417 | 0.030218 | 0.098450 |
| dfin_wobs | 0.031692 | 0.029616 | 0.039722 | 0.033627 | 0.027071 | 0.029453 | 0.028715 | 0.098450 |
| dfout_wfcst | 0.049510 | 0.046308 | 0.039722 | 0.060236 | 0.046483 | 0.044153 | 0.045966 | 0.098450 |
| dfout_wnone | 0.064390 | 0.060459 | 0.039722 | 0.064976 | 0.060215 | 0.055806 | 0.053700 | 0.098450 |
| dfout_wobs | 0.047098 | 0.043545 | 0.039722 | 0.057071 | 0.042465 | 0.040250 | 0.042023 | 0.098450 |
| legacy_rowshift | 0.032375 | 0.028590 | 0.039722 | 0.033555 | 0.028125 | 0.028919 | 0.028722 | 0.098450 |

Fixed local LightGBM contrasts; ratios use the stated numerator/denominator:

| effect | numerator | denominator | median | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- |
| DF_wobs | dfin_wobs | dfout_wobs | 0.689494 | 0.579740 | 0.836735 |
| DF_wfcst | dfin_wfcst | dfout_wfcst | 0.681742 | 0.597724 | 0.863823 |
| DF_wnone | dfin_wnone | dfout_wnone | 0.546564 | 0.445003 | 0.753000 |
| weather_oracle_dfin | dfin_wobs | dfin_wfcst | 0.954628 | 0.931272 | 1.003159 |
| weather_oracle_dfout | dfout_wobs | dfout_wfcst | 0.958914 | 0.909940 | 0.982783 |
| weather_value_dfin | dfin_wfcst | dfin_wnone | 1.005849 | 0.970068 | 1.042257 |
| weather_value_dfout | dfout_wfcst | dfout_wnone | 0.852633 | 0.759278 | 0.978055 |
| lag | legacy_rowshift | dfin_wobs | 0.995783 | 0.992245 | 0.999814 |

All arm and quality-screened timing contrasts: [effects.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/leakage/tables/effects.csv>)

### Operator forecast claim inflation

| cell | screen | pooled_improvement_pct | median_ba_improvement_pct | bas_beating_df | n_bas |
| --- | --- | --- | --- | --- | --- |
| dfin_wobs | all | 35.032119 | 26.060846 | 17 | 20 |
| dfin_wobs | quality_screened | 34.895725 | 26.193003 | 16 | 20 |
| dfin_wfcst | all | 32.898177 | 23.017152 | 15 | 20 |
| dfin_wfcst | quality_screened | 32.598252 | 23.094722 | 15 | 20 |
| dfin_wnone | all | 31.201855 | 20.125590 | 16 | 20 |
| dfin_wnone | quality_screened | 31.450679 | 20.479325 | 16 | 20 |
| dfout_wobs | all | 4.875530 | -10.293883 | 8 | 20 |
| dfout_wobs | quality_screened | 2.398121 | -11.813396 | 8 | 20 |
| dfout_wfcst | all | -2.226725 | -16.302759 | 8 | 20 |
| dfout_wfcst | quality_screened | -5.015065 | -17.992606 | 8 | 20 |
| dfout_wnone | all | -17.882969 | -37.646482 | 8 | 20 |
| dfout_wnone | quality_screened | -21.236074 | -37.985954 | 8 | 20 |
| legacy_rowshift | all | 35.685297 | 26.668662 | 18 | 20 |
| legacy_rowshift | quality_screened | 35.512460 | 26.782879 | 18 | 20 |

These percentages use a potentially later-information comparator, not a matched-cutoff superiority test. Remaining arms: [claim_inflation.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/leakage/tables/claim_inflation.csv>)

### Cold start decomposition

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | TG | 1.027729 | 0.935397 | 1.066323 | 0.400000 |
| 30 | FC | 0.966005 | 0.913567 | 1.019046 | 0.300000 |
| 30 | PE | 0.997362 | 0.993785 | 1.000419 | 0.000000 |
| 30 | NFB | 1.120843 | 1.005843 | 1.150655 | 0.200000 |
| 90 | TG | 0.829813 | 0.741446 | 0.923938 | 0.850000 |
| 90 | FC | 0.935853 | 0.856478 | 0.979038 | 0.200000 |
| 90 | PE | 0.980384 | 0.959872 | 0.991832 | 0.500000 |
| 90 | NFB | 1.026973 | 0.973619 | 1.062901 | 0.300000 |
| 365 | TG | 0.956069 | 0.938466 | 0.972913 | 0.850000 |
| 365 | FC | 1.000025 | 0.987965 | 1.007071 | 0.250000 |
| 365 | PE | 1.027434 | 1.011993 | 1.042663 | 0.050000 |
| 365 | NFB | 1.015311 | 1.011540 | 1.022096 | 0.100000 |

Gain ratios TG/PE/NFB use harm <0.98; FC is an error ratio with harm >1.02. Seed means precede per-date ratios, date means within BA precede BA inference.

[decomposition.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/cold_start/H1/decomposition.csv>)

### Per BA cold start at 30 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 1.044116 | 1.429835 | 0.999981 | 0.948457 |
| BPAT | 1.211531 | 0.998890 | 1.006354 | 1.177560 |
| CISO | 0.871263 | 0.994157 | 0.992650 | 0.986508 |
| CPLE | 1.020128 | 0.835149 | 0.995333 | 1.194367 |
| DUK | 1.070221 | 0.857831 | 0.996567 | 1.178898 |
| ERCO | 0.959875 | 0.816475 | 0.999912 | 0.994818 |
| FPC | 1.243076 | 1.427579 | 1.007444 | 1.054767 |
| FPL | 1.195388 | 0.976775 | 1.007384 | 1.154630 |
| ISNE | 0.950552 | 0.860835 | 0.998215 | 1.178746 |
| LGEE | 1.014665 | 0.897460 | 1.000857 | 1.288684 |
| MISO | 0.917194 | 0.944393 | 0.992024 | 1.016868 |
| NEVP | 0.672668 | 1.021474 | 0.998158 | 0.819628 |
| NYIS | 0.904918 | 0.947241 | 0.990921 | 1.114733 |
| PACE | 1.044980 | 0.955235 | 0.994619 | 1.146680 |
| PJM | 0.920243 | 0.902405 | 0.994292 | 1.055703 |
| PSCO | 1.035329 | 0.924728 | 1.002811 | 1.131325 |
| SOCO | 1.233495 | 1.016617 | 0.991426 | 1.137316 |
| SRP | 1.062425 | 1.502241 | 1.003506 | 0.957218 |
| SWPP | 1.086039 | 1.028517 | 0.988863 | 1.126953 |
| TVA | 0.871266 | 1.023360 | 0.993278 | 0.878381 |

### Per BA cold start at 90 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.889941 | 1.673004 | 0.985907 | 0.781717 |
| BPAT | 0.972729 | 0.990592 | 1.049176 | 1.057580 |
| CISO | 0.860664 | 0.967485 | 0.976540 | 1.048156 |
| CPLE | 0.786601 | 0.965310 | 0.982154 | 1.024202 |
| DUK | 0.750040 | 0.806847 | 0.995238 | 1.068223 |
| ERCO | 0.941417 | 0.834347 | 1.009469 | 1.131722 |
| FPC | 1.113253 | 1.278445 | 0.988426 | 1.023042 |
| FPL | 1.034673 | 1.339710 | 1.028310 | 0.947378 |
| ISNE | 0.861310 | 0.872521 | 0.928804 | 1.158722 |
| LGEE | 0.707193 | 0.769450 | 0.952023 | 1.239347 |
| MISO | 0.669237 | 0.946977 | 0.923309 | 0.913777 |
| NEVP | 0.685522 | 0.870523 | 1.047869 | 0.798619 |
| NYIS | 0.763459 | 0.953448 | 0.922973 | 1.016930 |
| PACE | 0.732852 | 0.903052 | 0.976398 | 1.047703 |
| PJM | 0.696988 | 0.842433 | 0.893620 | 0.999860 |
| PSCO | 0.949953 | 0.924729 | 0.967720 | 1.090702 |
| SOCO | 0.798963 | 0.816099 | 0.978613 | 1.087232 |
| SRP | 1.090365 | 2.159253 | 1.040197 | 0.807908 |
| SWPP | 0.906460 | 1.001452 | 0.983818 | 1.029745 |
| TVA | 0.544304 | 0.675465 | 0.898818 | 0.858115 |

### Per BA cold start at 365 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.994519 | 1.027714 | 1.008868 | 1.004181 |
| BPAT | 0.984255 | 1.010193 | 1.010533 | 1.033313 |
| CISO | 0.939035 | 1.003617 | 1.005816 | 1.014583 |
| CPLE | 0.936731 | 0.961288 | 1.004659 | 1.030024 |
| DUK | 0.921696 | 0.983333 | 1.029505 | 1.012915 |
| ERCO | 0.972326 | 1.105763 | 1.087689 | 0.983034 |
| FPC | 0.956277 | 0.999590 | 1.039950 | 1.022938 |
| FPL | 0.968346 | 1.028051 | 1.030273 | 1.010166 |
| ISNE | 0.955862 | 0.986173 | 1.015452 | 1.020528 |
| LGEE | 0.937897 | 0.985506 | 1.048517 | 1.026349 |
| MISO | 0.949800 | 1.003949 | 1.013454 | 1.024713 |
| NEVP | 0.791603 | 0.974695 | 0.992954 | 0.969445 |
| NYIS | 0.945417 | 0.994461 | 1.030988 | 1.015464 |
| PACE | 0.970012 | 1.002595 | 1.045375 | 1.016925 |
| PJM | 0.979929 | 1.000460 | 1.023602 | 1.036721 |
| PSCO | 0.973500 | 0.998142 | 1.025364 | 1.015157 |
| SOCO | 0.931031 | 0.989758 | 1.069772 | 1.013523 |
| SRP | 0.989158 | 1.071812 | 1.062304 | 1.000507 |
| SWPP | 0.978857 | 1.033280 | 1.101000 | 1.021253 |
| TVA | 0.063872 | 0.342500 | 0.740709 | 0.349690 |

All per-arm nMAE/MASE/peak scores: [per_ba.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/cold_start/H1/per_ba.csv>)

### Fixed local and pooled hybrid control

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | fed_hybrid/pool_hybrid | 1.003829 | 0.969022 | 1.032619 | 0.400000 |
| 30 | pool_hybrid/local_best_error | 0.897714 | 0.880931 | 0.974940 | 0.250000 |
| 30 | local_best/pool_hybrid_gain | 1.122525 | 1.036507 | 1.155945 | 0.150000 |
| 90 | fed_hybrid/pool_hybrid | 0.947624 | 0.897688 | 1.006581 | 0.300000 |
| 90 | pool_hybrid/local_best_error | 1.043120 | 0.947250 | 1.155037 | 0.550000 |
| 90 | local_best/pool_hybrid_gain | 0.969082 | 0.932469 | 1.058773 | 0.550000 |
| 365 | fed_hybrid/pool_hybrid | 1.001653 | 0.997739 | 1.007634 | 0.150000 |
| 365 | pool_hybrid/local_best_error | 0.982119 | 0.974450 | 0.985600 | 0.100000 |
| 365 | local_best/pool_hybrid_gain | 1.018488 | 1.014841 | 1.027044 | 0.100000 |

### Registered hypotheses

| hypothesis | median | ci_lower | ci_upper | n_bas | resamples | seed | harmed_bas | p_raw | practical_pass | p_holm | confirmatory_pass | split | role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | 1.056372 | 1.034426 | 1.079073 | 20 | 10000 | 2026 | 18.000000 | 0.999997 | False | 0.999997 | False | H1 | primary preregistered evaluation |
| H2@30 | 1.120843 | 1.005843 | 1.150655 | 20 | 10000 | 2026 | 4.000000 | 0.009617 | True | 0.038467 | True | H1 | primary preregistered evaluation |
| H2@90 | 1.026973 | 0.973619 | 1.062901 | 20 | 10000 | 2026 | 6.000000 | 0.350591 | False | 0.701181 | False | H1 | primary preregistered evaluation |
| H3 | 0.954596 | 0.919722 | 0.994156 | 20 | 10000 | 2026 | UNKNOWN | 0.031861 | True | 0.095584 | False | H1 | primary preregistered evaluation |

Original fixed FedAvg fine-tuned criterion retained as secondary:

| k | quantity | median | ci_lower | ci_upper | n_bas | resamples | seed | any_error_harmed_BAs | v4_secondary_practical_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | fed_ft/local_lgbm | 1.055333 | 0.905437 | 1.217832 | 20 | 10000 | 2026 | 12 | False |
| 90 | fed_ft/local_lgbm | 1.214964 | 1.084297 | 1.472618 | 20 | 10000 | 2026 | 18 | False |

### Coverage and compute evidence

| ba_id | split | calendar_hours | missing_or_nonpositive_targets | common_eligible_hours | unusable_common_pct |
| --- | --- | --- | --- | --- | --- |
| AZPS | H1 | 8760 | 0 | 8673 | 0.993151 |
| AZPS | train | 17352 | 2 | 17255 | 0.559013 |
| AZPS | val | 8784 | 0 | 8764 | 0.227687 |
| BPAT | H1 | 8760 | 0 | 8673 | 0.993151 |
| BPAT | train | 17352 | 0 | 17271 | 0.466805 |
| BPAT | val | 8784 | 0 | 8753 | 0.352914 |
| CISO | H1 | 8760 | 48 | 8529 | 2.636986 |
| CISO | train | 17352 | 4 | 17272 | 0.461042 |
| CISO | val | 8784 | 48 | 8544 | 2.732240 |
| CPLE | H1 | 8760 | 25 | 8622 | 1.575342 |
| CPLE | train | 17352 | 23 | 17260 | 0.530198 |
| CPLE | val | 8784 | 0 | 8784 | 0.000000 |
| DUK | H1 | 8760 | 25 | 8623 | 1.563927 |
| DUK | train | 17352 | 0 | 17211 | 0.812586 |
| DUK | val | 8784 | 0 | 8687 | 1.104281 |
| ERCO | H1 | 8760 | 48 | 8553 | 2.363014 |
| ERCO | train | 17352 | 0 | 17237 | 0.662748 |
| ERCO | val | 8784 | 0 | 8776 | 0.091075 |
| FPC | H1 | 8760 | 25 | 8623 | 1.563927 |
| FPC | train | 17352 | 0 | 17317 | 0.201706 |
| FPC | val | 8784 | 0 | 8748 | 0.409836 |
| FPL | H1 | 8760 | 3 | 8642 | 1.347032 |
| FPL | train | 17352 | 655 | 16265 | 6.264408 |
| FPL | val | 8784 | 75 | 8611 | 1.969490 |
| ISNE | H1 | 8760 | 2 | 8668 | 1.050228 |
| ISNE | train | 17352 | 0 | 17316 | 0.207469 |
| ISNE | val | 8784 | 0 | 8780 | 0.045537 |
| LGEE | H1 | 8760 | 0 | 8673 | 0.993151 |
| LGEE | train | 17352 | 0 | 17302 | 0.288151 |
| LGEE | val | 8784 | 0 | 8761 | 0.261840 |
| MISO | H1 | 8760 | 23 | 8627 | 1.518265 |
| MISO | train | 17352 | 3 | 17230 | 0.703089 |
| MISO | val | 8784 | 24 | 8712 | 0.819672 |
| NEVP | H1 | 8760 | 17 | 8640 | 1.369863 |
| NEVP | train | 17352 | 0 | 17266 | 0.495620 |
| NEVP | val | 8784 | 0 | 8584 | 2.276867 |
| NYIS | H1 | 8760 | 2 | 8668 | 1.050228 |
| NYIS | train | 17352 | 0 | 17297 | 0.316966 |
| NYIS | val | 8784 | 3 | 8742 | 0.478142 |
| PACE | H1 | 8760 | 0 | 8673 | 0.993151 |
| PACE | train | 17352 | 0 | 17259 | 0.535961 |
| PACE | val | 8784 | 0 | 8772 | 0.136612 |
| PJM | H1 | 8760 | 25 | 8623 | 1.563927 |
| PJM | train | 17352 | 48 | 17228 | 0.714615 |
| PJM | val | 8784 | 47 | 8685 | 1.127049 |
| PSCO | H1 | 8760 | 1 | 8670 | 1.027397 |
| PSCO | train | 17352 | 34 | 17188 | 0.945136 |
| PSCO | val | 8784 | 1 | 8776 | 0.091075 |
| SOCO | H1 | 8760 | 0 | 8672 | 1.004566 |
| SOCO | train | 17352 | 0 | 17326 | 0.149839 |
| SOCO | val | 8784 | 0 | 8783 | 0.011384 |
| SRP | H1 | 8760 | 3 | 8667 | 1.061644 |
| SRP | train | 17352 | 1 | 12907 | 25.616644 |
| SRP | val | 8784 | 48 | 8621 | 1.855647 |
| SWPP | H1 | 8760 | 0 | 8641 | 1.358447 |
| SWPP | train | 17352 | 0 | 17211 | 0.812586 |
| SWPP | val | 8784 | 1 | 8736 | 0.546448 |
| TVA | H1 | 8760 | 0 | 8672 | 1.004566 |
| TVA | train | 17352 | 1 | 17208 | 0.829876 |
| TVA | val | 8784 | 0 | 8784 | 0.000000 |

[hrrr_coverage.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/data/hrrr_coverage.json>)

[observed_weather_coverage.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/data/observed_weather_coverage.json>)

[donor_budgets.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/cold_start/H1/donor_budgets.csv>)

[compute_and_metrics.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/cold_start/H1/compute_and_metrics.csv>)

[compute_summary.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H1/cold_start/H1/compute_summary.json>)

### Donor training budgets

| family | banks | donor_rows_summed_over_banks | gradient_steps | model_payload_bytes | computed_pretraining_bytes | stored_fit_task_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| fed | 240 | 131993703 | 13980276 | 24584.000000 | 2017854720 | 57041.768240 |
| pool | 240 | 131993703 | 4641489 | 12292.000000 | 0 | 19975.779587 |

Banks are distinct target/date/seed/family fits within the split. Rows summed over banks are repeated fitting inputs, not unique dataset rows. Stored concurrent task durations are not elapsed wall time, and shared cache fits must not be counted again across phases. Payload bytes are computed simulation traffic, not a measured network transfer.

## H2

### Full history in DF out and forecast weather

| arm | median | ci_lower | ci_upper | harm_share_vs_local_lgbm | harm_share_gt2pct_vs_local_lgbm |
| --- | --- | --- | --- | --- | --- |
| centralized | 0.058084 | 0.048763 | 0.067231 | 0.750000 | 0.750000 |
| ditto | 0.056783 | 0.049561 | 0.067431 | 0.900000 | 0.800000 |
| eia_df | 0.061576 | 0.032000 | 0.110189 | 0.450000 | 0.450000 |
| fedavg | 0.069729 | 0.059480 | 0.083838 | 0.950000 | 0.900000 |
| local | 0.056619 | 0.047249 | 0.064791 | 0.750000 | 0.650000 |
| local_lgbm | 0.053182 | 0.048190 | 0.061959 | 0.000000 | 0.000000 |
| pooled_lgbm | 0.050269 | 0.047508 | 0.060499 | 0.400000 | 0.400000 |
| seasonal_naive | 0.110745 | 0.096365 | 0.141913 | 1.000000 | 1.000000 |

[leakage_ladder.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/leakage/tables/leakage_ladder.csv>)

### All leakage cells and timing effects

| cell | centralized | ditto | eia_df | fedavg | local | local_lgbm | pooled_lgbm | seasonal_naive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dfin_wfcst | 0.048295 | 0.043949 | 0.061576 | 0.048955 | 0.043500 | 0.042322 | 0.043345 | 0.110745 |
| dfin_wnone | 0.049740 | 0.046296 | 0.061576 | 0.050672 | 0.045775 | 0.044140 | 0.044796 | 0.110745 |
| dfin_wobs | 0.046600 | 0.040885 | 0.061576 | 0.047710 | 0.040154 | 0.039678 | 0.041772 | 0.110745 |
| dfout_wfcst | 0.058084 | 0.056783 | 0.061576 | 0.069729 | 0.056619 | 0.053182 | 0.050269 | 0.110745 |
| dfout_wnone | 0.074081 | 0.070928 | 0.061576 | 0.075782 | 0.068376 | 0.060256 | 0.059155 | 0.110745 |
| dfout_wobs | 0.055070 | 0.056492 | 0.061576 | 0.069042 | 0.052553 | 0.049898 | 0.047412 | 0.110745 |
| legacy_rowshift | 0.046347 | 0.040711 | 0.061576 | 0.047889 | 0.039295 | 0.039504 | 0.041526 | 0.110745 |

Fixed local LightGBM contrasts; ratios use the stated numerator/denominator:

| effect | numerator | denominator | median | ci_lower | ci_upper |
| --- | --- | --- | --- | --- | --- |
| DF_wobs | dfin_wobs | dfout_wobs | 0.776818 | 0.561207 | 0.943790 |
| DF_wfcst | dfin_wfcst | dfout_wfcst | 0.777281 | 0.564451 | 0.970489 |
| DF_wnone | dfin_wnone | dfout_wnone | 0.589406 | 0.501845 | 0.934988 |
| weather_oracle_dfin | dfin_wobs | dfin_wfcst | 0.983966 | 0.948356 | 1.001149 |
| weather_oracle_dfout | dfout_wobs | dfout_wfcst | 0.964973 | 0.924037 | 0.990831 |
| weather_value_dfin | dfin_wfcst | dfin_wnone | 1.018486 | 0.944932 | 1.046892 |
| weather_value_dfout | dfout_wfcst | dfout_wnone | 0.882589 | 0.792177 | 0.961330 |
| lag | legacy_rowshift | dfin_wobs | 0.996473 | 0.991579 | 1.000293 |

All arm and quality-screened timing contrasts: [effects.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/leakage/tables/effects.csv>)

### Operator forecast claim inflation

| cell | screen | pooled_improvement_pct | median_ba_improvement_pct | bas_beating_df | n_bas |
| --- | --- | --- | --- | --- | --- |
| dfin_wobs | all | 32.172510 | 29.886981 | 17 | 20 |
| dfin_wobs | quality_screened | 30.250980 | 26.910491 | 16 | 20 |
| dfin_wfcst | all | 30.992095 | 27.394549 | 16 | 20 |
| dfin_wfcst | quality_screened | 28.660429 | 23.964319 | 13 | 20 |
| dfin_wnone | all | 29.755689 | 28.710733 | 18 | 20 |
| dfin_wnone | quality_screened | 30.085386 | 25.739825 | 16 | 20 |
| dfout_wobs | all | 5.373584 | -3.187540 | 10 | 20 |
| dfout_wobs | quality_screened | -8.077658 | -23.631202 | 7 | 20 |
| dfout_wfcst | all | 0.204284 | -7.427817 | 9 | 20 |
| dfout_wfcst | quality_screened | -14.148612 | -29.353263 | 7 | 20 |
| dfout_wnone | all | -5.044855 | -14.591839 | 10 | 20 |
| dfout_wnone | quality_screened | -19.665842 | -46.248115 | 8 | 20 |
| legacy_rowshift | all | 32.836232 | 30.129964 | 17 | 20 |
| legacy_rowshift | quality_screened | 30.951583 | 27.096223 | 16 | 20 |

These percentages use a potentially later-information comparator, not a matched-cutoff superiority test. Remaining arms: [claim_inflation.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/leakage/tables/claim_inflation.csv>)

### Cold start decomposition

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | TG | 1.017964 | 0.936686 | 1.123259 | 0.400000 |
| 30 | FC | 0.949029 | 0.911162 | 0.987080 | 0.150000 |
| 30 | PE | 1.004925 | 1.000455 | 1.007674 | 0.000000 |
| 30 | NFB | 1.140887 | 1.089724 | 1.159217 | 0.050000 |
| 90 | TG | 0.914344 | 0.793258 | 0.955705 | 0.800000 |
| 90 | FC | 1.080549 | 1.040460 | 1.140929 | 0.800000 |
| 90 | PE | 0.992006 | 0.986075 | 1.008666 | 0.200000 |
| 90 | NFB | 0.987322 | 0.943584 | 1.037537 | 0.500000 |
| 365 | TG | 0.970146 | 0.959382 | 0.985007 | 0.550000 |
| 365 | FC | 0.986879 | 0.972513 | 1.001963 | 0.200000 |
| 365 | PE | 1.024992 | 1.013222 | 1.046928 | 0.000000 |
| 365 | NFB | 1.034164 | 1.019950 | 1.049383 | 0.050000 |

Gain ratios TG/PE/NFB use harm <0.98; FC is an error ratio with harm >1.02. Seed means precede per-date ratios, date means within BA precede BA inference.

[decomposition.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/cold_start/H2/decomposition.csv>)

### Per BA cold start at 30 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 1.198525 | 0.970148 | 0.998557 | 1.149433 |
| BPAT | 0.863038 | 1.057011 | 0.985665 | 0.978350 |
| CISO | 1.059347 | 0.983118 | 0.999356 | 1.096877 |
| CPLE | 0.954083 | 0.960972 | 1.005098 | 1.081628 |
| DUK | 0.925947 | 0.882143 | 1.006275 | 1.159830 |
| ERCO | 1.294110 | 1.015098 | 1.004752 | 1.173327 |
| FPC | 1.212642 | 1.052109 | 1.001554 | 1.132617 |
| FPL | 1.222852 | 0.937086 | 0.999177 | 1.189580 |
| ISNE | 0.916208 | 1.224411 | 1.009974 | 1.006049 |
| LGEE | 0.937354 | 0.856294 | 1.010438 | 1.142630 |
| MISO | 1.161141 | 0.977291 | 1.006400 | 1.180305 |
| NEVP | 0.853225 | 0.858297 | 1.009299 | 1.035312 |
| NYIS | 0.991050 | 0.921751 | 1.008948 | 1.151483 |
| PACE | 1.054937 | 0.992231 | 1.005744 | 1.082571 |
| PJM | 1.169652 | 0.991043 | 1.013840 | 1.245705 |
| PSCO | 1.085377 | 0.900572 | 1.002132 | 1.134217 |
| SOCO | 0.928842 | 0.881341 | 1.003207 | 1.184883 |
| SRP | 1.003670 | 0.932602 | 0.998697 | 1.080674 |
| SWPP | 1.032257 | 0.935745 | 0.992753 | 1.158604 |
| TVA | 0.936019 | 0.845341 | 1.019241 | 1.139143 |

### Per BA cold start at 90 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.965994 | 1.134089 | 0.972784 | 0.974707 |
| BPAT | 0.693716 | 1.040478 | 0.992263 | 0.835185 |
| CISO | 0.928389 | 1.104666 | 0.990765 | 0.977381 |
| CPLE | 0.769467 | 1.173174 | 1.011521 | 0.908333 |
| DUK | 0.755515 | 1.038574 | 1.017163 | 0.924763 |
| ERCO | 1.093595 | 1.344557 | 1.045277 | 1.031620 |
| FPC | 0.869710 | 1.098423 | 1.024020 | 1.053497 |
| FPL | 1.100303 | 1.070926 | 1.009886 | 1.164104 |
| ISNE | 0.930667 | 1.040442 | 0.991749 | 1.033397 |
| LGEE | 0.783387 | 0.977156 | 0.987209 | 0.997263 |
| MISO | 0.945416 | 1.335455 | 0.996018 | 0.915863 |
| NEVP | 0.624888 | 0.849302 | 0.990030 | 0.923040 |
| NYIS | 0.931406 | 1.059649 | 0.994960 | 1.022256 |
| PACE | 0.870216 | 0.900758 | 0.984942 | 1.068046 |
| PJM | 1.096157 | 1.214097 | 1.017176 | 1.054163 |
| PSCO | 1.028991 | 1.044366 | 1.007446 | 1.041676 |
| SOCO | 0.803129 | 1.147770 | 0.930254 | 0.971792 |
| SRP | 0.900300 | 1.226327 | 0.976481 | 0.890063 |
| SWPP | 0.969007 | 1.090171 | 0.983791 | 1.051090 |
| TVA | 0.712363 | 0.985273 | 0.964332 | 0.962404 |

### Per BA cold start at 365 days

| ba_id | TG | FC | PE | NFB |
| --- | --- | --- | --- | --- |
| AZPS | 0.987031 | 0.987666 | 1.012461 | 1.032702 |
| BPAT | 0.982983 | 0.984980 | 1.023161 | 1.029456 |
| CISO | 0.961568 | 1.031982 | 1.026823 | 1.001631 |
| CPLE | 0.980368 | 1.001048 | 1.030540 | 1.034312 |
| DUK | 0.960294 | 0.969238 | 1.040635 | 1.048737 |
| ERCO | 1.086284 | 1.049374 | 0.998300 | 1.054374 |
| FPC | 0.910610 | 0.943948 | 0.991815 | 1.016045 |
| FPL | 0.964359 | 0.982597 | 1.006307 | 1.034016 |
| ISNE | 1.004624 | 1.002877 | 0.999753 | 1.049849 |
| LGEE | 0.958470 | 0.975789 | 1.033726 | 1.038981 |
| MISO | 0.953700 | 1.010881 | 1.069215 | 1.016386 |
| NEVP | 0.695911 | 0.845565 | 1.020352 | 0.964043 |
| NYIS | 0.981291 | 0.964162 | 1.013983 | 1.072015 |
| PACE | 0.967233 | 1.028888 | 1.083821 | 1.017278 |
| PJM | 1.047026 | 1.045893 | 1.106572 | 1.062943 |
| PSCO | 1.042015 | 0.986092 | 1.022982 | 1.049336 |
| SOCO | 0.950818 | 0.957283 | 1.070553 | 1.050213 |
| SRP | 0.990819 | 0.992777 | 1.001609 | 1.022622 |
| SWPP | 0.973058 | 0.995172 | 1.064082 | 1.049431 |
| TVA | 0.886003 | 0.942677 | 1.053221 | 1.005533 |

All per-arm nMAE/MASE/peak scores: [per_ba.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/cold_start/H2/per_ba.csv>)

### Fixed local and pooled hybrid control

| k | quantity | median | ci_lower | ci_upper | harm_share |
| --- | --- | --- | --- | --- | --- |
| 30 | fed_hybrid/pool_hybrid | 1.005530 | 0.973580 | 1.026971 | 0.350000 |
| 30 | pool_hybrid/local_best_error | 0.896637 | 0.876681 | 0.917553 | 0.050000 |
| 30 | local_best/pool_hybrid_gain | 1.141268 | 1.093207 | 1.169075 | 0.050000 |
| 90 | fed_hybrid/pool_hybrid | 1.051189 | 1.016219 | 1.071967 | 0.650000 |
| 90 | pool_hybrid/local_best_error | 0.979505 | 0.938942 | 1.019286 | 0.250000 |
| 90 | local_best/pool_hybrid_gain | 1.024549 | 0.989130 | 1.073988 | 0.250000 |
| 365 | fed_hybrid/pool_hybrid | 0.991926 | 0.986602 | 0.999731 | 0.100000 |
| 365 | pool_hybrid/local_best_error | 0.978551 | 0.962265 | 0.983934 | 0.100000 |
| 365 | local_best/pool_hybrid_gain | 1.022898 | 1.017336 | 1.040149 | 0.100000 |

### Registered hypotheses

| hypothesis | median | ci_lower | ci_upper | n_bas | resamples | seed | harmed_bas | p_raw | practical_pass | p_holm | confirmatory_pass | split | role |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H1 | 1.066782 | 1.037832 | 1.124805 | 20 | 10000 | 2026 | 18.000000 | 0.999987 | False | 1.000000 | False | H2 | prespecified temporal robustness; same frozen choices |
| H2@30 | 1.140887 | 1.089724 | 1.159217 | 20 | 10000 | 2026 | 1.000000 | 0.000003 | True | 0.000011 | True | H2 | prespecified temporal robustness; same frozen choices |
| H2@90 | 0.987322 | 0.943584 | 1.037537 | 20 | 10000 | 2026 | 10.000000 | 0.727062 | False | 1.000000 | False | H2 | prespecified temporal robustness; same frozen choices |
| H3 | 1.017260 | 0.979432 | 1.042493 | 20 | 10000 | 2026 | UNKNOWN | 0.010742 | True | 0.032227 | True | H2 | prespecified temporal robustness; same frozen choices |

Original fixed FedAvg fine-tuned criterion retained as secondary:

| k | quantity | median | ci_lower | ci_upper | n_bas | resamples | seed | any_error_harmed_BAs | v4_secondary_practical_pass |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | fed_ft/local_lgbm | 0.932210 | 0.882415 | 0.961455 | 20 | 10000 | 2026 | 4 | True |
| 90 | fed_ft/local_lgbm | 1.241561 | 1.151604 | 1.398066 | 20 | 10000 | 2026 | 20 | False |

### Coverage and compute evidence

| ba_id | split | calendar_hours | missing_or_nonpositive_targets | common_eligible_hours | unusable_common_pct |
| --- | --- | --- | --- | --- | --- |
| AZPS | H1 | 8760 | 0 | 8673 | 0.993151 |
| AZPS | H2 | 7296 | 38 | 7240 | 0.767544 |
| AZPS | train | 17352 | 2 | 17255 | 0.559013 |
| AZPS | val | 8784 | 0 | 8764 | 0.227687 |
| BPAT | H1 | 8760 | 0 | 8673 | 0.993151 |
| BPAT | H2 | 7295 | 24 | 7267 | 0.383825 |
| BPAT | train | 17352 | 0 | 17271 | 0.466805 |
| BPAT | val | 8784 | 0 | 8753 | 0.352914 |
| CISO | H1 | 8760 | 48 | 8529 | 2.636986 |
| CISO | H2 | 7295 | 54 | 7184 | 1.521590 |
| CISO | train | 17352 | 4 | 17272 | 0.461042 |
| CISO | val | 8784 | 48 | 8544 | 2.732240 |
| CPLE | H1 | 8760 | 25 | 8622 | 1.575342 |
| CPLE | H2 | 7295 | 24 | 7267 | 0.383825 |
| CPLE | train | 17352 | 23 | 17260 | 0.530198 |
| CPLE | val | 8784 | 0 | 8784 | 0.000000 |
| DUK | H1 | 8760 | 25 | 8623 | 1.563927 |
| DUK | H2 | 7295 | 24 | 7267 | 0.383825 |
| DUK | train | 17352 | 0 | 17211 | 0.812586 |
| DUK | val | 8784 | 0 | 8687 | 1.104281 |
| ERCO | H1 | 8760 | 48 | 8553 | 2.363014 |
| ERCO | H2 | 7295 | 24 | 7267 | 0.383825 |
| ERCO | train | 17352 | 0 | 17237 | 0.662748 |
| ERCO | val | 8784 | 0 | 8776 | 0.091075 |
| FPC | H1 | 8760 | 25 | 8623 | 1.563927 |
| FPC | H2 | 7295 | 24 | 7267 | 0.383825 |
| FPC | train | 17352 | 0 | 17317 | 0.201706 |
| FPC | val | 8784 | 0 | 8748 | 0.409836 |
| FPL | H1 | 8760 | 3 | 8642 | 1.347032 |
| FPL | H2 | 7295 | 25 | 7263 | 0.438657 |
| FPL | train | 17352 | 655 | 16265 | 6.264408 |
| FPL | val | 8784 | 75 | 8611 | 1.969490 |
| ISNE | H1 | 8760 | 2 | 8668 | 1.050228 |
| ISNE | H2 | 7295 | 27 | 7261 | 0.466073 |
| ISNE | train | 17352 | 0 | 17316 | 0.207469 |
| ISNE | val | 8784 | 0 | 8780 | 0.045537 |
| LGEE | H1 | 8760 | 0 | 8673 | 0.993151 |
| LGEE | H2 | 7296 | 40 | 7236 | 0.822368 |
| LGEE | train | 17352 | 0 | 17302 | 0.288151 |
| LGEE | val | 8784 | 0 | 8761 | 0.261840 |
| MISO | H1 | 8760 | 23 | 8627 | 1.518265 |
| MISO | H2 | 7296 | 38 | 7216 | 1.096491 |
| MISO | train | 17352 | 3 | 17230 | 0.703089 |
| MISO | val | 8784 | 24 | 8712 | 0.819672 |
| NEVP | H1 | 8760 | 17 | 8640 | 1.369863 |
| NEVP | H2 | 7295 | 34 | 7246 | 0.671693 |
| NEVP | train | 17352 | 0 | 17266 | 0.495620 |
| NEVP | val | 8784 | 0 | 8584 | 2.276867 |
| NYIS | H1 | 8760 | 2 | 8668 | 1.050228 |
| NYIS | H2 | 7295 | 30 | 7255 | 0.548321 |
| NYIS | train | 17352 | 0 | 17297 | 0.316966 |
| NYIS | val | 8784 | 3 | 8742 | 0.478142 |
| PACE | H1 | 8760 | 0 | 8673 | 0.993151 |
| PACE | H2 | 7295 | 24 | 7195 | 1.370802 |
| PACE | train | 17352 | 0 | 17259 | 0.535961 |
| PACE | val | 8784 | 0 | 8772 | 0.136612 |
| PJM | H1 | 8760 | 25 | 8623 | 1.563927 |
| PJM | H2 | 7295 | 46 | 7222 | 1.000685 |
| PJM | train | 17352 | 48 | 17228 | 0.714615 |
| PJM | val | 8784 | 47 | 8685 | 1.127049 |
| PSCO | H1 | 8760 | 1 | 8670 | 1.027397 |
| PSCO | H2 | 7295 | 25 | 7265 | 0.411241 |
| PSCO | train | 17352 | 34 | 17188 | 0.945136 |
| PSCO | val | 8784 | 1 | 8776 | 0.091075 |
| SOCO | H1 | 8760 | 0 | 8672 | 1.004566 |
| SOCO | H2 | 7295 | 27 | 7264 | 0.424949 |
| SOCO | train | 17352 | 0 | 17326 | 0.149839 |
| SOCO | val | 8784 | 0 | 8783 | 0.011384 |
| SRP | H1 | 8760 | 3 | 8667 | 1.061644 |
| SRP | H2 | 7296 | 24 | 7268 | 0.383772 |
| SRP | train | 17352 | 1 | 12907 | 25.616644 |
| SRP | val | 8784 | 48 | 8621 | 1.855647 |
| SWPP | H1 | 8760 | 0 | 8641 | 1.358447 |
| SWPP | H2 | 7295 | 48 | 6713 | 7.978067 |
| SWPP | train | 17352 | 0 | 17211 | 0.812586 |
| SWPP | val | 8784 | 1 | 8736 | 0.546448 |
| TVA | H1 | 8760 | 0 | 8672 | 1.004566 |
| TVA | H2 | 7295 | 27 | 7261 | 0.466073 |
| TVA | train | 17352 | 1 | 17208 | 0.829876 |
| TVA | val | 8784 | 0 | 8784 | 0.000000 |

[hrrr_coverage.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/data/hrrr_coverage.json>)

[observed_weather_coverage.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/data/observed_weather_coverage.json>)

[donor_budgets.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/cold_start/H2/donor_budgets.csv>)

[compute_and_metrics.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/cold_start/H2/compute_and_metrics.csv>)

[compute_summary.json](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/holdout/H2/cold_start/H2/compute_summary.json>)

### Donor training budgets

| family | banks | donor_rows_summed_over_banks | gradient_steps | model_payload_bytes | computed_pretraining_bytes | stored_fit_task_seconds |
| --- | --- | --- | --- | --- | --- | --- |
| fed | 180 | 124841250 | 13209237 | 24584.000000 | 1513391040 | 52494.061609 |
| pool | 180 | 124841250 | 4389768 | 12292.000000 | 0 | 17977.155676 |

Banks are distinct target/date/seed/family fits within the split. Rows summed over banks are repeated fitting inputs, not unique dataset rows. Stored concurrent task durations are not elapsed wall time, and shared cache fits must not be counted again across phases. Payload bytes are computed simulation traffic, not a measured network transfer.

## Literature screening and closest verified reports

Search counts retain blocked/unknown source counts rather than inventing them. The bounded review is not an exhaustive systematic search.

```json
{
  "query_log_rows": 53,
  "screening_records_after_version_deduplication": 744,
  "screening_decisions": {
    "candidate_pending_manual": 281,
    "exclude": 1,
    "included": 34,
    "pending_full_text": 1,
    "title_triage_not_prioritized": 427
  },
  "included_full_text_reports": 34,
  "included_study_families": 33,
  "energy_reports": 30,
  "methodological_seeds": 4,
  "backward_pre2017_timing_exceptions": 1,
  "verified_bibliography_entries": 43,
  "unverified_bibliography_entries": 0,
  "limitations": "OpenAlex fallback and explicit seeds; inaccessible databases and pending records prevent an exhaustive systematic-review or priority claim."
}
```

# Novelty matrix from verified full texts

Reviewed 2026-11-10 to 2026-11-11. This matrix compares the ten closest **accessible,
fully inspected** reports. It is not a claim that the search is exhaustive.
Tang et al. (2023), a required and potentially close seed, remains unresolved:
publisher metadata match, but the full text was inaccessible. Its detailed
protocol is UNKNOWN and does not support an absence or priority claim.

Here, **LA** means input/evaluation auditing, **BR** means an open forecasting
benchmark, **CS-cold-start** means limited-history or unseen-client prediction,
and **CS-breakdown** means comparisons that separate sharing, federation or
personalization. A checkmark means the general contribution already exists;
`partial` identifies a related component, not the entire SAFE-GRID protocol.
`not demonstrated` means not demonstrated in the inspected text, not proof that
the authors never addressed it elsewhere. PDF page numbers are one-based;
Fay uses journal page numbers.

| Verified report | LA | BR | CS-cold-start | CS-breakdown | Implication for SAFE-GRID |
|---|---|---|---|---|---|
| [Ristovska et al., 2026](https://doi.org/10.1016/j.egyai.2026.100815) | not demonstrated: no archived weather availability audit | partial: “Data and code are available”, p18 | partial: “Cold-start buildings are excluded”, p9 | partial: “federation gain” and “personalization gain”, Eq12, p16 | Building-level cold-start FTL and decomposition are direct precedents. Extend to operator-scale, forecast-time-valid inputs and paired BA harm analysis. |
| [BuildingsBench, Emami et al., 2023](https://proceedings.nips.cc/paper_files/paper/2023/file/3f17bf868966df01ca125e5bbc9ee24e-Paper-Datasets_and_Benchmarks.pdf) | not demonstrated: univariate/calendar protocol, no oracle factorial | ✓: “All datasets and code can be accessed”, p1 | partial: “6 months of data has been collected”, p8 | not demonstrated: no federation | A general load-transfer benchmark and strong LightGBM control already exist. The proposed benchmark distinction is real operators, input-timing evidence and the specified FL protocol. |
| [Fay and Ringwood, 2010](https://doi.org/10.1109/TPWRS.2009.2038704) | partial: “weather forecast error causes approximately 1% deterioration”, p1757 | not demonstrated | not demonstrated | not demonstrated | Triggers the specified decision rule: weather-inflation analysis must be framed as an extension at BA scale with FL arms. |
| [Widmer et al., 2023](https://doi.org/10.1016/j.egyai.2023.100253) | not demonstrated: no forecast/oracle timing factorial | partial: “publicly available set of smart meter readings”, p7 | partial: “inference only on new and unknown households”, p7 | partial: “differential comparison”, p10 | Paired comparison of local, centralized, federated and personalized methods precedes SAFE-GRID. Public input data alone are not a released executable benchmark. |
| [Taik and Cherkaoui, 2020](https://doi.org/10.1109/ICC40277.2020.9148937) | not demonstrated | not demonstrated | partial: “20 are left for further evaluation”, p4 | partial: “Personalization”, p3 | Excluded-household inference and local fine-tuning are established; BA onboarding and the target-history grid are extensions. |
| [Briggs et al., 2022](https://doi.org/10.1109/OAJPE.2022.3206220) | not demonstrated: historical weather, not a weather-oracle factorial | not demonstrated | not demonstrated: target clients participate in source training | partial: “treat FL or FL+HC as a pre-training task”, p8 | FL, clustering, local training and fine-tuning comparisons are established. Do not describe a general personalization decomposition as new. |
| [Barja-Martinez et al., 2025; online 2024](https://doi.org/10.1109/TIA.2024.3462668) | not demonstrated: weather release times unspecified | not demonstrated | partial: “historical data ranging from 0.5 to 6 months”, p7 | partial: “three learning frameworks”, p7 | Limited-history and local/global/personalized sensitivity analyses already exist. Their clients are not shown excluded from pretraining. |
| [Bose et al., 2024](https://arxiv.org/abs/2404.01517) | not demonstrated | partial: “NREL ComStock repository”, p1 | not demonstrated | partial: “only shared layer parameters are communicated”, p2 | Personalized layers, communication reduction and public building inputs precede SAFE-GRID; no operator onboarding is demonstrated. |
| [Moon et al., 2020](https://doi.org/10.3390/en13040886) | not demonstrated | not demonstrated | partial: “each building except the target building”, p1 | not demonstrated: no FL | Donor-excluded cold-start load transfer using strong tree methods is established, even with one day of target history. |
| [Hooshmand and Sharma, 2019](https://doi.org/10.1145/3307772.3328284) | not demonstrated | not demonstrated | partial: “four months worth of data”, p3 | not demonstrated: no FL | Pretraining, zero-shot inference, target fine-tuning and train-derived target scaling are established. |

The Ristovska decomposition uses a different mathematical construction from the
SAFE-GRID paired ratios; the general idea of separating these contributions is
already present. Neither a new name nor a change from differences to ratios
justifies a new general decomposition claim.

The benchmark contribution remains proposed until the later release tasks,
standalone scoring reproduction, licence approval and DOI reservation are done.
Current development-only outputs do not establish that release claim.


Logged dated queries and hit counts: [query_log.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/query_log.csv>)

Screening decisions: [screening_log.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/screening_log.csv>)

Full-text extraction: [extraction.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/extraction.csv>)

Allowed claim sentences and limits: [claims_final.md](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/lit_review/claims_final.md>)

## Interpretation limits and author actions

The comparator EIA forecast can use later information. Observed weather and DF-in cells are timing diagnostics. Effects compare separately validation-tuned pipelines on common rows, not a randomized intervention. BA bootstrap does not eliminate regional dependence. Forecast archive LastModified is not an ingestion SLA; actual historical demand vintages are unavailable. Donor budgets differ, and the hybrid control must be considered before attributing gains specifically to federation.

No formal privacy guarantee, measured network/economic benefit, novel optimizer, unconditional priority claim or general state-of-the-art claim is supported. Computed model payloads are not metered network traffic. Cached donor fit times must be deduplicated by model/input identity before summing across phases.

Full-history validation-selected training steps and budgets: [training_budgets.csv](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/leakage/tables/training_budgets.csv>)

The original three-dataset CNN/GRU manuscript is a different experiment. Its Table 4/5 run provenance and Random Forest SHAP attribution remain author queries; these hourly experiments cannot authenticate those reported values.

Final authors/order/affiliations, venue, benchmark name, source-licence sign-off, Zenodo account/DOI reservation and repository-owner public-release consent remain author actions. No push, public upload or publication is implied.

## Local commits since preregistration draft

```text
d8fe990444a3a4317a5af043c71b6b5484291b58 Specify approved decision thresholds and expose original secondary results

paper/paper_b_template.md
scripts/build_completed_study_report.py
2d0a478dac7215cd40b0331012d7c9f970d1eaa1 Deliver completed Paper B draft and verified private benchmark acceptance

reports/benchmark_full/README.md
reports/benchmark_full/acceptance.json
reports/benchmark_full/determinism.json
reports/benchmark_full/environment.json
reports/benchmark_full/reproduction.json
reports/benchmark_full/size_and_archive.json
reports/completed_b_20261111_v1/PAPER_B.md
reports/completed_b_20261111_v1/STATUS.md
reports/completed_b_20261111_v1/SUMMARY.md
reports/completed_b_20261111_v1/figures/cold_start_gain_and_harm.pdf
reports/completed_b_20261111_v1/figures/cold_start_gain_and_harm.png
reports/completed_b_20261111_v1/figures/fixed_pooled_hybrid_control.pdf
reports/completed_b_20261111_v1/figures/fixed_pooled_hybrid_control.png
reports/completed_b_20261111_v1/figures/leakage_ladder.pdf
reports/completed_b_20261111_v1/figures/leakage_ladder.png
reports/completed_b_20261111_v1/figures/paired_ba_results.pdf
reports/completed_b_20261111_v1/figures/paired_ba_results.png
reports/completed_b_20261111_v1/figures/per_ba_ratio_vs_df.pdf
reports/completed_b_20261111_v1/figures/per_ba_ratio_vs_df.png
reports/completed_b_20261111_v1/figures/timing_effects.pdf
reports/completed_b_20261111_v1/figures/timing_effects.png
reports/completed_b_20261111_v2/PAPER_B.md
reports/completed_b_20261111_v2/SUMMARY.md
reports/completed_b_20261111_v2/figure_qa.json
reports/completed_b_20261111_v2/figures/cold_start_gain_and_harm.pdf
reports/completed_b_20261111_v2/figures/cold_start_gain_and_harm.png
reports/completed_b_20261111_v2/figures/fixed_pooled_hybrid_control.pdf
reports/completed_b_20261111_v2/figures/fixed_pooled_hybrid_control.png
reports/completed_b_20261111_v2/figures/leakage_ladder.pdf
reports/completed_b_20261111_v2/figures/leakage_ladder.png
reports/completed_b_20261111_v2/figures/paired_ba_results.pdf
reports/completed_b_20261111_v2/figures/paired_ba_results.png
reports/completed_b_20261111_v2/figures/per_ba_ratio_vs_df.pdf
reports/completed_b_20261111_v2/figures/per_ba_ratio_vs_df.png
reports/completed_b_20261111_v2/figures/timing_effects.pdf
reports/completed_b_20261111_v2/figures/timing_effects.png
reports/holdout_preparation/pytest_final.txt
41e84ebad530d545e4c012dd5525ca5db7cc2009 Reproduce the preserved original fixed-arm secondary criteria

benchmark/scorer/safegrid_bench/analysis.py
9a891b5e49c9fe6738ca29d2774384f716a90726 Report completed timing audit and both hybrid-control holdouts

benchmark/release_docs/DATASHEET.md
paper/README.md
paper/paper_b_template.md
scripts/build_completed_study_report.py
scripts/export_benchmark.py
be873442661495dfdc861d9f45dc8286c3378ac6 Run standalone benchmark reproduction in bounded CPU worker pools

benchmark/scorer/README.md
benchmark/scorer/pyproject.toml
benchmark/scorer/safegrid_bench/reproduce.py
fc428636e34d6281f8e6861225728e0a22853660 Record verified 2026 robustness and real-weather coverage evidence

reports/holdout_b/H2/MANIFEST.json
reports/holdout_b/H2/cold_start/H2/compute_and_metrics.csv
reports/holdout_b/H2/cold_start/H2/compute_summary.json
reports/holdout_b/H2/cold_start/H2/decomposition.csv
reports/holdout_b/H2/cold_start/H2/donor_budgets.csv
reports/holdout_b/H2/cold_start/H2/hybrid_control_per_ba.csv
reports/holdout_b/H2/cold_start/H2/hybrid_control_per_fold.csv
reports/holdout_b/H2/cold_start/H2/hybrid_control_summary.csv
reports/holdout_b/H2/cold_start/H2/hypotheses.csv
reports/holdout_b/H2/cold_start/H2/per_ba.csv
reports/holdout_b/H2/cold_start/H2/per_ba_ratios.csv
reports/holdout_b/H2/cold_start/H2/v4_original_secondary.csv
reports/holdout_b/H2/completion.json
reports/holdout_b/H2/data/calendar_receipt.json
reports/holdout_b/H2/data/hrrr_coverage.json
reports/holdout_b/H2/data/observed_weather_coverage.json
reports/holdout_b/H2/data/target_access.json
reports/holdout_b/H2/leakage/tables/claim_inflation.csv
reports/holdout_b/H2/leakage/tables/common_cohort_coverage.csv
reports/holdout_b/H2/leakage/tables/df_quality_counts.csv
reports/holdout_b/H2/leakage/tables/df_quality_days.csv
reports/holdout_b/H2/leakage/tables/effects.csv
reports/holdout_b/H2/leakage/tables/leakage_ladder.csv
reports/holdout_b/H2/leakage/tables/per_ba.csv
reports/holdout_b/H2/leakage/tables/per_ba_seed.csv
reports/holdout_b/H2/leakage/tables/primary_coverage_per_ba.csv
reports/holdout_b/H2/leakage/tables/primary_coverage_per_ba_seed.csv
reports/holdout_b/H2/leakage/tables/primary_shared_per_ba.csv
reports/holdout_b/H2/leakage/tables/primary_shared_per_ba_seed.csv
reports/holdout_b/H2/weather_station_coverage.csv
reports/holdout_b/README.md
5e256756aa7bad2ed042ec02e9a9adc454028d88 Record verified 2025 scoring and frozen cold-start findings

reports/holdout_b/H1/MANIFEST.json
reports/holdout_b/H1/cold_start/H1/compute_and_metrics.csv
reports/holdout_b/H1/cold_start/H1/compute_summary.json
reports/holdout_b/H1/cold_start/H1/decomposition.csv
reports/holdout_b/H1/cold_start/H1/donor_budgets.csv
reports/holdout_b/H1/cold_start/H1/hybrid_control_per_ba.csv
reports/holdout_b/H1/cold_start/H1/hybrid_control_per_fold.csv
reports/holdout_b/H1/cold_start/H1/hybrid_control_summary.csv
reports/holdout_b/H1/cold_start/H1/hypotheses.csv
reports/holdout_b/H1/cold_start/H1/per_ba.csv
reports/holdout_b/H1/cold_start/H1/per_ba_ratios.csv
reports/holdout_b/H1/cold_start/H1/v4_original_secondary.csv
reports/holdout_b/H1/completion.json
reports/holdout_b/H1/data/calendar_receipt.json
reports/holdout_b/H1/data/hrrr_coverage.json
reports/holdout_b/H1/data/observed_weather_coverage.json
reports/holdout_b/H1/data/target_access.json
reports/holdout_b/H1/leakage/tables/claim_inflation.csv
reports/holdout_b/H1/leakage/tables/common_cohort_coverage.csv
reports/holdout_b/H1/leakage/tables/df_quality_counts.csv
reports/holdout_b/H1/leakage/tables/df_quality_days.csv
reports/holdout_b/H1/leakage/tables/effects.csv
reports/holdout_b/H1/leakage/tables/leakage_ladder.csv
reports/holdout_b/H1/leakage/tables/per_ba.csv
reports/holdout_b/H1/leakage/tables/per_ba_seed.csv
reports/holdout_b/H1/leakage/tables/primary_coverage_per_ba.csv
reports/holdout_b/H1/leakage/tables/primary_coverage_per_ba_seed.csv
reports/holdout_b/H1/leakage/tables/primary_shared_per_ba.csv
reports/holdout_b/H1/leakage/tables/primary_shared_per_ba_seed.csv
reports/holdout_preparation/pytest_after_verifier.txt
688709e18f7f65f92e69e4e9f69e77761f6d3236 Verify joined forecast origins without duplicate key columns

scripts/verify_holdout.py
tests/test_holdout_verification.py
74bb668ddd82bdfc2826022a2f3092b7df49fde0 Record isolated scorer reproduction and 170-test validation evidence

reports/holdout_preparation/BENCHMARK_VALIDATION.md
reports/holdout_preparation/benchmark_determinism_validation.json
reports/holdout_preparation/benchmark_determinism_validation_v4.json
reports/holdout_preparation/benchmark_fresh_environment.json
reports/holdout_preparation/benchmark_fresh_environment_v4.json
reports/holdout_preparation/benchmark_size_validation.json
reports/holdout_preparation/benchmark_size_validation_v4.json
reports/holdout_preparation/benchmark_validation_reproduction_v4.json
reports/holdout_preparation/current_hardware.json
reports/holdout_preparation/pytest_benchmark_analysis.txt
reports/holdout_preparation/pytest_standalone_and_scheduler.txt
reports/holdout_preparation/results_integrity_after_benchmark.json
d594aac14b2e7f7702f0385dbf719c8b2a300c5e Prepare evidence-bound Paper B writing and audit original manuscript claims

benchmark/release_docs/DATASHEET.md
benchmark/scorer/README.md
paper/paper_b_template.md
reports/manuscript_review/outstanding_author_queries.md
reports/manuscript_review/reviewer_response_audit.md
scripts/build_completed_study_report.py
08b5222cb70b1ff44e0f696db3d2c33995394034 Treat scorer CSV round-trip differences as numerical ties

benchmark/scorer/README.md
benchmark/scorer/pyproject.toml
benchmark/scorer/safegrid_bench/scorer.py
tests/test_bench_scorer.py
c5e731484b62229a52d9107f5cd8eaf960261dd8 Overlap guarded H2 January donor fitting with weather downloads

scripts/pretrain_h2_from_completed_h1.py
tests/test_h2_past_pretraining.py
cd157ad92a2e77e7b77b3c5cbd9b7f2d0ed4a4cb Package verified benchmark exports with deterministic ZIP and size evidence

safegrid/benchmark/archive.py
scripts/package_benchmark.py
tests/test_benchmark_export.py
9a3ab79f9d6111d5d8d0b80583fca372cb4ba4bd Draft benchmark datasheet and source licence notices for author review

benchmark/release_docs/CITATION.cff
benchmark/release_docs/DATASHEET.md
benchmark/release_docs/LICENSES.md
benchmark/release_docs/README.md
da6bd8ab458996727a0d28ce60055e3bba28c6de Reproduce benchmark metrics and paired analyses without training code

benchmark/scorer/safegrid_bench/analysis.py
benchmark/scorer/safegrid_bench/registered.py
benchmark/scorer/safegrid_bench/reproduce.py
benchmark/scorer/safegrid_bench/statistics.py
scripts/export_benchmark.py
tests/test_bench_analysis.py
df3b14007d157dedfd2a0e6559ec1b490f75fdac Add deterministic benchmark export behind completed-holdout guards

reports/holdout_preparation/pytest_benchmark.txt
safegrid/benchmark/__init__.py
safegrid/benchmark/export.py
scripts/export_benchmark.py
tests/test_benchmark_export.py
ed5f4167de53cf6ecd4c05442c359ff5ea09f265 Add standalone benchmark scorer with strict coverage validation

benchmark/scorer/README.md
benchmark/scorer/pyproject.toml
benchmark/scorer/safegrid_bench/__init__.py
benchmark/scorer/safegrid_bench/cli.py
benchmark/scorer/safegrid_bench/scorer.py
tests/test_bench_scorer.py
5fb6d20e506def12c2ee81bc6bbc30bf112ac6c1 Verify registered analyses and repair modern NOAA observation decoding

docs/SCORING_WEATHER_FIX.md
reports/holdout_preparation/analysis_reproduction.json
reports/holdout_preparation/h1_data_evidence.json
reports/holdout_preparation/pytest_post_weather.txt
safegrid/data/scoring_weather.py
scripts/analyze_holdout.py
scripts/check_scoring_analysis_reproduction.py
scripts/prepare_scoring_data.py
scripts/pretrain_scoring_donors.py
scripts/verify_holdout.py
tests/fixtures/noaa/lcdv2_2025_prefix_transition.json
tests/test_holdout_verification.py
tests/test_scoring_weather.py
cb67249147de373df565e8ed4a8ddf44f5307998 Implement approved holdout scoring with frozen models and choices

docs/APPROVED_SCORING.md
reports/holdout_preparation/model_recovery.json
reports/holdout_preparation/pytest.txt
safegrid/data/scoring.py
safegrid/evaluation/frozen_models.py
safegrid/evaluation/registered_analysis.py
safegrid/federated/donor_identity.py
scripts/analyze_holdout.py
scripts/prepare_scoring_data.py
scripts/pretrain_scoring_donors.py
scripts/score_frozen_cold_start.py
scripts/score_frozen_full_history.py
tests/test_donor_identity.py
tests/test_frozen_models.py
tests/test_frozen_scoring.py
tests/test_registered_analysis.py
46c6047ce5b5ae3404cc51cf60d762164e193c01 Prepare approved scoring calendars and real weather behind holdout guard

scripts/prepare_scoring_data.py
tests/test_scoring_data.py
4f344a03cb77d08fc07bea4f17ff9a9dc4ddba5b Recover frozen validation models before sealed scoring

safegrid/evaluation/frozen_models.py
scripts/train_frozen_full_history.py
tests/test_frozen_models.py
133378b5314c91ede927099803731df988f1ce3c Record author approval of exact Paper B preregistration

configs/freeze_b.json
```

## Complete benchmark acceptance and remaining author actions

The standalone release check reproduced 225 baseline entries and 28 analysis tables, including the preserved original secondary criteria. All 1485 summary metrics match at six decimals; detailed checks use rtol=atol=1e-12. The fresh environment contains no research training packages.

Two exports have identical checksums for 633 files. The ZIP contains 634 files, is 887,819,059 bytes, and passed CRC verification. SHA-256: `a2cafa63843913b6db0421d6e0d9ee588093edcbad1fe98b02161c16454c8964`.

[Complete private acceptance record](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/benchmark_full/README.md>)

[Private benchmark ZIP](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/outputs/SAFE-GRID-DA20-private-candidate-v1.zip>)

All 34 pre-existing results files remain unchanged. No files were deleted, and no push, public upload or publication occurred. The approved preregistration hash is unchanged.

Zenodo is signed out in the inspected browser; draft DOI reservation is UNKNOWN pending authenticated access. Final authors, affiliations, venue, benchmark name, licence sign-off and repository-owner release consent remain pending.

[Original-manuscript author queries](<C:/Users/manoj/Desktop/Freevidya/SAFE-GRID/reports/manuscript_review/outstanding_author_queries.md>)

The original clean/track Word revisions remain incomplete: their experiments have unverified provenance and the configured renderer is unavailable. The documents skill requires a DOCX to be rendered and its page images inspected before delivery; no unrendered revision is presented as final. This Paper B draft is a separate study.
