# CO2 Emission Prediction in Asia — ML & SHAP Analysis

> Graduation thesis project — Dokuz Eylül University, Department of Statistics (2026)

Predicting per capita CO2 emissions across 16 Asian countries (1990–2020) using 7 machine learning algorithms, SHAP interpretability analysis, and automated policy generation via Google Gemini LLM.

---

## Overview

**Dataset:** Annual panel data (n = 496) for 16 Asian countries from the World Bank Open Data Portal  
**Target:** Per capita CO2 emissions (tonnes/year)  
**Period:** 1990–2020 | Train: 1990–2015 | Test: 2016–2020  
**Countries:** Bangladesh, China, India, Indonesia, Iran, Iraq, Japan, South Korea, Malaysia, Nepal, Pakistan, Philippines, Saudi Arabia, Thailand, Turkey, Vietnam

---

## Methodology

### 1. Data preprocessing
- Missing feature values are imputed using training-period medians only; rows with a missing target are excluded.
- RobustScaler is fitted on the chronological training period only.
- Skewness analysis across all features.
- A quadratic GDP-versus-CO₂ curve is used as an exploratory EKC visualization; it is not currently added as a model feature.

### 2. Voting-Based Feature Selection
Three independent criteria voted on the top-K features:
- F-statistic (`f_regression`)
- Mutual information (`mutual_info_regression`)
- Random Forest importance scores

Features selected (≥2 votes): GDP per capita, urbanization rate, renewable energy share, forest cover, total population.

### 3. Cross-validation strategy
`GroupKFold (k=5)` on the pre-2016 training period — each fold holds out country groups. Hyperparameter/model selection uses cross-validation scores; the 2016–2020 test period is reserved for final evaluation.

### 4. Models compared

Seven regressors are evaluated: Linear Regression, Random Forest, XGBoost, LightGBM, CatBoost, SVR and MLP.

Model selection is based on the best GroupKFold cross-validation RMSE from the training period. The chronological 2016–2020 test set is used only for final reporting. The numerical benchmark from the earlier run is intentionally not presented as current: the pipeline has been corrected for preprocessing and test-set model-selection leakage and must be rerun to regenerate valid scores.

### 5. SHAP interpretability (CatBoost)
- Global feature importance ranking
- Effect direction analysis (beeswarm plot)
- Country-level SHAP comparison (stacked bar chart)

Key findings:
- Renewable energy share: strongest feature contribution to the selected model's predictions in the reported analysis.
- Urbanization rate & GDP per capita: prominent predictive features; SHAP describes model associations, not causal effects.
- The exploratory quadratic fit estimated an EKC turning point near $27,941 GDP per capita in the earlier run; this estimate must be rechecked after the reproducible pipeline rerun.

### 6. LLM policy generation
Google Gemini (`gemini-2.5-flash`) automatically generated 3-point country-specific policy recommendations based on each country's top SHAP drivers.


---

## Results summary

- Final test metrics will be regenerated after the leakage corrections; previous benchmark values have been withdrawn pending that rerun.
- SHAP values are interpreted as predictive associations, not causal policy effects.
- Country-level differences should be considered when translating model patterns into policy hypotheses.


---

## Tech stack

`Python` `Pandas` `NumPy` `Scikit-learn` `XGBoost` `LightGBM` `CatBoost` `SHAP` `Streamlit` `Google Gemini API`

---

Supervisor: Prof. Selma Gürler — Dokuz Eylül University, Faculty of Science
