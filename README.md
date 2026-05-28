# Biomedical Disease Prediction System
## Breast Cancer Diagnosis — Wisconsin Dataset

**Author:** Tejaswini Sengaonkar  
**Dataset:** Wisconsin Breast Cancer Dataset (UCI / sklearn built-in)  
**Goal:** Predict malignant vs benign tumour diagnosis from cell nucleus measurements

---

## Project Overview

This project builds an end-to-end ML pipeline for biomedical disease prediction:
- **EDA** — exploratory analysis of tumour features and correlations
- **Feature Engineering** — ratio features, interaction terms, risk flags
- **Model Training** — Logistic Regression, Random Forest, Gradient Boosting
- **Evaluation** — ROC curves, confusion matrix, cross-validation AUC
- **Export** — CSVs for Power BI dashboard

**Best model:** Logistic Regression — AUC 0.996, Accuracy 97%

---

## How to Run

### Requirements
```
pip install -r requirements.txt
```

### Run the analysis
```
python disease_prediction.py
```

Outputs: 3 PNG plots + 4 CSV files ready for Power BI.

---

## Power BI Dashboard Instructions

### Step 1 — Import Data
Open Power BI Desktop → **Get Data → Text/CSV**  
Import all 4 files:
- `patient_predictions.csv`
- `model_performance.csv`
- `feature_importance.csv`
- `risk_distribution.csv`

### Step 2 — Recommended Visuals

| Visual | Table | Fields |
|--------|-------|--------|
| **Card** — Total Patients | patient_predictions | COUNT(patient_id) |
| **Card** — Malignancy Rate | patient_predictions | % where actual_label = Malignant |
| **Card** — Model Accuracy | patient_predictions | AVG(correct) as % |
| **Donut Chart** — Diagnosis Split | patient_predictions | actual_label |
| **Bar Chart** — Risk Category Distribution | risk_distribution | risk_category, patient_count |
| **Stacked Bar** — Risk vs Malignancy % | risk_distribution | risk_category, malignant_pct |
| **Bar Chart** — Feature Importance | feature_importance | Feature, Importance (Top 10) |
| **Table** — Model Comparison | model_performance | Model, AUC, CV_AUC |
| **Scatter Plot** — Risk Score vs Correct | patient_predictions | malignancy_risk_score, correct |
| **Slicer** — Filter by risk_category | patient_predictions | risk_category |
| **Slicer** — Filter by actual_label | patient_predictions | actual_label |

### Step 3 — Key DAX Measures
```dax
Malignancy Rate = 
DIVIDE(
    COUNTROWS(FILTER(patient_predictions, patient_predictions[actual_label] = "Malignant")),
    COUNTROWS(patient_predictions)
) * 100

Model Accuracy = 
AVERAGE(patient_predictions[correct]) * 100

High Risk Patients = 
COUNTROWS(FILTER(patient_predictions, patient_predictions[risk_category] = "High Risk"))
```

### Step 4 — Suggested Layout
```
[KPI Cards Row]     Total Patients | Malignancy Rate | Model Accuracy | High Risk Count

[Row 2]             Donut: Diagnosis Split | Bar: Risk Category | Table: Model Performance

[Row 3]             Bar: Top Feature Importances | Scatter: Risk Score Distribution

[Slicers]           Risk Category | Actual Label
```

---

## Results Summary

| Model | Test AUC | CV AUC |
|-------|----------|--------|
| Logistic Regression | 0.996 | 0.995 |
| Random Forest | 0.994 | 0.991 |
| Gradient Boosting | 0.994 | 0.991 |

**Key findings:**
- Mean radius, mean perimeter, and mean concave points are the strongest predictors of malignancy
- High-risk patients (score > 0.66) have a 94%+ malignancy rate
- Engineered features (radius/texture ratio, high_risk_flag) improve model interpretability

---

## Dataset
Wisconsin Breast Cancer Dataset — 569 patients, 30 features derived from digitised images of fine needle aspirate (FNA) of breast masses. Features describe characteristics of cell nuclei: radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, fractal dimension.
