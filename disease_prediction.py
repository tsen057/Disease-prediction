"""
Biomedical Disease Prediction System - Breast Cancer Diagnosis
Author: Tejaswini Sengaonkar
Dataset: Wisconsin Breast Cancer Dataset (built-in sklearn)
Goal: Predict malignant vs benign tumour from cell nucleus measurements
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, ConfusionMatrixDisplay
)
import warnings
warnings.filterwarnings('ignore')

# ── 1. LOAD DATA ─────────────────────────────────────────────────────────────
print("=" * 60)
print("BIOMEDICAL DISEASE PREDICTION SYSTEM")
print("Breast Cancer Diagnosis — Wisconsin Dataset")
print("=" * 60)

print("\n[1/6] Loading dataset...")
data = load_breast_cancer(as_frame=True)
df = data.frame.copy()
# target: 0 = malignant, 1 = benign — flip for clarity
df['target'] = 1 - df['target']  # 1 = malignant, 0 = benign
print(f"   Dataset shape: {df.shape}")
print(f"   Target: 1=Malignant, 0=Benign")
print(f"   Distribution:\n{df['target'].value_counts().rename({1:'Malignant', 0:'Benign'}).to_string()}")

# ── 2. EXPLORATORY DATA ANALYSIS ─────────────────────────────────────────────
print("\n[2/6] Exploratory data analysis...")

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# Target distribution
counts = df['target'].value_counts().rename({1:'Malignant', 0:'Benign'})
counts.plot(kind='bar', ax=axes[0], color=['#F44336','#2196F3'], edgecolor='black')
axes[0].set_title('Diagnosis Distribution', fontweight='bold', fontsize=12)
axes[0].set_xlabel('Diagnosis')
axes[0].set_ylabel('Count')
axes[0].tick_params(axis='x', rotation=0)
for p in axes[0].patches:
    axes[0].annotate(str(int(p.get_height())),
                     (p.get_x() + p.get_width()/2, p.get_height() + 1), ha='center')

# Mean radius by diagnosis
df['diagnosis'] = df['target'].map({1: 'Malignant', 0: 'Benign'})
df.boxplot(column='mean radius', by='diagnosis', ax=axes[1],
           boxprops=dict(color='#1B3A6B'),
           medianprops=dict(color='red', linewidth=2))
axes[1].set_title('Mean Radius by Diagnosis', fontweight='bold', fontsize=12)
axes[1].set_xlabel('Diagnosis')
axes[1].set_ylabel('Mean Radius')
plt.sca(axes[1])
plt.title('Mean Radius by Diagnosis')

# Correlation of top features with target
top_corr = df.drop('diagnosis', axis=1).corr()['target'].abs().sort_values(ascending=False)[1:11]
top_corr.plot(kind='barh', ax=axes[2], color='#2E75B6', edgecolor='black')
axes[2].set_title('Top 10 Features Correlated\nwith Malignancy', fontweight='bold', fontsize=12)
axes[2].set_xlabel('Absolute Correlation')
axes[2].invert_yaxis()

plt.suptitle('')
plt.tight_layout()
plt.savefig('01_eda_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 01_eda_overview.png")

# Correlation heatmap — mean features only
mean_cols = [c for c in df.columns if c.startswith('mean')] + ['target']
plt.figure(figsize=(12, 8))
sns.heatmap(df[mean_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm',
            center=0, linewidths=0.5, annot_kws={'size': 8})
plt.title('Feature Correlation Heatmap (Mean Features)', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig('02_correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 02_correlation_heatmap.png")

# ── 3. FEATURE ENGINEERING ───────────────────────────────────────────────────
print("\n[3/6] Feature engineering...")
df.drop('diagnosis', axis=1, inplace=True)
X = df.drop('target', axis=1)
y = df['target']

# Ratio features
X['radius_texture_ratio'] = X['mean radius'] / (X['mean texture'] + 1e-6)
X['area_smoothness_interaction'] = X['mean area'] * X['mean smoothness']
X['compactness_concavity_ratio'] = X['mean compactness'] / (X['mean concavity'] + 1e-6)

# Risk flag: large radius + high concavity
X['high_risk_flag'] = ((X['mean radius'] > X['mean radius'].quantile(0.75)) &
                        (X['mean concavity'] > X['mean concavity'].quantile(0.75))).astype(int)

print(f"   Features after engineering: {X.shape[1]}")

# ── 4. MODEL TRAINING ────────────────────────────────────────────────────────
print("\n[4/6] Training models...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=150, random_state=42),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=150, random_state=42)
}

results = {}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred  = model.predict(X_test_s)
    y_proba = model.predict_proba(X_test_s)[:, 1]
    cv      = cross_val_score(model, X_train_s, y_train, cv=5, scoring='roc_auc')
    auc     = roc_auc_score(y_test, y_proba)
    results[name] = dict(model=model, y_pred=y_pred, y_proba=y_proba,
                         auc=auc, cv_auc=cv.mean(), cv_std=cv.std())
    print(f"   {name}: AUC={auc:.3f} | CV AUC={cv.mean():.3f} ± {cv.std():.3f}")

best_name = max(results, key=lambda k: results[k]['auc'])
best = results[best_name]
print(f"\n   Best model: {best_name} (AUC={best['auc']:.3f})")
print("\n   Classification Report:")
print(classification_report(y_test, best['y_pred'],
                             target_names=['Benign','Malignant']))

# ── 5. EVALUATION PLOTS ──────────────────────────────────────────────────────
print("\n[5/6] Generating evaluation plots...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ROC curves
for name, res in results.items():
    fpr, tpr, _ = roc_curve(y_test, res['y_proba'])
    axes[0].plot(fpr, tpr, lw=2, label=f"{name} (AUC={res['auc']:.2f})")
axes[0].plot([0,1],[0,1],'k--', lw=1)
axes[0].set_title('ROC Curves — Model Comparison', fontweight='bold')
axes[0].set_xlabel('False Positive Rate')
axes[0].set_ylabel('True Positive Rate (Sensitivity)')
axes[0].legend(fontsize=9)
axes[0].fill_between(*roc_curve(y_test, best['y_proba'])[:2], alpha=0.1)

# Confusion matrix
cm = confusion_matrix(y_test, best['y_pred'])
ConfusionMatrixDisplay(cm, display_labels=['Benign','Malignant']).plot(
    ax=axes[1], colorbar=False, cmap='Blues')
axes[1].set_title(f'Confusion Matrix\n{best_name}', fontweight='bold')

# Feature importance
rf = results['Random Forest']['model']
feat_imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values().tail(12)
feat_imp.plot(kind='barh', ax=axes[2], color='#1B3A6B', edgecolor='black')
axes[2].set_title('Top 12 Feature Importances\n(Random Forest)', fontweight='bold')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('03_model_evaluation.png', dpi=150, bbox_inches='tight')
plt.close()
print("   Saved: 03_model_evaluation.png")

# ── 6. EXPORT FOR POWER BI ──────────────────────────────────────────────────
print("\n[6/6] Exporting CSVs for Power BI dashboard...")

# A) Patient-level predictions
rf_model = results['Random Forest']['model']
X_all_s = scaler.transform(X)
df_export = df.copy()
df_export['predicted'] = rf_model.predict(X_all_s)
df_export['malignancy_risk_score'] = rf_model.predict_proba(X_all_s)[:, 1].round(3)
df_export['risk_category'] = pd.cut(
    df_export['malignancy_risk_score'],
    bins=[0, 0.33, 0.66, 1.01],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)
df_export['actual_label'] = df_export['target'].map({1:'Malignant', 0:'Benign'})
df_export['predicted_label'] = df_export['predicted'].map({1:'Malignant', 0:'Benign'})
df_export['correct'] = (df_export['target'] == df_export['predicted']).astype(int)
df_export.to_csv('patient_predictions.csv', index=True, index_label='patient_id')
print("   Saved: patient_predictions.csv")

# B) Model performance
pd.DataFrame([
    {'Model': n, 'AUC': round(r['auc'],3),
     'CV_AUC': round(r['cv_auc'],3), 'CV_STD': round(r['cv_std'],3)}
    for n, r in results.items()
]).to_csv('model_performance.csv', index=False)
print("   Saved: model_performance.csv")

# C) Feature importance
pd.DataFrame({
    'Feature': X.columns,
    'Importance': rf_model.feature_importances_
}).sort_values('Importance', ascending=False).to_csv('feature_importance.csv', index=False)
print("   Saved: feature_importance.csv")

# D) Risk distribution summary
risk_dist = df_export.groupby('risk_category', observed=True).agg(
    patient_count=('malignancy_risk_score', 'count'),
    avg_risk_score=('malignancy_risk_score', 'mean'),
    malignant_count=('target', 'sum')
).reset_index()
risk_dist['malignant_pct'] = (risk_dist['malignant_count'] / risk_dist['patient_count'] * 100).round(1)
risk_dist.to_csv('risk_distribution.csv', index=False)
print("   Saved: risk_distribution.csv")

print("\n" + "=" * 60)
print("ALL DONE. Output files:")
print("  Plots:  01_eda_overview.png")
print("          02_correlation_heatmap.png")
print("          03_model_evaluation.png")
print("  CSVs:   patient_predictions.csv")
print("          model_performance.csv")
print("          feature_importance.csv")
print("          risk_distribution.csv")
print("\nImport all 4 CSVs into Power BI.")
print("See README.md for Power BI dashboard instructions.")
print("=" * 60)
