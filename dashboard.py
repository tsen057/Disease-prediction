"""
Biomedical Disease Prediction — Dashboard Visualisation
Author: Tejaswini Sengaonkar
Run: python dashboard.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
import warnings
warnings.filterwarnings('ignore')

# ── LOAD DATA ────────────────────────────────────────────────────────────────
df       = pd.read_csv('patient_predictions.csv')
model_df = pd.read_csv('model_performance.csv')
feat_df  = pd.read_csv('feature_importance.csv').head(10)
risk_df  = pd.read_csv('risk_distribution.csv')

# ── COLOURS ──────────────────────────────────────────────────────────────────
BLUE      = '#1B3A6B'
MIDBLUE   = '#2E75B6'
LIGHTBLUE = '#BDD7EE'
RED       = '#C0392B'
GREEN     = '#27AE60'
ORANGE    = '#E67E22'
GRAY      = '#7F8C8D'
LIGHTGRAY = '#ECF0F1'
WHITE     = '#FFFFFF'

# ── KPI VALUES ───────────────────────────────────────────────────────────────
total_patients  = len(df)
malignancy_rate = round(df['target'].mean() * 100, 1)
accuracy        = round(df['correct'].mean() * 100, 1)
high_risk_count = (df['risk_category'] == 'High Risk').sum()
best_auc        = model_df['AUC'].max()
best_model      = model_df.loc[model_df['AUC'].idxmax(), 'Model']

# ── FIGURE SETUP ─────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(20, 14), facecolor=LIGHTGRAY)
fig.suptitle('Biomedical Disease Prediction Dashboard\nBreast Cancer Diagnosis — Wisconsin Dataset',
             fontsize=18, fontweight='bold', color=BLUE, y=0.98)

gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.45, wspace=0.35,
                       left=0.04, right=0.97, top=0.91, bottom=0.05)

# ── KPI CARDS ────────────────────────────────────────────────────────────────
kpis = [
    (f"{total_patients}",        "Total Patients",   BLUE),
    (f"{malignancy_rate}%",      "Malignancy Rate",  RED),
    (f"{accuracy}%",             "Model Accuracy",   GREEN),
    (f"{high_risk_count}",       "High Risk Patients", ORANGE),
]

for i, (val, label, colour) in enumerate(kpis):
    ax = fig.add_subplot(gs[0, i])
    ax.set_facecolor(WHITE)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.axis('off')
    # coloured top bar
    ax.add_patch(FancyBboxPatch((0,0), 1, 1, boxstyle="round,pad=0.02",
                                facecolor=WHITE, edgecolor=colour, linewidth=3))
    ax.add_patch(plt.Rectangle((0, 0.82), 1, 0.18, color=colour, zorder=2))
    ax.text(0.5, 0.5, val, ha='center', va='center',
            fontsize=28, fontweight='bold', color=colour, zorder=3)
    ax.text(0.5, 0.18, label, ha='center', va='center',
            fontsize=11, color=GRAY, fontweight='bold')

# ── CHART 1: Diagnosis Distribution (Donut) ──────────────────────────────────
ax1 = fig.add_subplot(gs[1, 0])
counts = df['actual_label'].value_counts()
wedge_colors = [RED, MIDBLUE]
wedges, texts, autotexts = ax1.pie(
    counts.values, labels=counts.index, colors=wedge_colors,
    autopct='%1.1f%%', startangle=90,
    wedgeprops=dict(width=0.5, edgecolor='white', linewidth=2),
    textprops={'fontsize': 10}
)
for at in autotexts:
    at.set_fontsize(10); at.set_fontweight('bold'); at.set_color('white')
ax1.set_title('Diagnosis Distribution', fontweight='bold', color=BLUE, fontsize=12, pad=10)

# ── CHART 2: Risk Category Distribution ──────────────────────────────────────
ax2 = fig.add_subplot(gs[1, 1])
risk_order   = ['Low Risk', 'Medium Risk', 'High Risk']
risk_colors  = [GREEN, ORANGE, RED]
risk_counts  = df['risk_category'].value_counts().reindex(risk_order)
bars = ax2.bar(risk_order, risk_counts.values, color=risk_colors, edgecolor='white', linewidth=1.5)
ax2.set_facecolor(WHITE)
ax2.set_title('Patient Risk Categories', fontweight='bold', color=BLUE, fontsize=12)
ax2.set_ylabel('Number of Patients', color=GRAY)
ax2.tick_params(colors=GRAY)
ax2.spines[['top','right']].set_visible(False)
for bar, val in zip(bars, risk_counts.values):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
             str(val), ha='center', fontsize=11, fontweight='bold', color=BLUE)

# ── CHART 3: Malignancy % by Risk Category ───────────────────────────────────
ax3 = fig.add_subplot(gs[1, 2])
mal_pct = risk_df.set_index('risk_category').reindex(risk_order)['malignant_pct']
bars3 = ax3.bar(risk_order, mal_pct.values, color=risk_colors, edgecolor='white', linewidth=1.5)
ax3.set_facecolor(WHITE)
ax3.set_title('Malignancy % by Risk Category', fontweight='bold', color=BLUE, fontsize=12)
ax3.set_ylabel('Malignancy Rate (%)', color=GRAY)
ax3.set_ylim(0, 110)
ax3.tick_params(colors=GRAY)
ax3.spines[['top','right']].set_visible(False)
for bar, val in zip(bars3, mal_pct.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.5,
             f'{val:.1f}%', ha='center', fontsize=11, fontweight='bold', color=BLUE)

# ── CHART 4: Model Comparison ────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 3])
ax4.set_facecolor(WHITE)
ax4.spines[['top','right']].set_visible(False)
model_colors = [GREEN if m == best_model else MIDBLUE for m in model_df['Model']]
bars4 = ax4.barh(model_df['Model'], model_df['AUC'],
                 color=model_colors, edgecolor='white', linewidth=1.5)
ax4.set_xlim(0.97, 1.0)
ax4.set_title('Model AUC Comparison', fontweight='bold', color=BLUE, fontsize=12)
ax4.set_xlabel('AUC Score', color=GRAY)
ax4.tick_params(colors=GRAY)
for bar, val in zip(bars4, model_df['AUC']):
    ax4.text(bar.get_width() + 0.0002, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=10, fontweight='bold', color=BLUE)

# ── CHART 5: Feature Importance ──────────────────────────────────────────────
ax5 = fig.add_subplot(gs[2, :2])
ax5.set_facecolor(WHITE)
feat_sorted = feat_df.sort_values('Importance', ascending=True)
colors_feat = [MIDBLUE if i < 7 else BLUE for i in range(len(feat_sorted))]
bars5 = ax5.barh(feat_sorted['Feature'], feat_sorted['Importance'],
                 color=colors_feat, edgecolor='white', linewidth=1)
ax5.set_title('Top 10 Feature Importances (Random Forest)', fontweight='bold', color=BLUE, fontsize=12)
ax5.set_xlabel('Importance Score', color=GRAY)
ax5.tick_params(colors=GRAY)
ax5.spines[['top','right']].set_visible(False)
for bar, val in zip(bars5, feat_sorted['Importance']):
    ax5.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2,
             f'{val:.3f}', va='center', fontsize=9, color=BLUE)

# ── CHART 6: Risk Score Distribution ─────────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 2:])
ax6.set_facecolor(WHITE)
benign    = df[df['actual_label'] == 'Benign']['malignancy_risk_score']
malignant = df[df['actual_label'] == 'Malignant']['malignancy_risk_score']
ax6.hist(benign,    bins=25, alpha=0.7, color=MIDBLUE, label='Benign',    edgecolor='white')
ax6.hist(malignant, bins=25, alpha=0.7, color=RED,     label='Malignant', edgecolor='white')
ax6.axvline(0.33, color=ORANGE, linestyle='--', linewidth=1.5, label='Low/Med threshold')
ax6.axvline(0.66, color=RED,    linestyle='--', linewidth=1.5, label='Med/High threshold')
ax6.set_title('Malignancy Risk Score Distribution', fontweight='bold', color=BLUE, fontsize=12)
ax6.set_xlabel('Risk Score', color=GRAY)
ax6.set_ylabel('Patient Count', color=GRAY)
ax6.legend(fontsize=9)
ax6.tick_params(colors=GRAY)
ax6.spines[['top','right']].set_visible(False)

# ── FOOTER ───────────────────────────────────────────────────────────────────
fig.text(0.5, 0.01,
         f'Best Model: {best_model}  |  AUC: {best_auc:.3f}  |  '
         f'Dataset: Wisconsin Breast Cancer (UCI)  |  Author: Tejaswini Sengaonkar',
         ha='center', fontsize=9, color=GRAY, style='italic')

plt.savefig('04_dashboard.png', dpi=180, bbox_inches='tight', facecolor=LIGHTGRAY)
plt.close()
print("Dashboard saved: 04_dashboard.png")
