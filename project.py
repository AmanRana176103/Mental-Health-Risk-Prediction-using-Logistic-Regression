# ============================================================
# MENTAL HEALTH RISK PREDICTION
# STEP 1: FULL EDA  →  STEP 2: LOGISTIC REGRESSION + CHARTS
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, r2_score
)

palette    = ["#4CAF50", "#FFC107", "#F44336"]
risk_map   = {0: "Low", 1: "Medium", 2: "High"}
risk_order = ['Low', 'Medium', 'High']

# ╔══════════════════════════════════════════════════════════╗
# ║               STEP 1 — EXPLORATORY DATA ANALYSIS        ║
# ╚══════════════════════════════════════════════════════════╝

df = pd.read_csv("mental_health_risk_dataset.csv")
df['risk_label'] = df['mental_health_risk'].map(risk_map)

print("=" * 60)
print("         STEP 1 — EXPLORATORY DATA ANALYSIS (EDA)")
print("=" * 60)

# ── EDA 1: Basic Dataset Info ─────────────────────────────
print("\n📋 BASIC DATASET INFO")
print(f"   Rows        : {df.shape[0]:,}")
print(f"   Columns     : {df.shape[1]}")
print(f"   Num Features: {df.select_dtypes(include=['int64','float64']).shape[1]}")
print(f"   Cat Features: {df.select_dtypes(include=['object','str']).shape[1]}")
print()
print(df.info())

# ── EDA 2: Missing Values ────────────────────────────────
print("\n\n🔍 MISSING VALUES")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.any() else "   ✅ No missing values found!")

# ── EDA 3: Duplicate Rows ────────────────────────────────
dupes = df.duplicated().sum()
print(f"\n🔁 DUPLICATE ROWS: {dupes}")
print("   ✅ No duplicates!" if dupes == 0 else f"   ⚠️  {dupes} duplicates found!")

# ── EDA 4: Statistical Summary ───────────────────────────
print("\n📊 STATISTICAL SUMMARY (Numerical Columns)")
print(df.describe().round(2).to_string())

# ── EDA 5: Skewness ──────────────────────────────────────
print("\n📐 SKEWNESS OF NUMERICAL COLUMNS")
skew = df.select_dtypes(include=['int64','float64']).skew().sort_values(ascending=False)
for col, val in skew.items():
    flag = "⚠️  Highly Skewed" if abs(val) > 1 else ("~  Moderate" if abs(val) > 0.5 else "✅ Normal")
    print(f"   {col:<40} {val:>7.3f}  {flag}")

# ── EDA 6: Categorical Value Counts ─────────────────────
print("\n🗂️  CATEGORICAL COLUMN VALUE COUNTS")
cat_cols = df.select_dtypes(include=['object','str']).columns
for col in cat_cols:
    print(f"\n   [{col}]")
    for val, cnt in df[col].value_counts().items():
        print(f"      {val:<25} {cnt:>6,}  ({cnt/len(df)*100:.1f}%)")

# ── EDA 7: Target Distribution ───────────────────────────
print("\n🎯 TARGET — mental_health_risk")
for k, v in df['mental_health_risk'].value_counts().sort_index().items():
    print(f"   {risk_map[k]:8s} ({k}): {v:>6,}  ({v/len(df)*100:.1f}%)")

# ── EDA 8: Outlier Detection (IQR) ──────────────────────
print("\n📦 OUTLIER DETECTION (IQR Method)")
num_cols = df.select_dtypes(include=['int64','float64']).columns.drop('mental_health_risk')
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    outliers = ((df[col] < Q1 - 1.5*IQR) | (df[col] > Q3 + 1.5*IQR)).sum()
    if outliers > 0:
        print(f"   ⚠️  {col:<40} {outliers:>5,} outliers")
    else:
        print(f"   ✅ {col:<40}     0 outliers")

# ── EDA 9: Correlation with Target ──────────────────────
print("\n📈 CORRELATION WITH TARGET (mental_health_risk)")
corr_target = df.select_dtypes(include=['int64','float64']).corr()['mental_health_risk'].drop('mental_health_risk').sort_values(ascending=False)
for col, val in corr_target.items():
    bar = "█" * int(abs(val) * 30)
    print(f"   {col:<40} {val:>6.3f}  {bar}")

print("\n✅ EDA COMPLETE — Starting Visualizations...\n")

# ══════════════════════════════════════════════════════════
# EDA CHART 1 — Dataset Shape Overview
# ══════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("EDA — Dataset Overview", fontsize=15, fontweight='bold')

# Missing values
axes[0].bar(['Present', 'Missing'],
            [df.shape[0]*df.shape[1] - df.isnull().sum().sum(), df.isnull().sum().sum()],
            color=['#4CAF50','#F44336'], edgecolor='white')
axes[0].set_title("Missing vs Present Values", fontweight='bold')
axes[0].set_ylabel("Count")
axes[0].spines[['top','right']].set_visible(False)

# Feature types
axes[1].pie([len(num_cols), len(cat_cols)],
            labels=['Numerical', 'Categorical'],
            autopct='%1.0f%%', colors=['#2196F3','#FF9800'],
            startangle=90, textprops={'fontsize':12})
axes[1].set_title("Feature Types", fontweight='bold')

# Target distribution
counts = df['mental_health_risk'].value_counts().sort_index()
bars = axes[2].bar(['Low','Medium','High'], counts.values, color=palette, edgecolor='white')
for bar, val in zip(bars, counts.values):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+100,
                 f'{val:,}', ha='center', fontweight='bold', fontsize=10)
axes[2].set_title("Target Class Distribution", fontweight='bold')
axes[2].set_ylabel("Count")
axes[2].spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("eda1_dataset_overview.png", dpi=150)
plt.show()
print("EDA Chart 1 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 2 — Statistical Summary (Box Plots)
# ══════════════════════════════════════════════════════════
score_cols = ['anxiety_score','depression_score','stress_level',
              'work_stress_level','financial_stress_level','social_support_score']

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("EDA — Distribution of Key Score Columns (Box Plots)", fontsize=14, fontweight='bold')

for ax, col in zip(axes.flatten(), score_cols):
    bp = ax.boxplot(df[col].dropna(), patch_artist=True, widths=0.5)
    bp['boxes'][0].set_facecolor('#2196F3')
    bp['boxes'][0].set_alpha(0.7)
    ax.set_title(col.replace('_',' ').title(), fontweight='bold')
    ax.set_ylabel("Value")
    ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("eda2_boxplots_scores.png", dpi=150)
plt.show()
print("EDA Chart 2 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 3 — Histograms (All Numerical Columns)
# ══════════════════════════════════════════════════════════
hist_cols = ['age','sleep_hours','physical_activity_hours_per_week',
             'screen_time_hours_per_day','working_hours_per_week','mood_swings_frequency']

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
fig.suptitle("EDA — Distribution of Lifestyle & Demographic Features", fontsize=14, fontweight='bold')

for ax, col in zip(axes.flatten(), hist_cols):
    ax.hist(df[col], bins=30, color='#9C27B0', alpha=0.8, edgecolor='white')
    ax.set_title(col.replace('_',' ').title(), fontweight='bold')
    ax.set_xlabel("Value")
    ax.set_ylabel("Count")
    ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("eda3_histograms.png", dpi=150)
plt.show()
print("EDA Chart 3 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 4 — Skewness Bar Chart
# ══════════════════════════════════════════════════════════
skew_vals = df.select_dtypes(include=['int64','float64']).skew().drop('mental_health_risk').sort_values()
skew_colors = ['#F44336' if abs(v) > 0.5 else '#4CAF50' for v in skew_vals]

fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(skew_vals.index, skew_vals.values, color=skew_colors, edgecolor='white')
ax.axvline(0, color='black', linewidth=1)
ax.axvline(0.5,  color='orange', linewidth=1, linestyle='--', label='Moderate Skew (±0.5)')
ax.axvline(-0.5, color='orange', linewidth=1, linestyle='--')
ax.set_title("EDA — Skewness of All Numerical Features\n(Red = Skewed, Green = Normal)", fontsize=13, fontweight='bold')
ax.set_xlabel("Skewness Value")
ax.legend(fontsize=10)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("eda4_skewness.png", dpi=150)
plt.show()
print("EDA Chart 4 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 5 — Correlation Heatmap
# ══════════════════════════════════════════════════════════
corr = df.select_dtypes(include=['int64','float64']).corr()

fig, ax = plt.subplots(figsize=(14, 11))
im = ax.imshow(corr, cmap='coolwarm', vmin=-1, vmax=1)
plt.colorbar(im, ax=ax)
ax.set_xticks(range(len(corr.columns)))
ax.set_yticks(range(len(corr.columns)))
ax.set_xticklabels(corr.columns, rotation=45, ha='right', fontsize=7)
ax.set_yticklabels(corr.columns, fontsize=7)
for i in range(len(corr)):
    for j in range(len(corr)):
        val = corr.iloc[i, j]
        ax.text(j, i, f'{val:.2f}', ha='center', va='center',
                fontsize=5, color='black' if abs(val) < 0.7 else 'white')
ax.set_title("EDA — Full Correlation Heatmap", fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig("eda5_correlation_heatmap.png", dpi=150)
plt.show()
print("EDA Chart 5 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 6 — Correlation with Target (Bar)
# ══════════════════════════════════════════════════════════
corr_t = df.select_dtypes(include=['int64','float64']).corr()['mental_health_risk'].drop('mental_health_risk').sort_values()
bar_colors = ['#F44336' if v > 0 else '#2196F3' for v in corr_t]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(corr_t.index, corr_t.values, color=bar_colors, edgecolor='white')
ax.axvline(0, color='black', linewidth=1)
ax.set_title("EDA — Which Features Correlate Most with Mental Health Risk?\n(Red = Positive, Blue = Negative)", fontsize=13, fontweight='bold')
ax.set_xlabel("Correlation with Target")
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("eda6_target_correlation.png", dpi=150)
plt.show()
print("EDA Chart 6 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 7 — Categorical Column Counts
# ══════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("EDA — Categorical Feature Distributions", fontsize=14, fontweight='bold')

for ax, col in zip(axes.flatten(), cat_cols):
    vc = df[col].value_counts()
    bars = ax.bar(vc.index, vc.values, color='#FF9800', edgecolor='white')
    for bar, val in zip(bars, vc.values):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+30,
                f'{val:,}', ha='center', fontsize=9, fontweight='bold')
    ax.set_title(col.replace('_',' ').title(), fontweight='bold')
    ax.set_ylabel("Count")
    ax.set_xticklabels(vc.index, rotation=15, ha='right')
    ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("eda7_categorical_counts.png", dpi=150)
plt.show()
print("EDA Chart 7 saved")

# ══════════════════════════════════════════════════════════
# EDA CHART 8 — Outlier Count per Column
# ══════════════════════════════════════════════════════════
outlier_counts = {}
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    outlier_counts[col] = ((df[col] < Q1-1.5*IQR) | (df[col] > Q3+1.5*IQR)).sum()

outlier_series = pd.Series(outlier_counts).sort_values(ascending=True)
bar_colors_out = ['#F44336' if v > 0 else '#4CAF50' for v in outlier_series.values]

fig, ax = plt.subplots(figsize=(10, 7))
ax.barh(outlier_series.index, outlier_series.values, color=bar_colors_out, edgecolor='white')
ax.set_title("EDA — Outlier Count per Feature (IQR Method)\n(Red = Has Outliers, Green = Clean)", fontsize=13, fontweight='bold')
ax.set_xlabel("Number of Outliers")
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("eda8_outliers.png", dpi=150)
plt.show()
print("EDA Chart 8 saved")

print("\n✅ ALL 8 EDA CHARTS DONE")
print("=" * 60)
print("         STEP 2 — MODEL BUILDING (LOGISTIC REGRESSION)")
print("=" * 60)

# ╔══════════════════════════════════════════════════════════╗
# ║           STEP 2 — LOGISTIC REGRESSION + CHARTS         ║
# ╚══════════════════════════════════════════════════════════╝

# ── Encoding ─────────────────────────────────────────────
df_encoded = df.copy()
for col in df_encoded.select_dtypes(include=['object','str']).columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

X = df_encoded.drop(['mental_health_risk','risk_label'], axis=1)
y = df_encoded['mental_health_risk']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler         = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

lr = LogisticRegression(max_iter=2000, random_state=42)
lr.fit(X_train_scaled, y_train)
lr_pred = lr.predict(X_test_scaled)
lr_acc  = accuracy_score(y_test, lr_pred)
lr_r2   = r2_score(y_test, lr_pred)
print(f"\n✅ Model Trained | Accuracy: {lr_acc*100:.2f}% | R2: {lr_r2:.4f}\n")

# ── Model Chart 1 — Risk Distribution Bar ────────────────
counts = df['mental_health_risk'].value_counts().sort_index()
labels = ['Low Risk','Medium Risk','High Risk']

fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(labels, counts.values, color=palette, width=0.5, edgecolor='white')
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+150,
            f'{val:,}\n({val/len(df)*100:.1f}%)', ha='center', fontsize=11, fontweight='bold')
ax.set_title("How Many People in Each Risk Group?", fontsize=14, fontweight='bold')
ax.set_ylabel("Number of People")
ax.set_ylim(0, max(counts.values)*1.2)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model1_risk_distribution.png", dpi=150)
plt.show()

# ── Model Chart 2 — Stress Anxiety Depression by Risk ────
group_avg = df.groupby('risk_label')[['stress_level','anxiety_score','depression_score']].mean().loc[risk_order]
x = np.arange(3); width = 0.25

fig, ax = plt.subplots(figsize=(9, 6))
ax.bar(x-width, group_avg['stress_level'],     width, label='Stress',     color='#FF5722', alpha=0.9)
ax.bar(x,       group_avg['anxiety_score'],    width, label='Anxiety',    color='#9C27B0', alpha=0.9)
ax.bar(x+width, group_avg['depression_score'], width, label='Depression', color='#2196F3', alpha=0.9)
ax.set_xticks(x)
ax.set_xticklabels(['Low Risk','Medium Risk','High Risk'], fontsize=12)
ax.set_ylabel("Average Score")
ax.set_title("Stress, Anxiety & Depression by Risk Level", fontsize=14, fontweight='bold')
ax.legend(fontsize=11)
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model2_stress_anxiety_depression.png", dpi=150)
plt.show()

# ── Model Chart 3 — Sleep Box Plot ───────────────────────
fig, ax = plt.subplots(figsize=(8, 5))
bp = ax.boxplot([df[df['risk_label']==r]['sleep_hours'].values for r in risk_order],
                patch_artist=True, labels=['Low Risk','Medium Risk','High Risk'], widths=0.4)
for patch, color in zip(bp['boxes'], palette):
    patch.set_facecolor(color); patch.set_alpha(0.8)
ax.set_ylabel("Sleep Hours per Night")
ax.set_title("Do High-Risk People Sleep Less?", fontsize=14, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model3_sleep_boxplot.png", dpi=150)
plt.show()

# ── Model Chart 4 — Gender vs Risk ───────────────────────
gender_risk = df.groupby(['gender','risk_label']).size().unstack(fill_value=0)[risk_order]
fig, ax = plt.subplots(figsize=(8, 5))
gender_risk.plot(kind='bar', ax=ax, color=palette, edgecolor='white')
ax.set_title("Risk Level by Gender", fontsize=14, fontweight='bold')
ax.set_ylabel("Number of People")
ax.set_xticklabels(gender_risk.index, rotation=0, fontsize=12)
ax.legend(title='Risk Level')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model4_gender_vs_risk.png", dpi=150)
plt.show()

# ── Model Chart 5 — Education vs Risk ────────────────────
edu_pct = df.groupby(['education_level','risk_label']).size().unstack(fill_value=0)[risk_order]
edu_pct = edu_pct.div(edu_pct.sum(axis=1), axis=0) * 100
fig, ax = plt.subplots(figsize=(10, 5))
edu_pct.plot(kind='bar', stacked=True, ax=ax, color=palette, edgecolor='white')
ax.set_title("Risk Level % by Education Level", fontsize=14, fontweight='bold')
ax.set_ylabel("Percentage (%)")
ax.set_xticklabels(edu_pct.index, rotation=20, ha='right')
ax.legend(title='Risk Level')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model5_education_vs_risk.png", dpi=150)
plt.show()

# ── Model Chart 6 — Physical Activity ────────────────────
act_avg = df.groupby('risk_label')['physical_activity_hours_per_week'].mean().loc[risk_order]
fig, ax = plt.subplots(figsize=(7, 5))
bars = ax.bar(['Low Risk','Medium Risk','High Risk'], act_avg.values, color=palette, width=0.5, edgecolor='white')
for bar, val in zip(bars, act_avg.values):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.05,
            f'{val:.1f} hrs', ha='center', fontsize=12, fontweight='bold')
ax.set_ylabel("Avg Physical Activity (hrs/week)")
ax.set_title("Does Exercise Reduce Mental Health Risk?", fontsize=14, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model6_activity_vs_risk.png", dpi=150)
plt.show()

# ── Model Chart 7 — Feature Importance ───────────────────
rename = {
    'anxiety_score':'Anxiety Score','depression_score':'Depression Score',
    'stress_level':'Stress Level','sleep_hours':'Sleep Hours',
    'social_support_score':'Social Support','financial_stress_level':'Financial Stress',
    'work_stress_level':'Work Stress','mood_swings_frequency':'Mood Swings',
    'concentration_difficulty_level':'Concentration Difficulty',
    'screen_time_hours_per_day':'Screen Time',
    'physical_activity_hours_per_week':'Physical Activity',
    'previous_mental_health_diagnosis':'Past Diagnosis',
    'family_history_mental_illness':'Family History',
    'substance_use':'Substance Use','working_hours_per_week':'Working Hours','age':'Age',
}
coef_avg    = np.abs(lr.coef_).mean(axis=0)
coef_series = pd.Series(coef_avg, index=X.columns).sort_values(ascending=True).tail(10)
coef_series.index = [rename.get(i, i) for i in coef_series.index]

fig, ax = plt.subplots(figsize=(10, 6))
bars = ax.barh(coef_series.index, coef_series.values,
               color=plt.cm.RdYlGn(np.linspace(0.15, 0.85, len(coef_series))), edgecolor='white')
for bar, val in zip(bars, coef_series.values):
    ax.text(val+0.003, bar.get_y()+bar.get_height()/2, f'{val:.3f}', va='center', fontsize=10)
ax.set_title("Which Factors Affect Mental Health Risk the Most?", fontsize=14, fontweight='bold')
ax.set_xlabel("Importance (Avg |Coefficient|)")
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
plt.savefig("model7_feature_importance.png", dpi=150)
plt.show()

# ── Model Chart 8 — Confusion Matrix ─────────────────────
cm   = confusion_matrix(y_test, lr_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=["Low","Medium","High"])
fig, ax = plt.subplots(figsize=(7, 6))
disp.plot(ax=ax, colorbar=True, cmap='Blues')
ax.set_title("Confusion Matrix — How Well Did the Model Predict?", fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig("model8_confusion_matrix.png", dpi=150)
plt.show()

# ── Final Results ─────────────────────────────────────────
print("\n" + "=" * 60)
print("  FINAL MODEL RESULTS")
print("=" * 60)
print(f"  Accuracy : {lr_acc*100:.2f}%")
print(f"  R2 Score : {lr_r2:.4f}")
print()
print(classification_report(y_test, lr_pred, target_names=["Low","Medium","High"]))
print("✅ All 16 Charts Saved (8 EDA + 8 Model) — Project Complete!")
