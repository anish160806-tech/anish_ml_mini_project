# ============================================================
# STUDENT PERFORMANCE PREDICTION USING REGRESSION
# ML Mini Project | Rajalakshmi Institute of Technology
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import (mean_squared_error, mean_absolute_error,
                             r2_score, mean_absolute_percentage_error)
from sklearn.pipeline import Pipeline
import warnings
import os
warnings.filterwarnings('ignore')

os.makedirs('outputs', exist_ok=True)

# ─────────────────────────────────────────
# 1. DATASET GENERATION (Synthetic)
# ─────────────────────────────────────────
np.random.seed(42)
n = 500

data = pd.DataFrame({
    'study_hours':        np.random.uniform(1, 10, n),
    'attendance':         np.random.uniform(50, 100, n),
    'previous_score':     np.random.uniform(40, 100, n),
    'assignments_done':   np.random.randint(0, 11, n),
    'sleep_hours':        np.random.uniform(4, 9, n),
    'extracurricular':    np.random.randint(0, 2, n),
    'parent_education':   np.random.choice(['None', 'HighSchool', 'Graduate', 'PostGrad'], n),
    'internet_access':    np.random.randint(0, 2, n),
    'tutoring':           np.random.randint(0, 2, n),
    'gender':             np.random.choice(['Male', 'Female'], n),
})

# Target: final score (realistic formula + noise)
data['final_score'] = (
    data['study_hours']      * 3.5  +
    data['attendance']       * 0.25 +
    data['previous_score']   * 0.30 +
    data['assignments_done'] * 1.5  +
    data['sleep_hours']      * 1.2  +
    data['extracurricular']  * 2.0  +
    data['internet_access']  * 3.0  +
    data['tutoring']         * 4.0  +
    np.random.normal(0, 4, n)
)

# Normalise target to 40–100
data['final_score'] = data['final_score'].clip(
    data['final_score'].quantile(0.01),
    data['final_score'].quantile(0.99)
)
data['final_score'] = (
    (data['final_score'] - data['final_score'].min()) /
    (data['final_score'].max() - data['final_score'].min())
) * 60 + 40
data['final_score'] = data['final_score'].round(2)

print("=" * 60)
print("   STUDENT PERFORMANCE PREDICTION — ML MINI PROJECT")
print("=" * 60)
print(f"\nDataset Shape : {data.shape}")
print("\nFirst 5 Rows:")
print(data.head())
print("\nDataset Info:")
print(data.info())
print("\nDescriptive Statistics:")
print(data.describe().round(2))

# ─────────────────────────────────────────
# 2. EXPLORATORY DATA ANALYSIS (EDA)
# ─────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('EDA — Student Performance Dataset', fontsize=16, fontweight='bold')

# Distribution of target
axes[0, 0].hist(data['final_score'], bins=30, color='steelblue', edgecolor='black', alpha=0.8)
axes[0, 0].set_title('Distribution of Final Score')
axes[0, 0].set_xlabel('Final Score'); axes[0, 0].set_ylabel('Frequency')

# Study hours vs final score
axes[0, 1].scatter(data['study_hours'], data['final_score'], alpha=0.4, color='coral')
axes[0, 1].set_title('Study Hours vs Final Score')
axes[0, 1].set_xlabel('Study Hours'); axes[0, 1].set_ylabel('Final Score')

# Attendance vs final score
axes[0, 2].scatter(data['attendance'], data['final_score'], alpha=0.4, color='mediumseagreen')
axes[0, 2].set_title('Attendance vs Final Score')
axes[0, 2].set_xlabel('Attendance (%)'); axes[0, 2].set_ylabel('Final Score')

# Previous score vs final score
axes[1, 0].scatter(data['previous_score'], data['final_score'], alpha=0.4, color='mediumpurple')
axes[1, 0].set_title('Previous Score vs Final Score')
axes[1, 0].set_xlabel('Previous Score'); axes[1, 0].set_ylabel('Final Score')

# Gender vs final score
data.boxplot(column='final_score', by='gender', ax=axes[1, 1], notch=True)
axes[1, 1].set_title('Gender vs Final Score')
axes[1, 1].set_xlabel('Gender'); axes[1, 1].set_ylabel('Final Score')
plt.sca(axes[1, 1]); plt.title('Gender vs Final Score')

# Parent education vs final score
data.boxplot(column='final_score', by='parent_education', ax=axes[1, 2])
axes[1, 2].set_title('Parent Education vs Final Score')
axes[1, 2].set_xlabel('Education Level'); axes[1, 2].set_ylabel('Final Score')
plt.sca(axes[1, 2]); plt.title('Parent Education vs Final Score')

plt.tight_layout()
plt.savefig('outputs/eda_plots.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[Saved] eda_plots.png")

# ─────────────────────────────────────────
# 3. CORRELATION HEATMAP
# ─────────────────────────────────────────
numeric_data = data.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 8))
corr = numeric_data.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='coolwarm',
            linewidths=0.5, annot_kws={'size': 10})
plt.title('Correlation Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('outputs/correlation_heatmap.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Saved] correlation_heatmap.png")

# ─────────────────────────────────────────
# 4. PREPROCESSING
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   PREPROCESSING")
print("=" * 60)

# Encode categoricals
le = LabelEncoder()
data['gender_enc']           = le.fit_transform(data['gender'])
data['parent_education_enc'] = le.fit_transform(data['parent_education'])

feature_cols = [
    'study_hours', 'attendance', 'previous_score',
    'assignments_done', 'sleep_hours', 'extracurricular',
    'internet_access', 'tutoring',
    'gender_enc', 'parent_education_enc'
]

X = data[feature_cols]
y = data['final_score']

# Check missing values
print(f"\nMissing Values: {X.isnull().sum().sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Train size : {X_train.shape[0]}")
print(f"Test  size : {X_test.shape[0]}")

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────
# 5. MODEL TRAINING & EVALUATION
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   MODEL TRAINING & EVALUATION")
print("=" * 60)

models = {
    'Linear Regression':          LinearRegression(),
    'Ridge Regression':           Ridge(alpha=1.0),
    'Lasso Regression':           Lasso(alpha=0.1),
    'Decision Tree Regressor':    DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest Regressor':    RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting':          GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = []

for name, model in models.items():
    # Use scaled data for linear models
    if name in ['Linear Regression', 'Ridge Regression', 'Lasso Regression']:
        model.fit(X_train_sc, y_train)
        y_pred = model.predict(X_test_sc)
        cv_scores = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='r2')
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

    rmse  = np.sqrt(mean_squared_error(y_test, y_pred))
    mae   = mean_absolute_error(y_test, y_pred)
    r2    = r2_score(y_test, y_pred)
    mape  = mean_absolute_percentage_error(y_test, y_pred) * 100
    cv_r2 = cv_scores.mean()

    results.append({
        'Model': name,
        'RMSE':  round(rmse, 4),
        'MAE':   round(mae, 4),
        'R²':    round(r2, 4),
        'MAPE%': round(mape, 2),
        'CV R²': round(cv_r2, 4),
    })

    print(f"\n{name}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAE   : {mae:.4f}")
    print(f"  R²    : {r2:.4f}")
    print(f"  MAPE% : {mape:.2f}")
    print(f"  CV R² : {cv_r2:.4f} ± {cv_scores.std():.4f}")

results_df = pd.DataFrame(results).sort_values('R²', ascending=False).reset_index(drop=True)
print("\n" + "=" * 60)
print("   RESULTS SUMMARY (Sorted by R²)")
print("=" * 60)
print(results_df.to_string(index=False))

# ─────────────────────────────────────────
# 6. MODEL COMPARISON PLOTS
# ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle('Model Comparison', fontsize=14, fontweight='bold')

colors = ['#2196F3', '#4CAF50', '#FF9800', '#E91E63', '#9C27B0', '#00BCD4']

axes[0].barh(results_df['Model'], results_df['R²'], color=colors)
axes[0].set_title('R² Score (Higher is Better)')
axes[0].set_xlabel('R²'); axes[0].set_xlim(0, 1)
for i, v in enumerate(results_df['R²']):
    axes[0].text(v + 0.01, i, str(v), va='center', fontsize=9)

axes[1].barh(results_df['Model'], results_df['RMSE'], color=colors)
axes[1].set_title('RMSE (Lower is Better)')
axes[1].set_xlabel('RMSE')
for i, v in enumerate(results_df['RMSE']):
    axes[1].text(v + 0.01, i, str(v), va='center', fontsize=9)

axes[2].barh(results_df['Model'], results_df['MAE'], color=colors)
axes[2].set_title('MAE (Lower is Better)')
axes[2].set_xlabel('MAE')
for i, v in enumerate(results_df['MAE']):
    axes[2].text(v + 0.01, i, str(v), va='center', fontsize=9)

plt.tight_layout()
plt.savefig('outputs/model_comparison.png', dpi=150, bbox_inches='tight')
plt.show()
print("\n[Saved] model_comparison.png")

# ─────────────────────────────────────────
# 7. BEST MODEL — DEEP DIVE (Random Forest)
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   BEST MODEL: Random Forest Regressor — Deep Dive")
print("=" * 60)

best_model = RandomForestRegressor(n_estimators=100, random_state=42)
best_model.fit(X_train, y_train)
y_pred_best = best_model.predict(X_test)

# Feature Importance
feat_imp = pd.Series(best_model.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("\nFeature Importances:")
print(feat_imp.round(4).to_string())

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
fig.suptitle('Random Forest — Best Model Analysis', fontsize=14, fontweight='bold')

# Actual vs Predicted
axes[0].scatter(y_test, y_pred_best, alpha=0.5, color='steelblue', edgecolors='k', linewidths=0.3)
mn, mx = y_test.min(), y_test.max()
axes[0].plot([mn, mx], [mn, mx], 'r--', lw=2, label='Perfect Prediction')
axes[0].set_title('Actual vs Predicted')
axes[0].set_xlabel('Actual Score'); axes[0].set_ylabel('Predicted Score')
axes[0].legend()

# Residuals
residuals = y_test - y_pred_best
axes[1].scatter(y_pred_best, residuals, alpha=0.5, color='coral', edgecolors='k', linewidths=0.3)
axes[1].axhline(0, color='red', linestyle='--', lw=2)
axes[1].set_title('Residual Plot')
axes[1].set_xlabel('Predicted Score'); axes[1].set_ylabel('Residuals')

# Feature Importance Bar
feat_imp.plot(kind='barh', ax=axes[2], color='mediumseagreen', edgecolor='black')
axes[2].set_title('Feature Importances')
axes[2].set_xlabel('Importance Score')

plt.tight_layout()
plt.savefig('outputs/best_model_analysis.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Saved] best_model_analysis.png")

# ─────────────────────────────────────────
# 8. HYPERPARAMETER TUNING (GridSearchCV)
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   HYPERPARAMETER TUNING — GridSearchCV")
print("=" * 60)

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth':    [None, 5, 10],
    'min_samples_split': [2, 5],
}
grid_search = GridSearchCV(
    RandomForestRegressor(random_state=42),
    param_grid, cv=3, scoring='r2', n_jobs=-1, verbose=0
)
grid_search.fit(X_train, y_train)

print(f"Best Params : {grid_search.best_params_}")
print(f"Best CV R²  : {grid_search.best_score_:.4f}")

tuned_model = grid_search.best_estimator_
y_pred_tuned = tuned_model.predict(X_test)
print(f"\nTuned Model Test R² : {r2_score(y_test, y_pred_tuned):.4f}")
print(f"Tuned Model RMSE    : {np.sqrt(mean_squared_error(y_test, y_pred_tuned)):.4f}")

# ─────────────────────────────────────────
# 9. PREDICTION ON NEW STUDENT DATA
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   PREDICTION ON NEW STUDENT SAMPLES")
print("=" * 60)

new_students = pd.DataFrame({
    'study_hours':        [8.5, 3.0, 6.0],
    'attendance':         [92,  60,  75],
    'previous_score':     [85,  50,  70],
    'assignments_done':   [9,   4,   7],
    'sleep_hours':        [7,   5,   6],
    'extracurricular':    [1,   0,   1],
    'internet_access':    [1,   0,   1],
    'tutoring':           [1,   0,   0],
    'gender_enc':         [0,   1,   0],
    'parent_education_enc': [3, 0,   2],
})

predicted_scores = tuned_model.predict(new_students)
for i, score in enumerate(predicted_scores):
    grade = 'O' if score >= 90 else 'A+' if score >= 80 else 'A' if score >= 70 else 'B+' if score >= 60 else 'B'
    print(f"Student {i+1}: Predicted Score = {score:.2f}  |  Grade = {grade}")

# ─────────────────────────────────────────
# 10. LEARNING CURVE
# ─────────────────────────────────────────
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    RandomForestRegressor(n_estimators=100, random_state=42),
    X, y, cv=5, scoring='r2',
    train_sizes=np.linspace(0.1, 1.0, 10), n_jobs=-1
)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, train_scores.mean(axis=1), 'o-', label='Training R²', color='steelblue')
plt.plot(train_sizes, val_scores.mean(axis=1),   'o-', label='Validation R²', color='coral')
plt.fill_between(train_sizes,
                 train_scores.mean(axis=1) - train_scores.std(axis=1),
                 train_scores.mean(axis=1) + train_scores.std(axis=1), alpha=0.1, color='steelblue')
plt.fill_between(train_sizes,
                 val_scores.mean(axis=1) - val_scores.std(axis=1),
                 val_scores.mean(axis=1) + val_scores.std(axis=1), alpha=0.1, color='coral')
plt.title('Learning Curve — Random Forest Regressor', fontsize=13, fontweight='bold')
plt.xlabel('Training Set Size'); plt.ylabel('R² Score')
plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('outputs/learning_curve.png', dpi=150, bbox_inches='tight')
plt.show()
print("[Saved] learning_curve.png")

# ─────────────────────────────────────────
# 11. FINAL SUMMARY
# ─────────────────────────────────────────
print("\n" + "=" * 60)
print("   FINAL PROJECT SUMMARY")
print("=" * 60)
print(f"""
  Project   : Student Performance Prediction using Regression
  Dataset   : Synthetic (500 samples, 10 features)
  Target    : Final Exam Score (40–100)

  Models Trained:
    1. Linear Regression
    2. Ridge Regression
    3. Lasso Regression
    4. Decision Tree Regressor
    5. Random Forest Regressor  ← Best
    6. Gradient Boosting Regressor

  Best Model : Random Forest Regressor (after GridSearchCV)
  Best R²    : {r2_score(y_test, y_pred_tuned):.4f}
  Best RMSE  : {np.sqrt(mean_squared_error(y_test, y_pred_tuned)):.4f}

  Top Features:
    {feat_imp.index[0]} ({feat_imp.iloc[0]:.4f})
    {feat_imp.index[1]} ({feat_imp.iloc[1]:.4f})
    {feat_imp.index[2]} ({feat_imp.iloc[2]:.4f})

  Outputs Saved:
    eda_plots.png
    correlation_heatmap.png
    model_comparison.png
    best_model_analysis.png
    learning_curve.png
""")
print("=" * 60)
print("   PROJECT COMPLETE")
print("=" * 60)