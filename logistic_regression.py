

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve, confusion_matrix
)
from sklearn.datasets import make_classification

# CRITICAL: Use imblearn's pipeline to prevent SMOTE data leakage during Cross-Validation
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
import pickle
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)

print("="*70)
print("PHASE 1: DATA LOADING (KAGGLE OR SYNTHETIC)")
print("="*70)

dataset_path = 'fraud_dataset.csv'

if os.path.exists(dataset_path):
    print(f"\n[Loading REAL dataset from {dataset_path}...]")
    df = pd.read_csv(dataset_path)
    
    # Auto-detect target column
    target_col = 'Is_Fraud' if 'Is_Fraud' in df.columns else df.columns[-1]
    
    # Ensure we only use numeric columns for this baseline model
    X_df = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).fillna(0)
    y_series = df[target_col]
    print(f"Target column identified as: '{target_col}'")
else:
    print(f"\n[{dataset_path} not found. Creating synthetic fraud dataset...]")
    X, y = make_classification(
        n_samples=5000, n_features=6, n_informative=5, n_redundant=1,
        weights=[0.95, 0.05], random_state=42
    )
    feature_names = ['Claim_Amount', 'Patient_Age', 'Hospital_Type', 
                     'Previous_Claims', 'Treatment_Cost', 'Days_Hospitalized']
    X_df = pd.DataFrame(X, columns=feature_names)
    y_series = pd.Series(y, name='Is_Fraud')

print(f"\nDataset Shape: {X_df.shape}")
print(f"Class Distribution:\n{y_series.value_counts()}")
print(f"Fraud Rate: {(y_series.sum() / len(y_series) * 100):.2f}%")

# Visualize class imbalance
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
y_series.value_counts().plot(kind='bar', color=['green', 'red'])
plt.title('Class Distribution (Imbalanced)')
plt.xticks([0, 1], ['Legit (0)', 'Fraud (1)'], rotation=0)

plt.subplot(1, 2, 2)
y_series.value_counts(normalize=True).plot(kind='bar', color=['green', 'red'])
plt.title('Class Distribution (%)')
plt.xticks([0, 1], ['Legit (0)', 'Fraud (1)'], rotation=0)

plt.tight_layout()
plt.savefig('01_class_imbalance.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: 01_class_imbalance.png")
plt.close()

# Split data: 80% train, 20% test
print("\n[Splitting data: 80% train, 20% test...]")
X_train, X_test, y_train, y_test = train_test_split(
    X_df, y_series, test_size=0.2, random_state=42, stratify=y_series
)

# Base scaler
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


print("\n" + "="*70)
print("PHASE 2: BASELINE LOGISTIC REGRESSION")
print("="*70)

print("\n[Training baseline model (no regularization)...]")
baseline_model = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000, random_state=42)
baseline_model.fit(X_train_scaled, y_train)

y_pred_baseline = baseline_model.predict(X_test_scaled)
y_pred_proba_baseline = baseline_model.predict_proba(X_test_scaled)[:, 1]

baseline_metrics = {
    'Model': 'Baseline (No Regularization)',
    'Accuracy': accuracy_score(y_test, y_pred_baseline),
    'Precision': precision_score(y_test, y_pred_baseline, zero_division=0),
    'Recall': recall_score(y_test, y_pred_baseline, zero_division=0),
    'F1': f1_score(y_test, y_pred_baseline, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_baseline)
}

print("\nBaseline Model Performance (Holdout):")
for key, value in baseline_metrics.items():
    if key != 'Model': print(f"  {key}: {value:.4f}")


print("\n" + "="*70)
print("PHASE 3: ROBUST CROSS-VALIDATION WITH SMOTE & REGULARIZATION")
print("="*70)

# Define Cross-Validation Strategy
cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Create Imblearn Pipelines (Applies SMOTE *only* to train folds during CV)
smote = SMOTE(random_state=42, k_neighbors=5)

# Pipeline 1: SMOTE + L1
pipeline_l1 = ImbPipeline([
    ('smote', smote),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(penalty='l1', solver='liblinear', C=1.0, max_iter=1000, random_state=42))
])

# Pipeline 2: SMOTE + L2
pipeline_l2 = ImbPipeline([
    ('smote', smote),
    ('scaler', StandardScaler()),
    ('classifier', LogisticRegression(penalty='l2', solver='lbfgs', C=1.0, max_iter=1000, random_state=42))
])

print("\n[Running 5-Fold Cross-Validation on SMOTE + L1...]")
cv_f1_l1 = cross_val_score(pipeline_l1, X_train, y_train, cv=cv_strategy, scoring='f1')
print(f"L1 CV F1-Score: {cv_f1_l1.mean():.4f} (+/- {cv_f1_l1.std() * 2:.4f})")

print("\n[Running 5-Fold Cross-Validation on SMOTE + L2...]")
cv_f1_l2 = cross_val_score(pipeline_l2, X_train, y_train, cv=cv_strategy, scoring='f1')
print(f"L2 CV F1-Score: {cv_f1_l2.mean():.4f} (+/- {cv_f1_l2.std() * 2:.4f})")


print("\n" + "="*70)
print("PHASE 4: FINAL TRAINING ON HOLDOUT SET")
print("="*70)

# Train finalized models on the entire training set for comparison
pipeline_l1.fit(X_train, y_train)
pipeline_l2.fit(X_train, y_train)

y_pred_l1 = pipeline_l1.predict(X_test)
y_pred_proba_l1 = pipeline_l1.predict_proba(X_test)[:, 1]

y_pred_l2 = pipeline_l2.predict(X_test)
y_pred_proba_l2 = pipeline_l2.predict_proba(X_test)[:, 1]

l1_metrics = {
    'Model': 'L1 (Lasso) + SMOTE',
    'Accuracy': accuracy_score(y_test, y_pred_l1),
    'Precision': precision_score(y_test, y_pred_l1, zero_division=0),
    'Recall': recall_score(y_test, y_pred_l1, zero_division=0),
    'F1': f1_score(y_test, y_pred_l1, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_l1)
}

l2_metrics = {
    'Model': 'L2 (Ridge) + SMOTE',
    'Accuracy': accuracy_score(y_test, y_pred_l2),
    'Precision': precision_score(y_test, y_pred_l2, zero_division=0),
    'Recall': recall_score(y_test, y_pred_l2, zero_division=0),
    'F1': f1_score(y_test, y_pred_l2, zero_division=0),
    'ROC-AUC': roc_auc_score(y_test, y_pred_proba_l2)
}


print("\n" + "="*70)
print("PHASE 5: MODEL COMPARISON & VISUALIZATION")
print("="*70)

comparison_df = pd.DataFrame([baseline_metrics, l1_metrics, l2_metrics])
print("\nMETRICS COMPARISON TABLE (HOLDOUT TEST SET)")
print(comparison_df.to_string(index=False))

# Visualization 1: ROC Curves
plt.figure(figsize=(10, 7))
fpr_base, tpr_base, _ = roc_curve(y_test, y_pred_proba_baseline)
fpr_l1, tpr_l1, _ = roc_curve(y_test, y_pred_proba_l1)
fpr_l2, tpr_l2, _ = roc_curve(y_test, y_pred_proba_l2)

plt.plot(fpr_base, tpr_base, label=f'Baseline (AUC={baseline_metrics["ROC-AUC"]:.3f})', linewidth=2, color='gray')
plt.plot(fpr_l1, tpr_l1, label=f'L1 + SMOTE (AUC={l1_metrics["ROC-AUC"]:.3f})', linewidth=2, color='orange')
plt.plot(fpr_l2, tpr_l2, label=f'L2 + SMOTE (AUC={l2_metrics["ROC-AUC"]:.3f})', linewidth=2, color='green')
plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')

plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves: Model Comparison', fontsize=14, fontweight='bold')
plt.legend(loc='lower right')
plt.grid(alpha=0.3)
plt.savefig('02_roc_curves.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 02_roc_curves.png")
plt.close()

# Visualization 2: Confusion Matrices
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle('Confusion Matrices: All Models', fontsize=14, fontweight='bold')

cms = [confusion_matrix(y_test, y_pred_baseline), confusion_matrix(y_test, y_pred_l1), confusion_matrix(y_test, y_pred_l2)]
titles = ['Baseline', 'L1 + SMOTE', 'L2 + SMOTE']

for idx, (cm, title) in enumerate(zip(cms, titles)):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[idx], cbar=False, xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
    axes[idx].set_title(title, fontweight='bold')
    axes[idx].set_ylabel('True Label')
    axes[idx].set_xlabel('Predicted Label')

plt.tight_layout()
plt.savefig('03_confusion_matrices.png', dpi=300, bbox_inches='tight')
print("✓ Saved: 03_confusion_matrices.png")
plt.close()


print("\n" + "="*70)
print("PHASE 6: SAVE PRODUCTION PIPELINE")
print("="*70)

# Since we used ImbPipeline, the scaler, SMOTE, and model are saved as ONE object
best_pipeline = pipeline_l2
model_filename = 'fraud_detection_pipeline.pkl'

print(f"\n[Saving best pipeline ({l2_metrics['Model']}) to disk...]")
with open(model_filename, 'wb') as f:
    pickle.dump(best_pipeline, f)
print(f"✓ Pipeline saved: {model_filename}")
print("  (Note: You no longer need to save the scaler separately. The pipeline handles scaling automatically!)")

print("\n" + "="*70)
print("✓ SCRIPT COMPLETE!")
print("="*70)