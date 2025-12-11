"""
Train ML pipeline for vibration-based fault diagnosis (aligned with advisor's workshop).

Features:
- Loads a CSV of precomputed features (e.g., features_dataset_10s_balanced.csv)
- Detects/uses the target label column (auto or via --target_column)
- Stratified train/test split
- 5-fold Stratified CV for macro F1
- Baseline model comparison: RandomForest, LinearSVC, LogisticRegression, KNN
- RandomizedSearchCV to tune RandomForest
- Handles class imbalance (class_weight)
- Saves: best_model.pkl, classification report, confusion matrix, ROC-AUC (OvR),
         feature importance (if available), PCA 2D plot, t-SNE 2D plot
- All artifacts go to ./ml_outputs/<timestamp>/

Usage examples:
    python train_pipeline.py --input features_dataset_10s_balanced.csv
    python train_pipeline.py --input features_dataset_10s_balanced.csv --target_column pattern_label
    python train_pipeline.py --input features_dataset_10s_balanced.csv --no_tsne

Notes:
- Only numeric columns are used as features; the target column is kept even if non-numeric.
- Supported auto-detection order for target: ['pattern_label','fault_label','label','severity_label','class']
- Requires: numpy, pandas, scikit-learn, matplotlib

Author: Xozué Cabrera Mendivil and my best friend ChatGPT :)
"""

import argparse
import os
import json
import time
from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    auc,
)
from sklearn.preprocessing import LabelBinarizer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from scipy.stats import randint
import joblib

# -----------------------------
# Utils
# -----------------------------

def ensure_outdir() -> str:
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    outdir = os.path.join('ml_outputs', ts)
    os.makedirs(outdir, exist_ok=True)
    return outdir


def autodetect_target(df: pd.DataFrame, user_choice: str = None) -> str:
    if user_choice and user_choice in df.columns:
        return user_choice
    candidates = ['pattern_label','fault_label','label','severity_label','class']
    for c in candidates:
        if c in df.columns:
            return c
    # fallback: last non-numeric column
    non_num = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if non_num:
        return non_num[-1]
    raise ValueError("No target column detected. Pass --target_column explicitly.")


def split_features_target(df: pd.DataFrame, target_col: str) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    y = df[target_col].astype(str)
    X = df.drop(columns=[target_col])
    # Keep only numeric columns as features
    X = X.select_dtypes(include=[np.number])
    feature_names = list(X.columns)
    if X.empty:
        raise ValueError("No numeric feature columns found after dropping target.")
    return X, y, feature_names


def plot_confusion(cm: np.ndarray, labels: List[str], outpath: str):
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation='nearest')
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=np.arange(cm.shape[1]), yticks=np.arange(cm.shape[0]))
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.set_yticklabels(labels)
    ax.set_xlabel('Predicted label')
    ax.set_ylabel('True label')
    # text annotations
    fmt = 'd'
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.tight_layout()
    fig.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_feature_importance(importances: np.ndarray, feat_names: List[str], outpath: str, topn: int = 20):
    idx = np.argsort(importances)[::-1][:topn]
    top_imp = importances[idx]
    top_names = [feat_names[i] for i in idx]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.3*len(top_names))))
    ax.barh(range(len(top_names)), top_imp)
    ax.set_yticks(range(len(top_names)))
    ax.set_yticklabels(top_names)
    ax.invert_yaxis()
    ax.set_xlabel('Feature importance')
    ax.set_title(f'Top {len(top_names)} features')
    fig.tight_layout()
    fig.savefig(outpath, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_pca_tsne(X: pd.DataFrame, y: pd.Series, outdir: str, do_tsne: bool = True):
    # PCA 2D
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2, random_state=42)
    Z = pca.fit_transform(X)
    fig, ax = plt.subplots(figsize=(6, 5))
    for cls in np.unique(y):
        mask = (y.values == cls)
        ax.scatter(Z[mask, 0], Z[mask, 1], label=str(cls), s=10, alpha=0.7)
    ax.set_title('PCA (2D) of features')
    ax.set_xlabel('PC1')
    ax.set_ylabel('PC2')
    ax.legend(markerscale=2, bbox_to_anchor=(1.04, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'pca_2d.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)

    if do_tsne:
        try:
            from sklearn.manifold import TSNE
            # choose a safe perplexity
            perplexity = max(5, min(30, X.shape[0] // 20))
            Zt = TSNE(n_components=2, perplexity=perplexity, n_iter=1000, learning_rate='auto', init='pca', random_state=42).fit_transform(X)
            fig, ax = plt.subplots(figsize=(6,5))
            for cls in np.unique(y):
                mask = (y.values == cls)
                ax.scatter(Zt[mask, 0], Zt[mask, 1], label=str(cls), s=10, alpha=0.7)
            ax.set_title(f't-SNE (2D), perplexity={perplexity}')
            ax.set_xlabel('Dim 1')
            ax.set_ylabel('Dim 2')
            ax.legend(markerscale=2, bbox_to_anchor=(1.04, 1), loc='upper left')
            fig.tight_layout()
            fig.savefig(os.path.join(outdir, 'tsne_2d.png'), dpi=160, bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            with open(os.path.join(outdir, 'warnings.txt'), 'a', encoding='utf-8') as f:
                f.write(f"t-SNE failed: {e}\n")


def compute_roc_auc_ovr(model, X_test: pd.DataFrame, y_test: pd.Series, outdir: str):
    # Only if predict_proba exists
    if not hasattr(model, 'predict_proba'):
        return None
    lb = LabelBinarizer()
    Y_test = lb.fit_transform(y_test)
    # handle binary case: shape (n_samples,)
    if Y_test.ndim == 1:
        Y_test = np.column_stack([1 - Y_test, Y_test])
    y_score = model.predict_proba(X_test)
    n_classes = Y_test.shape[1]

    fpr = dict()
    tpr = dict()
    roc_auc = dict()
    for i in range(n_classes):
        fpr[i], tpr[i], _ = roc_curve(Y_test[:, i], y_score[:, i])
        roc_auc[i] = auc(fpr[i], tpr[i])

    # micro/macro
    fpr_grid = np.linspace(0.0, 1.0, 1000)
    # macro AUC (mean of AUCs)
    macro_auc = float(np.mean(list(roc_auc.values())))

    fig, ax = plt.subplots(figsize=(6,5))
    for i, cls in enumerate(lb.classes_):
        ax.plot(fpr[i], tpr[i], label=f"{cls} (AUC={roc_auc[i]:.3f})")
    ax.plot([0,1], [0,1], linestyle='--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'ROC-AUC (One-vs-Rest) | Macro AUC={macro_auc:.3f}')
    ax.legend(bbox_to_anchor=(1.04, 1), loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, 'roc_auc_ovr.png'), dpi=160, bbox_inches='tight')
    plt.close(fig)
    return macro_auc


# -----------------------------
# Main
# -----------------------------

def main():
    parser = argparse.ArgumentParser(description='Train ML pipeline for vibration diagnosis')
    parser.add_argument('--input', required=True, help='Path to features CSV')
    parser.add_argument('--target_column', default=None, help='Target column name (optional)')
    parser.add_argument('--test_size', type=float, default=0.2)
    parser.add_argument('--no_tsne', action='store_true', help='Disable t-SNE visualization')
    parser.add_argument('--random_state', type=int, default=42)
    args = parser.parse_args()

    outdir = ensure_outdir()

    # Load
    df = pd.read_csv(args.input)
    target_col = autodetect_target(df, args.target_column)
    X, y, feat_names = split_features_target(df, target_col)

    meta = {
        'input': args.input,
        'n_samples': int(X.shape[0]),
        'n_features': int(X.shape[1]),
        'target_column': target_col,
        'classes': sorted(y.unique().tolist()),
    }

    # Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.random_state
    )

    # Baseline models
    models = {
        'RandomForest': RandomForestClassifier(
            n_estimators=400, max_depth=None, class_weight='balanced_subsample', random_state=args.random_state
        ),
        'LinearSVC': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LinearSVC(random_state=args.random_state))
        ]),
        'LogReg': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', LogisticRegression(max_iter=2000, multi_class='ovr', class_weight='balanced', n_jobs=None, random_state=args.random_state))
        ]),
        'KNN': Pipeline([
            ('scaler', StandardScaler()),
            ('clf', KNeighborsClassifier(n_neighbors=7))
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.random_state)

    baseline_scores = {}
    for name, mdl in models.items():
        try:
            scores = cross_val_score(mdl, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
            baseline_scores[name] = {
                'f1_macro_mean': float(scores.mean()),
                'f1_macro_std': float(scores.std())
            }
        except Exception as e:
            baseline_scores[name] = {'error': str(e)}

    # Fit baselines on train for reference
    for name, mdl in models.items():
        try:
            mdl.fit(X_train, y_train)
        except Exception:
            pass

    # RandomizedSearch for RF
    rf_base = RandomForestClassifier(random_state=args.random_state)
    param_dist = {
        "n_estimators": randint(300, 900),
        "max_depth": randint(4, 48),
        "min_samples_split": randint(2, 10),
        "min_samples_leaf": randint(1, 6),
        "max_features": ["sqrt", "log2", None],
        "class_weight": ["balanced", "balanced_subsample", None],
    }

    rs = RandomizedSearchCV(
        rf_base,
        param_distributions=param_dist,
        n_iter=50,
        scoring="f1_macro",
        cv=cv,
        n_jobs=-1,
        random_state=args.random_state,
        verbose=1,
    )
    rs.fit(X_train, y_train)
    best_rf = rs.best_estimator_

    # Final fit on train
    best_rf.fit(X_train, y_train)

    # Evaluate on test
    y_pred = best_rf.predict(X_test)
    report = classification_report(y_test, y_pred, digits=3)
    cm = confusion_matrix(y_test, y_pred, labels=best_rf.classes_)

    # Save artifacts
    joblib.dump(best_rf, os.path.join(outdir, 'best_model.pkl'))
    with open(os.path.join(outdir, 'report.txt'), 'w', encoding='utf-8') as f:
        f.write("===== META =====\n")
        f.write(json.dumps(meta, ensure_ascii=False, indent=2))
        f.write("\n\n===== BASELINES (5-fold F1-macro) =====\n")
        f.write(json.dumps(baseline_scores, ensure_ascii=False, indent=2))
        f.write("\n\n===== BEST RF (hold-out test) =====\n")
        f.write(report)
        f.write("\n")

    # Confusion matrix plot
    plot_confusion(cm, list(best_rf.classes_), os.path.join(outdir, 'confusion_matrix.png'))

    # Feature importance (if available)
    if hasattr(best_rf, 'feature_importances_'):
        plot_feature_importance(best_rf.feature_importances_, feat_names, os.path.join(outdir, 'feature_importance_top20.png'))

    # ROC-AUC OvR
    macro_auc = compute_roc_auc_ovr(best_rf, X_test, y_test, outdir)
    if macro_auc is not None:
        with open(os.path.join(outdir, 'report.txt'), 'a', encoding='utf-8') as f:
            f.write(f"\nMacro AUC (OvR): {macro_auc:.4f}\n")

    # PCA / t-SNE visualizations on full X (for thesis figures)
    plot_pca_tsne(X, y, outdir, do_tsne=not args.no_tsne)

    # Simple stdout summary
    print("Artifacts saved to:", outdir)
    print("Target column:", target_col)
    print("Classes:", meta['classes'])
    print("Best RF params:", rs.best_params_)
    print("Test report:\n", report)


if __name__ == '__main__':
    main()
