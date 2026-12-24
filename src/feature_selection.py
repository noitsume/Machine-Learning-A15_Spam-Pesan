"""Statistical feature selection utilities (SelectKBest with chi2) for non-negative text features."""

from __future__ import annotations

from time import perf_counter
from typing import Callable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline

from .feature_engineering import get_feature_names


def evaluate_chi2_k_grid(
    X_train: Sequence[str],
    y_train: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    X_val: Sequence[str],
    y_val: np.ndarray,
    k_values: Sequence[int | str],
    feature_builder: Callable[[], FeatureUnion],
    estimator_builder: Callable[[], object],
    model_label: str,
) -> pd.DataFrame:
    """Evaluate SelectKBest(chi2, k=...) strictly inside Pipeline across CV folds and validation."""
    rows = []
    for k in k_values:
        steps = [("features", feature_builder())]
        if k != "all":
            steps.append(("select", SelectKBest(score_func=chi2, k=int(k))))
        steps.append(("model", estimator_builder()))
        pipe = Pipeline(steps)

        fold_f1 = []
        fold_acc = []
        for tr_idx, va_idx in folds:
            X_tr = [X_train[i] for i in tr_idx]
            y_tr = y_train[tr_idx]
            X_va = [X_train[i] for i in va_idx]
            y_va = y_train[va_idx]
            m = clone(pipe).fit(X_tr, y_tr)
            pred_va = m.predict(X_va)
            fold_f1.append(f1_score(y_va, pred_va, average="macro"))
            fold_acc.append(accuracy_score(y_va, pred_va))

        t0 = perf_counter()
        m_full = clone(pipe).fit(X_train, y_train)
        fit_secs = perf_counter() - t0
        val_pred = m_full.predict(X_val)

        if k == "all":
            n_feat = len(get_feature_names(m_full.named_steps["features"]))
        else:
            n_feat = int(m_full.named_steps["select"].get_support().sum())

        rows.append(
            {
                "Model": model_label,
                "k_chi2": str(k),
                "Jumlah_fitur_akhir": int(n_feat),
                "CV_Macro_F1_mean": float(np.mean(fold_f1)),
                "CV_Macro_F1_std": float(np.std(fold_f1)),
                "CV_Acc_mean": float(np.mean(fold_acc)),
                "Val_Macro_F1": float(f1_score(y_val, val_pred, average="macro")),
                "Val_Accuracy": float(accuracy_score(y_val, val_pred)),
                "Detik_fit_train": float(fit_secs),
            }
        )
    return pd.DataFrame(rows)


def compute_top_chi2_features(
    X_train: Sequence[str],
    y_train: np.ndarray,
    feature_union: FeatureUnion,
    top_n: int = 30,
) -> pd.DataFrame:
    """Fit feature_union on train and return top chi2-scored features."""
    X_mat = feature_union.fit_transform(X_train)
    scores, pvals = chi2(X_mat, y_train)
    names = get_feature_names(feature_union)
    scores = np.nan_to_num(scores, nan=0.0)
    order = np.argsort(scores)[::-1][:top_n]
    return pd.DataFrame(
        {
            "rank": np.arange(1, len(order) + 1),
            "feature": names[order],
            "chi2_score": scores[order],
            "p_value": pvals[order],
        }
    )
