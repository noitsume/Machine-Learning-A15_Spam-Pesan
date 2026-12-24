"""Evaluation metrics, CV runner, evasion robustness, cost-sensitive threshold, and XAI helpers."""

from __future__ import annotations

from time import perf_counter
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .data_preprocessing import SEED
from .feature_engineering import get_feature_group_slices, get_feature_names


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute comprehensive binary classification metrics (ham=0, spam=1)."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    out: Dict[str, Any] = {
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision_Spam": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Recall_Spam": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "F1_Spam": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "Precision_Ham": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "Recall_Ham": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "F1_Ham": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "FP_Rate_Ham": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "FN_Rate_Spam": float(fn / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }

    if y_proba is not None:
        p = np.clip(np.asarray(y_proba, dtype=np.float64), 1e-7, 1.0 - 1e-7)
        out["PR_AUC"] = float(average_precision_score(y_true, p))
        out["ROC_AUC"] = float(roc_auc_score(y_true, p))
        out["Brier"] = float(brier_score_loss(y_true, p))
        out["Log_Loss"] = float(log_loss(y_true, p, labels=[0, 1]))
    else:
        out["PR_AUC"] = np.nan
        out["ROC_AUC"] = np.nan
        out["Brier"] = np.nan
        out["Log_Loss"] = np.nan
    return out


def run_group_cv(
    pipeline: Pipeline,
    X_train: Sequence[str],
    y_train: np.ndarray,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    model_name: str = "",
    collect_oof_proba: bool = False,
) -> Dict[str, Any]:
    """Run StratifiedGroupKFold CV strictly isolating preprocessing/vectorizers per fold."""
    y_train = np.asarray(y_train, dtype=int)
    oof_proba = np.zeros(len(y_train), dtype=np.float64) if collect_oof_proba else None
    fold_rows = []

    for fold_idx, (tr_idx, va_idx) in enumerate(folds, start=1):
        X_tr = [X_train[i] for i in tr_idx]
        y_tr = y_train[tr_idx]
        X_va = [X_train[i] for i in va_idx]
        y_va = y_train[va_idx]

        t0 = perf_counter()
        m_fold = clone(pipeline).fit(X_tr, y_tr)
        dt = perf_counter() - t0

        pred_tr = m_fold.predict(X_tr)
        pred_va = m_fold.predict(X_va)

        f1_tr = f1_score(y_tr, pred_tr, average="macro", zero_division=0)
        f1_va = f1_score(y_va, pred_va, average="macro", zero_division=0)
        acc_va = accuracy_score(y_va, pred_va)

        row = {
            "Model": model_name,
            "Fold": fold_idx,
            "F1_macro_train": float(f1_tr),
            "F1_macro_CV": float(f1_va),
            "Accuracy_CV": float(acc_va),
            "Detik_fit": float(dt),
        }
        if hasattr(m_fold, "predict_proba"):
            proba_va = m_fold.predict_proba(X_va)[:, 1]
            row["PR_AUC_CV"] = float(average_precision_score(y_va, proba_va))
            row["Brier_CV"] = float(brier_score_loss(y_va, proba_va))
            if collect_oof_proba and oof_proba is not None:
                oof_proba[va_idx] = proba_va
        fold_rows.append(row)

    cv_df = pd.DataFrame(fold_rows)
    return {
        "cv_df": cv_df,
        "cv_f1_mean": float(cv_df["F1_macro_CV"].mean()),
        "cv_f1_std": float(cv_df["F1_macro_CV"].std(ddof=0)),
        "cv_acc_mean": float(cv_df["Accuracy_CV"].mean()),
        "cv_acc_std": float(cv_df["Accuracy_CV"].std(ddof=0)),
        "oof_proba": oof_proba,
    }


def evaluate_evasion_robustness(
    model: Any,
    evasion_df: pd.DataFrame,
    threshold: float | None = None,
    label: str = "",
) -> Dict[str, Any]:
    """Evaluate model across clean, light evasion, and medium evasion paired SMS texts."""
    y_true = evasion_df["label"].to_numpy(dtype=int)

    def _pred_and_proba(texts: List[str]):
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(texts)[:, 1]
            thr = 0.5 if threshold is None else float(threshold)
            pred = (proba >= thr).astype(int)
        else:
            proba = None
            pred = model.predict(texts)
        return pred, proba

    pred_clean, p_clean = _pred_and_proba(evasion_df["teks_clean"].tolist())
    pred_light, p_light = _pred_and_proba(evasion_df["teks_evasion_light"].tolist())
    pred_med, p_med = _pred_and_proba(evasion_df["teks_evasion_medium"].tolist())

    m_clean = compute_binary_metrics(y_true, pred_clean, p_clean)
    m_light = compute_binary_metrics(y_true, pred_light, p_light)
    m_med = compute_binary_metrics(y_true, pred_med, p_med)

    ham_mask = y_true == 0
    spam_mask = y_true == 1

    def _flip_stats(p_base: np.ndarray, p_ev: np.ndarray, suffix: str) -> Dict[str, float]:
        spam_to_ham = float(np.mean((p_base[spam_mask] == 1) & (p_ev[spam_mask] == 0)))
        ham_to_spam = float(np.mean((p_base[ham_mask] == 0) & (p_ev[ham_mask] == 1)))
        total_flip = float(np.mean(p_base != p_ev))
        return {
            f"Flip_Spam_to_Ham_{suffix}": spam_to_ham,
            f"Flip_Ham_to_Spam_{suffix}": ham_to_spam,
            f"Flip_Total_{suffix}": total_flip,
        }

    out: Dict[str, Any] = {
        "Label": label,
        "Clean_Macro_F1": m_clean["Macro_F1"],
        "Clean_Accuracy": m_clean["Accuracy"],
        "Clean_Recall_Spam": m_clean["Recall_Spam"],
        "Clean_FP_Rate_Ham": m_clean["FP_Rate_Ham"],
        "Clean_PR_AUC": m_clean["PR_AUC"],
        "Clean_Brier": m_clean["Brier"],
        "Light_Macro_F1": m_light["Macro_F1"],
        "Light_Recall_Spam": m_light["Recall_Spam"],
        "Light_FP_Rate_Ham": m_light["FP_Rate_Ham"],
        "Medium_Macro_F1": m_med["Macro_F1"],
        "Medium_Accuracy": m_med["Accuracy"],
        "Medium_Recall_Spam": m_med["Recall_Spam"],
        "Medium_FP_Rate_Ham": m_med["FP_Rate_Ham"],
        "Drop_Macro_F1_Medium": float(m_clean["Macro_F1"] - m_med["Macro_F1"]),
        "Drop_Recall_Spam_Medium": float(m_clean["Recall_Spam"] - m_med["Recall_Spam"]),
    }
    out.update(_flip_stats(pred_clean, pred_light, "Light"))
    out.update(_flip_stats(pred_clean, pred_med, "Medium"))
    return out


def sweep_thresholds_with_cost(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    fp_cost: float = 3.0,
    fn_cost: float = 1.0,
    thresholds: np.ndarray | None = None,
) -> pd.DataFrame:
    """Evaluate precision, recall, Macro-F1, FP rate, and Expected Cost across thresholds."""
    y_true = np.asarray(y_true, dtype=int)
    y_proba = np.asarray(y_proba, dtype=np.float64)
    if thresholds is None:
        thresholds = np.round(np.linspace(0.05, 0.95, 91), 3)

    n = len(y_true)
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        expected_cost = (fp_cost * fp + fn_cost * fn) / n
        rows.append(
            {
                "threshold": float(t),
                "Macro_F1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
                "Accuracy": float(accuracy_score(y_true, pred)),
                "Precision_Spam": float(precision_score(y_true, pred, zero_division=0)),
                "Recall_Spam": float(recall_score(y_true, pred, zero_division=0)),
                "FP_Rate_Ham": float(fp / (tn + fp)) if (tn + fp) > 0 else 0.0,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Total_Cost": float(fp_cost * fp + fn_cost * fn),
                "Expected_Cost": float(expected_cost),
            }
        )
    return pd.DataFrame(rows)


def _transform_to_model_input(pipeline: Pipeline, texts: Sequence[str]):
    X_mat = pipeline.named_steps["features"].transform(texts)
    if "select" in pipeline.named_steps:
        X_mat = pipeline.named_steps["select"].transform(X_mat)
    return X_mat


def _get_active_feature_names(pipeline: Pipeline) -> np.ndarray:
    names = get_feature_names(pipeline.named_steps["features"])
    if "select" in pipeline.named_steps:
        mask = pipeline.named_steps["select"].get_support()
        names = names[mask]
    return names


def compute_exact_lgbm_shap(
    pipeline: Pipeline,
    texts: Sequence[str],
    top_k: int = 15,
) -> Dict[str, Any]:
    """Compute exact TreeSHAP contributions via LightGBM booster_.predict(pred_contrib=True).

    Also verifies SHAP Local Accuracy: base_value + sum(phi_i) == raw_margin.
    """
    X_mat = _transform_to_model_input(pipeline, texts)
    feat_names = _get_active_feature_names(pipeline)
    booster = pipeline.named_steps["model"].booster_

    contribs = booster.predict(X_mat, pred_contrib=True)
    raw_margin = booster.predict(X_mat, raw_score=True)

    if sparse.issparse(contribs):
        contribs = contribs.toarray()

    shap_vals = contribs[:, :-1]
    base_values = contribs[:, -1]
    recon = base_values + shap_vals.sum(axis=1)
    max_local_err = float(np.max(np.abs(recon - raw_margin)))

    mean_abs = np.mean(np.abs(shap_vals), axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:top_k]
    global_df = pd.DataFrame(
        {
            "rank": np.arange(1, len(top_idx) + 1),
            "feature": feat_names[top_idx],
            "mean_abs_shap": mean_abs[top_idx],
            "mean_shap": np.mean(shap_vals[:, top_idx], axis=0),
        }
    )

    return {
        "shap_values": shap_vals,
        "base_values": base_values,
        "raw_margin": raw_margin,
        "feature_names": feat_names,
        "global_df": global_df,
        "max_local_accuracy_error": max_local_err,
    }


def extract_local_top_contributions(
    shap_row: np.ndarray,
    feat_names: np.ndarray,
    top_k: int = 12,
) -> pd.DataFrame:
    """Return top-k features by |SHAP| for a single SMS explanation."""
    idx = np.argsort(np.abs(shap_row))[::-1][:top_k]
    return pd.DataFrame(
        {
            "feature": feat_names[idx],
            "shap_value": shap_row[idx],
            "abs_shap": np.abs(shap_row[idx]),
            "direction": np.where(shap_row[idx] >= 0, "Spam (+)", "Ham (-)"),
        }
    )


def compute_group_permutation_importance(
    pipeline: Pipeline,
    X_texts: Sequence[str],
    y_true: np.ndarray,
    n_repeats: int = 5,
    seed: int = SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute grouped (kata, karakter, leksikal) and individual lexical permutation importance."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=int)

    fu = pipeline.named_steps["features"]
    X_mat = fu.transform(X_texts)
    if "select" in pipeline.named_steps:
        raise ValueError("Group permutation helper expects pipeline without SelectKBest step.")

    model = pipeline.named_steps["model"]
    base_pred = model.predict(X_mat)
    base_f1 = f1_score(y_true, base_pred, average="macro", zero_division=0)
    base_rec = recall_score(y_true, base_pred, pos_label=1, zero_division=0)

    slices = get_feature_group_slices(fu)
    n_rows = X_mat.shape[0]
    X_csc = X_mat.tocsc() if sparse.issparse(X_mat) else X_mat

    def _permute_block(col_indices: np.ndarray):
        perm = rng.permutation(n_rows)
        X_copy = X_mat.toarray().copy() if not sparse.issparse(X_mat) else X_csc.copy()
        if sparse.issparse(X_copy):
            block = X_copy[:, col_indices]
            X_perm_block = block[perm, :]
            left_cols = col_indices[0]
            right_cols = col_indices[-1] + 1
            parts = []
            if left_cols > 0:
                parts.append(X_copy[:, :left_cols])
            parts.append(X_perm_block)
            if right_cols < X_copy.shape[1]:
                parts.append(X_copy[:, right_cols:])
            return sparse.hstack(parts, format="csr")
        X_copy[:, col_indices] = X_copy[perm][:, col_indices]
        return X_copy

    group_rows = []
    for gname, sl in slices.items():
        cols = np.arange(sl.start, sl.stop)
        f1_drops, rec_drops = [], []
        for _ in range(n_repeats):
            Xp = _permute_block(cols)
            pred = model.predict(Xp)
            f1_drops.append(base_f1 - f1_score(y_true, pred, average="macro", zero_division=0))
            rec_drops.append(base_rec - recall_score(y_true, pred, pos_label=1, zero_division=0))
        group_rows.append(
            {
                "Group": gname,
                "n_features": int(len(cols)),
                "f1_macro_drop_mean": float(np.mean(f1_drops)),
                "f1_macro_drop_std": float(np.std(f1_drops)),
                "recall_spam_drop_mean": float(np.mean(rec_drops)),
                "recall_spam_drop_std": float(np.std(rec_drops)),
            }
        )

    lex_rows = []
    if "leksikal" in slices:
        sl = slices["leksikal"]
        all_names = get_feature_names(fu)
        for col_idx in range(sl.start, sl.stop):
            fname = str(all_names[col_idx]).replace("leksikal__", "")
            f1_drops, rec_drops = [], []
            for _ in range(n_repeats):
                Xp = _permute_block(np.array([col_idx]))
                pred = model.predict(Xp)
                f1_drops.append(base_f1 - f1_score(y_true, pred, average="macro", zero_division=0))
                rec_drops.append(base_rec - recall_score(y_true, pred, pos_label=1, zero_division=0))
            lex_rows.append(
                {
                    "Feature": fname,
                    "f1_macro_drop_mean": float(np.mean(f1_drops)),
                    "f1_macro_drop_std": float(np.std(f1_drops)),
                    "recall_spam_drop_mean": float(np.mean(rec_drops)),
                    "recall_spam_drop_std": float(np.std(rec_drops)),
                }
            )

    return (
        pd.DataFrame(group_rows).sort_values("f1_macro_drop_mean", ascending=False).reset_index(drop=True),
        pd.DataFrame(lex_rows).sort_values("f1_macro_drop_mean", ascending=False).reset_index(drop=True),
    )
