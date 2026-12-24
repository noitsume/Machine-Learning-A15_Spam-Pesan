"""Model factories, OOF probability calibration wrapper, and UTS Milestone 1 references."""

from __future__ import annotations

from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .data_preprocessing import SEED
from .feature_engineering import build_feature_union

# Exact reference metrics from UTS Milestone 1 (UTS-IF-A-Pagi-A15-Spam-Pesan-main/hasil/evaluasi/hasil_validasi.csv)
UTS_REFERENCE_RESULTS: List[Dict[str, Any]] = [
    {
        "Model": "UTS Ref: Logistic Regression (TF-IDF kata)",
        "CV_Macro_F1_mean": 0.9820263672069638,
        "CV_Macro_F1_std": 0.0012964093522876417,
        "Val_Macro_F1": 0.9798019485024125,
        "Val_Accuracy": 0.980813661476645,
        "Val_Precision_Spam": 0.9861292855273489,
        "Val_Recall_Spam": 0.9646697388632872,
        "Val_F1_Spam": 0.975281480522842,
        "Val_FP_Rate_Ham": 0.008761778806414284,
        "Detik_fit_train": 1.8793922000040766,
        "Jumlah_fitur": 30000,
    },
    {
        "Model": "UTS Ref: Linear SVM (TF-IDF kata+karakter)",
        "CV_Macro_F1_mean": 0.9908962727267738,
        "CV_Macro_F1_std": 0.001399730528422273,
        "Val_Macro_F1": 0.9896584076396444,
        "Val_Accuracy": 0.9901557006529382,
        "Val_Precision_Spam": 0.9924987066735644,
        "Val_Recall_Spam": 0.9823348694316436,
        "Val_F1_Spam": 0.9873906330416881,
        "Val_FP_Rate_Ham": 0.004794180856339891,
        "Detik_fit_train": 9.822554300000775,
        "Jumlah_fitur": 80000,
    },
]


def make_dummy_baseline() -> DummyClassifier:
    """Sanity baseline predicting majority class (Ham)."""
    return DummyClassifier(strategy="most_frequent")


def make_complement_nb_pipeline(
    use_char: bool = True,
    use_lexical: bool = False,
    use_leetspeak_norm: bool = False,
    alpha: float = 1.0,
    norm: bool = False,
    k_best: int | None = None,
    word_max_features: int = 30000,
    char_max_features: int = 50000,
) -> Pipeline:
    """Create ComplementNB pipeline (non-negative features, optional chi2 selection)."""
    feats = build_feature_union(
        use_char=use_char,
        use_lexical=use_lexical,
        use_leetspeak_norm=use_leetspeak_norm,
        scale_lexical_for_nb=use_lexical,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
    )
    steps = [("features", feats)]
    if k_best is not None:
        steps.append(("select", SelectKBest(score_func=chi2, k=int(k_best))))
    steps.append(("model", ComplementNB(alpha=alpha, norm=norm)))
    return Pipeline(steps)


def make_lightgbm_pipeline(
    use_char: bool = True,
    use_lexical: bool = False,
    use_leetspeak_norm: bool = False,
    k_best: int | None = None,
    word_max_features: int = 30000,
    char_max_features: int = 50000,
    lgb_params: Dict[str, Any] | None = None,
) -> Pipeline:
    """Create LightGBM pipeline operating directly on sparse TF-IDF + lexical features."""
    default_params: Dict[str, Any] = {
        "n_estimators": 300,
        "learning_rate": 0.1,
        "num_leaves": 31,
        "min_child_samples": 20,
        "colsample_bytree": 0.3,
        "subsample": 0.8,
        "subsample_freq": 1,
        "max_bin": 63,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "random_state": SEED,
        "n_jobs": -1,
        "force_col_wise": True,
        "verbose": -1,
    }
    if lgb_params:
        default_params.update(lgb_params)

    feats = build_feature_union(
        use_char=use_char,
        use_lexical=use_lexical,
        use_leetspeak_norm=use_leetspeak_norm,
        scale_lexical_for_nb=False,
        word_max_features=word_max_features,
        char_max_features=char_max_features,
    )
    steps = [("features", feats)]
    if k_best is not None:
        steps.append(("select", SelectKBest(score_func=chi2, k=int(k_best))))
    steps.append(("model", lgb.LGBMClassifier(**default_params)))
    return Pipeline(steps)


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(p_clip / (1.0 - p_clip))


class OOFCalibratedModel:
    """Serializable wrapper combining a full-train Pipeline with an OOF-fitted probability calibrator.

    Keeping the raw pipeline intact preserves exact feature access and LightGBM TreeSHAP (pred_contrib=True).
    """

    def __init__(
        self,
        pipeline: Pipeline,
        method: str = "none",
        threshold: float = 0.5,
        model_name: str = "",
    ):
        assert method in ("none", "sigmoid", "isotonic"), f"Unsupported calibration method: {method}"
        self.pipeline = pipeline
        self.method = method
        self.threshold = float(threshold)
        self.model_name = model_name
        self.calibrator: Any = None

    def fit_calibrator(self, oof_proba: np.ndarray, y_true: np.ndarray) -> "OOFCalibratedModel":
        """Fit calibrator strictly on train Out-Of-Fold probabilities."""
        oof_proba = np.asarray(oof_proba, dtype=np.float64)
        y_true = np.asarray(y_true, dtype=int)
        if self.method == "none":
            self.calibrator = None
        elif self.method == "sigmoid":
            lr = LogisticRegression(C=1e6, max_iter=1000, random_state=SEED)
            lr.fit(_safe_logit(oof_proba).reshape(-1, 1), y_true)
            self.calibrator = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(oof_proba, y_true)
            self.calibrator = iso
        return self

    def calibrate_proba(self, raw_proba: np.ndarray) -> np.ndarray:
        """Apply fitted calibrator to raw class-1 probabilities."""
        raw_proba = np.asarray(raw_proba, dtype=np.float64)
        if self.method == "none" or self.calibrator is None:
            return np.clip(raw_proba, 0.0, 1.0)
        if self.method == "sigmoid":
            return self.calibrator.predict_proba(_safe_logit(raw_proba).reshape(-1, 1))[:, 1]
        if self.method == "isotonic":
            return np.clip(self.calibrator.predict(raw_proba), 0.0, 1.0)
        raise ValueError(f"Unknown method: {self.method}")

    def predict_proba_raw(self, X) -> np.ndarray:
        return self.pipeline.predict_proba(X)[:, 1]

    def predict_proba(self, X) -> np.ndarray:
        """Return calibrated [P(y=0), P(y=1)] matrix."""
        p1 = self.calibrate_proba(self.predict_proba_raw(X))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X, threshold: float | None = None) -> np.ndarray:
        t = self.threshold if threshold is None else float(threshold)
        p1 = self.predict_proba(X)[:, 1]
        return (p1 >= t).astype(int)
