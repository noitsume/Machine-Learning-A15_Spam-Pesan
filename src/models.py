"""Pembanding UTS, dua kandidat UAS, dan grid kecil pada train."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline

from .data_preprocessing import get_cv_folds, verify_sha256
from .evaluation import TEXT
from .feature_engineering import build_feature_union

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "reproducibility/experiment_config.json").read_text())
EXTERNAL = ROOT / "data/external"
FINAL = ROOT / "models/final_model/final_model.joblib"


def uts_models():
    files = {
        "UTS LR": ("logistic_regression_kata.joblib",
                   "227b471f5feb447db95e3bece1dd4f5cac4bcf7b6e49c9aadfb75f941116e434"),
        "UTS SVM": ("svm_kata_karakter.joblib",
                    "92194bd3517b4758ab14a6c121bf4a6d3dbe4f8758c2a6e4ae17efb2f4fdab58"),
    }
    models = {}
    for name, (file, digest) in files.items():
        verify_sha256(EXTERNAL / file, digest)
        models[name] = joblib.load(EXTERNAL / file)
    return models


def check_uts(pairs, predictions):
    path = EXTERNAL / "prediksi_validasi.csv"
    verify_sha256(path, "b387b92668da545f2a56e5d28d7b52cb8bfe81670b7d590af238a1d5b66229f9")
    archive = pd.read_csv(path, keep_default_na=False)
    for left, right in [("id_baris", "id_baris"), ("label", "label"), ("teks_clean", "teks")]:
        np.testing.assert_array_equal(pairs[left], archive[right])
    for model, column in [("UTS LR", "prediksi Logistic Regression kata"),
                          ("UTS SVM", "prediksi SVM kata-karakter")]:
        d = predictions.loc[predictions.model == model]
        np.testing.assert_array_equal(d.id_baris, archive.id_baris)
        np.testing.assert_array_equal(d.clean, archive[column])


def classifier(name, params):
    if name == "ComplementNB":
        return ComplementNB(**params)
    if name == "LightGBM":
        return LGBMClassifier(**CFG["lightgbm_fixed"], random_state=CFG["seed"], **params)
    raise ValueError(name)


def compare(train, pairs, config, params=None):
    """Sekali fit fitur di train. Bagikan matriks yang sama ke dua model."""
    if params is None:
        params = {name: ParameterGrid(grid)[0] for name, grid in CFG["grid"].items()}
    features = build_feature_union(config)
    X = features.fit_transform(train.teks)
    models, predictions = {}, {}
    for name, values in params.items():
        clf = classifier(name, values).fit(X, train.label)
        models[name] = Pipeline([("features", features), ("model", clf)])
        predictions[name] = pairs[["id_baris", "label"]].assign(model=name)
    del X
    for level, column in TEXT.items():
        matrix = features.transform(pairs[column])
        for name, model in models.items():
            predictions[name][level] = model["model"].predict(matrix)
    return models, pd.concat(predictions.values(), ignore_index=True)


def grid_search(train, config):
    """CV berkelompok hanya pada train. Fit TF-IDF baru di setiap lipatan."""
    folds = get_cv_folds(train, CFG["folds"], CFG["seed"])
    rows = []
    held_out = np.zeros(len(train), dtype=int)
    for fold, (i, j) in enumerate(folds, 1):
        fit, check = train.iloc[i], train.iloc[j]
        assert set(fit.kelompok).isdisjoint(check.kelompok)
        held_out[j] = fold
        features = build_feature_union(config)
        X = features.fit_transform(fit.teks)
        X_check = features.transform(check.teks)
        for name, grid in CFG["grid"].items():
            for index, params in enumerate(ParameterGrid(grid)):
                clf = classifier(name, params).fit(X, fit.label)
                pred = clf.predict(X_check)
                rows.append(dict(model=name, config=config, trial=index, params=json.dumps(params),
                                 fold=fold, n_fit=len(i), n_check=len(j),
                                 macro_f1=f1_score(check.label, pred, average="macro")))
        del X, X_check, features
    assert (held_out > 0).all()
    scores = pd.DataFrame(rows)
    summary = scores.groupby(["model", "trial", "params"], as_index=False).macro_f1.mean()
    summary = summary.sort_values(["model", "macro_f1", "trial"], ascending=[True, False, True])
    best = {r.model: json.loads(r.params) for r in summary.drop_duplicates("model").itertuples()}
    return scores, summary, best, train[["id_baris"]].assign(fold=held_out)
