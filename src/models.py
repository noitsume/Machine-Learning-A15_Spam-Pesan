"""Tiga algoritma, satu matriks fitur per konfigurasi dan per fold."""
from pathlib import Path
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import ParameterGrid
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from .data_preprocessing import get_cv_folds, verify_sha256
from .feature_engineering import build_feature_union
from .evaluation import metrics

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "reproducibility/experiment_config.json").read_text())
FINAL = ROOT / "models/final_model/final_model.joblib"
FROZEN = ROOT / "experiments/model_comparison"


def classifier(name, params):
    if name == "LinearSVC":
        return LinearSVC(dual="auto", max_iter=5000, random_state=CFG["seed"], **params)
    if name == "LogisticRegression":
        return LogisticRegression(solver="lbfgs", max_iter=1000, random_state=CFG["seed"], **params)
    if name == "LightGBM":
        return LGBMClassifier(**CFG["lightgbm_fixed"], random_state=CFG["seed"], **params)
    raise ValueError(name)


def fit_models(train, config, params):
    features = build_feature_union(config)
    matrix = features.fit_transform(train.teks)
    fitted = {name: classifier(name, values).fit(matrix, train.label)
              for name, values in params.items()}
    return features, fitted


def predict_shared(bundle, texts):
    features, models = bundle
    matrix = features.transform(texts)
    return {name: model.predict(matrix) for name, model in models.items()}


def compare(train, val, config, params):
    bundle = fit_models(train, config, params)
    decisions = predict_shared(bundle, val.teks)
    scores = pd.DataFrame([dict(config=config, model=k, **metrics(val.label, y))
                           for k, y in decisions.items()])
    pred = val[["id_baris", "label"]].assign(config=config, **decisions)
    return bundle, scores, pred


def save_bundle(bundle, config):
    path = FROZEN / f"kontrol_{config}.joblib"
    joblib.dump(bundle, path, compress=3)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_bundle(config, info):
    path = FROZEN / f"kontrol_{config}.joblib"
    verify_sha256(path, info["hash_controls"][config])
    return joblib.load(path)


def freeze(train, val, best):
    """Simpan kontrol F0–F2 dengan parameter sama. Hanya konfigurasi utama yang diranking."""
    from .feature_selection import rank_models
    config = best["config"]
    params = best["params"]
    bundle, scores, preds = compare(train, val, config, params)
    scores = rank_models(scores)
    winner = scores.iloc[0].model
    pipe = Pipeline([("features", bundle[0]), ("model", bundle[1][winner])])
    joblib.dump(pipe, FINAL, compress=3)
    hashes = {config: save_bundle(bundle, config)}
    for other in CFG["feature_sets"]:
        if other != config:
            hashes[other] = save_bundle(fit_models(train, other, params), other)
    info = dict(model=winner, config=config, params=params[winner], train_rows=len(train),
                selection=CFG["model_selection"], decision=CFG["decision"],
                sha256=hashlib.sha256(FINAL.read_bytes()).hexdigest(), hash_controls=hashes)
    (ROOT / "models/model_config.json").write_text(json.dumps(info, indent=2))
    return scores, preds, info


def grid_search(train, config):
    """CV berkelompok hanya pada train. Fit TF-IDF baru di setiap lipatan."""
    folds = get_cv_folds(train, CFG["folds"], CFG["seed"])
    rows = []
    held_out = np.zeros(len(train), dtype=int)
    predictions = {}
    for fold, (i, j) in enumerate(folds, 1):
        fit, check = train.iloc[i], train.iloc[j]
        print("Fold", fold, "latih", len(i), "periksa", len(j), flush=True)
        assert set(fit.kelompok).isdisjoint(check.kelompok)
        held_out[j] = fold
        features = build_feature_union(config)
        X = features.fit_transform(fit.teks)
        X_check = features.transform(check.teks)
        for name, grid in CFG["grid"].items():
            for index, params in enumerate(ParameterGrid(grid)):
                clf = classifier(name, params).fit(X, fit.label)
                pred = clf.predict(X_check)
                column = f"{name}_{index}"
                if column not in predictions:
                    predictions[column] = np.full(len(train), -1, dtype=np.int8)
                predictions[column][j] = pred
                rows.append(dict(model=name, config=config, trial=index, params=json.dumps(params),
                                 fold=fold, n_fit=len(i), n_check=len(j),
                                 macro_f1=f1_score(check.label, pred, average="macro")))
        del X, X_check, features
    assert (held_out > 0).all()
    scores = pd.DataFrame(rows)
    summary = scores.groupby(["model", "trial", "params"], as_index=False).macro_f1.mean()
    summary = summary.sort_values(["model", "macro_f1", "trial"], ascending=[True, False, True])
    best = {r.model: json.loads(r.params) for r in summary.drop_duplicates("model").itertuples()}
    assert all(np.isin(v, [0, 1]).all() for v in predictions.values())
    trace = train[["id_baris", "label"]].assign(fold=held_out, **predictions)
    return scores, summary, best, trace
