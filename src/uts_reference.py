"""Milestone 1. Inferensi dengan pipeline asli dari commit 82140d9 tanpa fit."""
import json
import unicodedata
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data_preprocessing import verify_sha256
from .evaluation import metrics

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external/uts"
DEST = ROOT / "experiments/baseline"
MODEL_HASH = "92194bd3517b4758ab14a6c121bf4a6d3dbe4f8758c2a6e4ae17efb2f4fdab58"


def bersihkan(teks):
    # Salinan persis fungsi masukan prediksi dari UTS-Notebook.ipynb.
    return ' '.join(unicodedata.normalize('NFKC', teks).split())


def load_reference():
    path = SRC / "svm_kata_karakter.joblib"
    verify_sha256(path, MODEL_HASH)
    pipe = joblib.load(path)
    params = json.loads((SRC / "konfigurasi.json").read_text())["parameter"]["SVM kata-karakter"]
    assert {k: str(v) for k, v in pipe.get_params().items()} == params
    return pipe


def check_splits(train, val, test):
    old = pd.read_csv(SRC / "split.csv")
    assert old.id_baris.is_unique
    ids = {key: set(group.id_baris) for key, group in old.groupby("split")}
    assert ids["validation"] == set(val.id_baris)
    assert ids["test"] == set(test.id_baris)
    assert set(train.id_baris) < ids["train"]
    removed = sorted(ids["train"] - set(train.id_baris))
    assert len(removed) == 3
    return removed


def opening(val):
    """Ulangi setiap prediksi validasi serta ketujuh contoh asli UTS."""
    pipe = load_reference()
    ref = pd.read_csv(SRC / "validasi.csv")
    assert len(val) == len(ref) == 9955
    frame = val[["id_baris", "label"]].assign(prediksi=pipe.predict(val.teks.map(bersihkan)))
    frame = frame.merge(ref, on=["id_baris", "label"], validate="1:1")
    assert len(frame) == len(val) and frame.prediksi.equals(frame.prediksi_uts)
    scores = pd.DataFrame([metrics(frame.label, frame.prediksi)])
    examples = pd.read_csv(SRC / "prediksi_input_sendiri.csv")
    clean = examples.Pesan.map(bersihkan)
    demo = examples[["Pesan"]].assign(skor=pipe.decision_function(clean),
                                      prediksi=np.where(pipe.predict(clean), "Spam", "Ham"))
    np.testing.assert_allclose(demo.skor, examples["Skor SVM"], rtol=0, atol=1e-10)
    assert demo.prediksi.equals(examples.Prediksi)
    frame.to_csv(DEST / "uts_validation_predictions.csv", index=False)
    scores.to_csv(DEST / "uts_validation_metrics.csv", index=False)
    demo.to_csv(DEST / "uts_examples.csv", index=False)
    return scores, demo
