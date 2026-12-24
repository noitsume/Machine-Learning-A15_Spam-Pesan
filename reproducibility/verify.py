"""Audit hasil dari ID dan prediksi. Tidak ada pelatihan model di sini."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from src.data_preprocessing import load_processed_splits, read_pairs, verify_sha256
from src.evaluation import TEXT, summarize, errors
from src.feature_engineering import normalisasi_leetspeak_terjaga
from src.feature_selection import ranking, feature_ranking
from src.models import ROOT, FINAL, CFG, check_uts

EXP = ROOT / "experiments"
OUT = ROOT / "results"


def check_table(pred, pairs, saved):
    """Cek hitungan dari prediksi dan rumus F1 terhadap implementasi pustaka."""
    calculated = summarize(pred)
    pd.testing.assert_frame_equal(calculated, saved, check_dtype=False, atol=1e-12, rtol=1e-12)
    for _, d in pred.groupby("model"):
        np.testing.assert_array_equal(d[["id_baris", "label"]], pairs[["id_baris", "label"]])
    for r in calculated.itertuples():
        d = pred[pred.model == r.model]
        y, p = d.label, d[r.level]
        assert p.isin([0, 1]).all()
        actual = [r.accuracy, r.macro_f1, r.recall_spam, r.precision_spam]
        expected = [(y == p).mean(), f1_score(y, p, average="macro"), recall_score(y, p),
                    precision_score(y, p, zero_division=0)]
        np.testing.assert_allclose(actual, expected, atol=1e-12)


def audit():
    if not __debug__:
        raise RuntimeError("Gunakan Python tanpa -O agar semua pemeriksaan aktif.")
    train, val, test = load_processed_splits()
    all_rows = pd.concat([train, val, test])
    assert all_rows.id_baris.is_unique
    assert all_rows.groupby("kelompok").split.nunique().max() == 1
    assert all_rows.teks.str.casefold().is_unique
    original = "40% 6:15 1GB 500 https://example.org/pr0mo"
    assert normalisasi_leetspeak_terjaga("D1scount " + original) == "Discount " + original
    pairs = read_pairs("validation")
    base = pd.read_csv(EXP / "baseline/validation_predictions.csv")
    check_uts(pairs, base)
    check_table(base, pairs, pd.read_csv(EXP / "baseline/validation_metrics.csv"))
    np.testing.assert_array_equal(val.teks, pairs.teks_clean)
    print("UTS cocok dengan arsip. ID dan pola antarbagian terpisah.")

    feats = EXP / "feature_experiments"
    ablation = pd.read_csv(feats / "ablation.csv")
    pred = pd.read_csv(feats / "predictions.csv")
    for config in CFG["feature_sets"]:
        ref = ablation[ablation.config == config].drop(columns="config").reset_index(drop=True)
        check_table(pred[pred.config == config], pairs, ref)
    tuning = EXP / "hyperparameter_tuning"
    folds = pd.read_csv(tuning / "fold_ids.csv")
    np.testing.assert_array_equal(train.id_baris, folds.id_baris)
    assert folds.groupby(train.kelompok).fold.nunique().max() == 1
    scores = pd.read_csv(tuning / "fold_scores.csv")
    assert len(scores) == 12
    assert scores.groupby(["model", "params"]).fold.nunique().eq(3).all()
    means = scores.groupby(["model", "trial", "params"], as_index=False).macro_f1.mean()
    means = means.sort_values(["model", "macro_f1", "trial"], ascending=[True, False, True])
    pd.testing.assert_frame_equal(means.reset_index(drop=True), pd.read_csv(tuning / "grid.csv"))
    best = json.loads((tuning / "best.json").read_text())
    assert feature_ranking(ablation).iloc[0].config == best["config"]
    for r in means.drop_duplicates("model").itertuples():
        assert json.loads(r.params) == best["params"][r.model]
    comp = EXP / "model_comparison"
    validation = pd.read_csv(comp / "validation_metrics.csv")
    check_table(pd.read_csv(comp / "validation_predictions.csv"), pairs, validation)
    info = json.loads((ROOT / "models/model_config.json").read_text())
    winner = info["model"]
    assert winner == ranking(validation).iloc[0].model
    assert info["params"] == best["params"][winner] and info["config"] == best["config"]
    print("Tiga konfigurasi, 12 fit CV dan keputusan dari validasi cocok.")

    pairs = read_pairs("test")
    np.testing.assert_array_equal(test.teks, pairs.teks_clean)
    np.testing.assert_array_equal(test.label, pairs.label)
    scores = pd.read_csv(OUT / "evaluation/test_metrics.csv")
    pred = pd.read_csv(OUT / "evaluation/test_predictions.csv")
    assert set(pred.model) == {"UTS LR", "UTS SVM", winner}
    check_table(pred, pairs, scores)
    cases = pd.read_csv(OUT / "error_analysis/test_errors.csv", keep_default_na=False)
    pd.testing.assert_frame_equal(cases, errors(pred, pairs, winner))
    imp = pd.read_csv(OUT / "tables/permutation.csv")
    original = scores[(scores.model == winner) & (scores.level == "clean")].iloc[0]
    np.testing.assert_allclose(imp.base, original.macro_f1)
    np.testing.assert_allclose(imp.base - imp.shuffled, imp.drop_macro_f1, atol=1e-12)
    verify_sha256(FINAL, info["sha256"])
    model = joblib.load(FINAL)
    for level, column in TEXT.items():
        np.testing.assert_array_equal(model.predict(pairs[column]), pred[pred.model == winner][level])
    print(scores[["model","level","tn","fp","fn","tp","accuracy","recall_spam","macro_f1"]].to_string(index=False))
    print("Verifikasi lulus. Prediksi pipeline akhir cocok untuk tiga kondisi.")
