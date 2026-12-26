"""Urutan notebook 09. Hanya inferensi, tidak ada fit atau seleksi."""
import hashlib

import joblib
import numpy as np
import pandas as pd

from .data_preprocessing import load_raw_dataset, verify_sha256
from .evaluation import metrics, permutation_groups
from .models import ROOT, FINAL, CFG, load_bundle, predict_shared
from .robustness import indicators, paired_inputs
from .uts_reference import bersihkan, load_reference
from .visualization import original_figure, stress_figure

OUT = ROOT / "results"
EVAL = OUT / "evaluation"
TABLE = OUT / "tables"
ERROR = OUT / "error_analysis"
STRESS = CFG["stress"]


def original_test(test, info):
    """Hitung pola tanpa melihat prediksi. Tidak ada baris test yang disaring."""
    raw, _ = load_raw_dataset(ROOT / "data/raw/super_sms_dataset.csv")
    raw_flags = indicators(raw.SMSes)
    flags = indicators(test.teks)
    counts = []
    for scope, group in [("raw", raw_flags), ("test", flags)]:
        counts.append(dict(scope=scope, n=len(group), **group.sum().to_dict()))
    pd.DataFrame(counts).to_csv(TABLE / "indicators.csv", index=False)
    test[["id_baris", "label"]].join(flags).to_csv(EVAL / "original_flags.csv", index=False)

    rows, parts, groups, errors = [], [], [], []
    for config in CFG["feature_sets"]:
        decisions = predict_shared(load_bundle(config, info), test.teks)
        parts.append(test[["id_baris", "label"]].assign(config=config, **decisions))
        for name, pred in decisions.items():
            rows.append(dict(config=config, model=name, **metrics(test.label, pred)))
            if config != info["config"]:
                continue
            for subset, mask in [("indikasi", flags.flag), ("tanpa_indikasi", ~flags.flag)]:
                y = test.loc[mask, "label"]
                groups.append(dict(model=name, subset=subset, n_spam=y.sum(),
                                   **metrics(y, pred[mask])))
            wrong = test.label.ne(pred)
            cases = test.loc[wrong, ["id_baris", "label"]].assign(
                model=name, prediction=pred[wrong], flag=flags.flag[wrong],
                error=np.where(test.label[wrong] == 1, "FN", "FP"))
            errors.append(cases)

    pd.concat(parts, ignore_index=True).to_csv(EVAL / "original_predictions.csv", index=False)
    scores = pd.DataFrame(rows)
    scores.to_csv(EVAL / "original_metrics.csv", index=False)
    subsets = pd.DataFrame(groups)
    subsets.to_csv(EVAL / "natural_subsets.csv", index=False)
    cases = pd.concat(errors, ignore_index=True)
    cases.to_csv(ERROR / "original_errors.csv", index=False)
    cases.groupby(["model","flag","error"]).size().rename("n").to_csv(ERROR / "summary.csv")
    original_figure(scores[scores.config == info["config"]], OUT / "figures/02_original.png")
    return scores, subsets


def interpret(test, info):
    verify_sha256(FINAL, info["sha256"])
    pipeline = joblib.load(FINAL)
    imp = permutation_groups(pipeline, test, CFG["permutation_repeats"], CFG["seed"])
    imp.to_csv(TABLE / "permutation.csv", index=False)
    return imp


def paired_metrics(y, before, after, changed):
    """Bedakan spam baru lolos, spam pulih dan perubahan FP."""
    spam = y == 1
    lost = (spam & (before == 1) & (after == 0)).sum()
    recovered = (spam & (before == 0) & (after == 1)).sum()
    new_fp = (~spam & (before == 0) & (after == 1)).sum()
    fixed_fp = (~spam & (before == 1) & (after == 0)).sum()
    m = metrics(y, after)
    assert m["fn"] == (spam & (before == 0)).sum() + lost - recovered
    assert m["fp"] == (~spam & (before == 1)).sum() + new_fp - fixed_fp
    assert np.array_equal(after[~changed], before[~changed])
    return dict(**m, changed=changed.sum(), changed_accuracy=(after[changed] == y[changed]).mean(),
                lost=lost, recovered=recovered, new_fp=new_fp, fixed_fp=fixed_fp,
                flip=(before != after).sum(), drop_pp=100*((before == y).mean()-m["accuracy"]))


def duels(y, decisions):
    """Bandingkan kesalahan berpasangan di SMS yang sama, per lawan LightGBM."""
    good = decisions["LightGBM"] == y
    for other in ["LinearSVC", "LogisticRegression"]:
        right = decisions[other] == y
        yield dict(other=other, only_lgbm_correct=(good & ~right).sum(),
                   only_other_correct=(~good & right).sum(), both_wrong=(~good & ~right).sum(),
                   both_correct=(good & right).sum())


def stress_test(test, info):
    """Seluruh kandidat, seluruh seed dan konfigurasi tetap disimpan."""
    clean = pd.read_csv(EVAL / "original_predictions.csv")
    bundles = {k: load_bundle(k, info) for k in CFG["feature_sets"]}
    original = {k: clean[clean.config == k].reset_index(drop=True) for k in bundles}
    y = test.label.to_numpy()
    records, pairs, parts, inputs = [], [], [], []
    # Satu rangkaian masukan untuk semua model. Artefak lama tidak ikut seleksi UAS.
    archive = load_reference()
    before_uts = archive.predict(test.teks.map(bersihkan))
    base = test[["id_baris", "label"]].assign(prediksi=before_uts)
    base.to_csv(EVAL / "uts_original_predictions.csv", index=False)
    pd.DataFrame([metrics(y, before_uts)]).to_csv(EVAL / "uts_original_metrics.csv", index=False)
    history, history_pred = [], []
    for seed in STRESS["seeds"]:
        variants = paired_inputs(test, seed, STRESS)
        changed = variants.words_changed.gt(0).to_numpy()
        print("Seed", seed, "SMS berubah", changed.sum(), flush=True)
        for condition in STRESS["conditions"]:
            messages = variants[condition]
            content = messages.to_csv(index=False, header=False, lineterminator="\n").encode()
            inputs.append(dict(seed=seed, condition=condition, n=len(y), changed=changed.sum(),
                               changed_spam=(changed & (y == 1)).sum(),
                               words=variants.words_changed.sum(),
                               sha256=hashlib.sha256(content).hexdigest()))
            after_uts = archive.predict(messages.map(bersihkan))
            history.append(dict(seed=seed, condition=condition, sha256=inputs[-1]["sha256"],
                                **paired_metrics(y, before_uts, after_uts, changed)))
            history_pred.append(test[["id_baris", "label"]].assign(
                seed=seed, condition=condition, prediksi=after_uts))
            for config, bundle in bundles.items():
                key = dict(config=config, seed=seed, condition=condition)
                # Satu artefak fitur per konfigurasi, satu input untuk tiga model.
                decisions = predict_shared(bundle, messages)
                parts.append(test[["id_baris", "label"]].assign(
                    **key, words_changed=variants.words_changed, **decisions))
                for name, after in decisions.items():
                    before = original[config][name].to_numpy()
                    result = paired_metrics(y, before, after, changed)
                    records.append(dict(**key, model=name, **result))
                pairs.extend(dict(**key, **duel) for duel in duels(y, decisions))

    pd.DataFrame(inputs).to_csv(EVAL / "stress_inputs.csv", index=False)
    pd.DataFrame(history).to_csv(EVAL / "uts_stress_by_seed.csv", index=False)
    pd.concat(history_pred, ignore_index=True).to_csv(EVAL / "uts_stress_predictions.csv", index=False)
    demo = pd.read_csv(ROOT / "experiments/baseline/uts_examples.csv")
    demo = demo.rename(columns={"prediksi": "SVM_UTS", "skor": "skor_UTS"})
    for name, pred in predict_shared(bundles[info["config"]], demo.Pesan.map(bersihkan)).items():
        demo[name] = np.where(pred, "Spam", "Ham")
    demo.to_csv(EVAL / "examples.csv", index=False)
    pd.concat(parts, ignore_index=True).to_csv(EVAL / "stress_predictions.csv", index=False)
    pd.DataFrame(pairs).to_csv(EVAL / "paired_comparison.csv", index=False)
    scores = pd.DataFrame(records)
    scores.to_csv(EVAL / "stress_by_seed.csv", index=False)
    keys = ["config", "model", "condition"]
    by = scores.drop(columns="seed").groupby(keys, sort=False)
    summary = by.mean(numeric_only=True)
    summary["min_accuracy"] = by.accuracy.min()
    summary["max_accuracy"] = by.accuracy.max()
    summary = summary.reset_index()
    summary.to_csv(EVAL / "stress_mean.csv", index=False)
    stress_figure(summary[summary.config == info["config"]], OUT / "figures/03_stress.png")
    return summary
