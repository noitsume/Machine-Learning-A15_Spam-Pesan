"""Tiap baris prediksi mengacu ke satu id_baris dan satu model."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import confusion_matrix, f1_score

from .feature_engineering import get_feature_group_slices

TEXT = {"clean": "teks_clean", "light": "teks_evasion_light", "medium": "teks_evasion_medium"}


def predict_pairs(pairs, models):
    """Semua model menerima urutan dan isi SMS yang sama."""
    rows = []
    for name, model in models.items():
        part = pairs[["id_baris", "label"]].assign(model=name)
        for level, column in TEXT.items():
            part[level] = model.predict(pairs[column])
        rows.append(part)
    return pd.concat(rows, ignore_index=True)


def metrics(y, pred):
    """Kelas positif = spam. Empat hitungan menjelaskan setiap metrik."""
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n = tn + fp + fn + tp
    f1_spam = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_ham = 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(n=n, tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp + tn) / n,
                precision_spam=tp / max(tp + fp, 1), recall_spam=tp / max(tp + fn, 1),
                f1_spam=f1_spam, f1_ham=f1_ham, macro_f1=(f1_spam + f1_ham) / 2)


def summarize(predictions):
    """Hitung spam yang tadinya tertangkap lalu lolos dan arah sebaliknya."""
    rows = []
    for name, d in predictions.groupby("model", sort=False):
        assert d.id_baris.is_unique
        base = metrics(d.label, d.clean)
        spam = d.label.eq(1)
        for level in TEXT:
            m = metrics(d.label, d[level])
            lost = (spam & d.clean.eq(1) & d[level].eq(0)).sum()
            recovered = (spam & d.clean.eq(0) & d[level].eq(1)).sum()
            assert m["fn"] == base["fn"] + lost - recovered
            rows.append(dict(model=name, level=level, **m,
                             drop_accuracy_pp=100 * (base["accuracy"] - m["accuracy"]),
                             spam_lost=lost, spam_recovered=recovered, caught_clean=base["tp"],
                             lost_rate=lost / base["tp"] if base["tp"] else np.nan))
    return pd.DataFrame(rows)


def errors(predictions, pairs, model):
    """Simpan semua kesalahan dan konteksnya, termasuk kesalahan sebelum samaran."""
    d = predictions.loc[predictions.model.eq(model)].merge(
        pairs, on=["id_baris", "label"], validate="1:1")
    rows = []
    for level, column in TEXT.items():
        wrong = d.loc[d.label != d[level]]
        cases = wrong[["id_baris", "label", "teks_clean", "clean"]].assign(
            level=level, text=wrong[column], pred=wrong[level],
            error=np.where(wrong.label == 1, "FN", "FP"), new_error=wrong.clean == wrong.label)
        rows.append(cases)
    return pd.concat(rows, ignore_index=True)


def permutation_groups(pipeline, pairs, repeats, seed):
    """Acak baris satu blok fitur, tahan blok lain dan label tetap."""
    features, clf = pipeline.steps[0][1], pipeline.steps[1][1]
    X = features.transform(pairs.teks_clean)
    y = pairs.label
    groups = get_feature_group_slices(features)
    assert sum(s.stop - s.start for s in groups.values()) == X.shape[1]
    blocks = {name: X[:, cols] for name, cols in groups.items()}
    base = f1_score(y, clf.predict(X), average="macro")
    rng = np.random.default_rng(seed)
    results = []
    for repeat in range(1, repeats + 1):
        order = rng.permutation(len(y))
        for group in blocks:
            shuffled = hstack([block[order] if key == group else block
                               for key, block in blocks.items()], format="csr")
            score = f1_score(y, clf.predict(shuffled), average="macro")
            results.append(dict(group=group, repeat=repeat, base=base, shuffled=score,
                                drop_macro_f1=base - score))
    return pd.DataFrame(results)
