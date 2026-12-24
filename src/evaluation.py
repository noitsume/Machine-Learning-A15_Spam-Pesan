"""Tiap baris prediksi mengacu ke satu id_baris dan satu model."""
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.metrics import confusion_matrix, f1_score

from .feature_engineering import get_feature_group_slices

def metrics(y, pred):
    """Kelas positif = spam. Empat hitungan menjelaskan setiap metrik."""
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n = tn + fp + fn + tp
    f1_spam = 2 * tp / max(2 * tp + fp + fn, 1)
    f1_ham = 2 * tn / max(2 * tn + fp + fn, 1)
    return dict(n=n, tn=tn, fp=fp, fn=fn, tp=tp, accuracy=(tp + tn) / n,
                precision_spam=tp / max(tp + fp, 1), recall_spam=tp / max(tp + fn, 1),
                f1_spam=f1_spam, f1_ham=f1_ham, macro_f1=(f1_spam + f1_ham) / 2)


def permutation_groups(pipeline, test, repeats, seed):
    """Acak baris satu blok fitur, tahan blok lain dan label tetap."""
    features, clf = pipeline.steps[0][1], pipeline.steps[1][1]
    X = features.transform(test.teks)
    y = test.label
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
