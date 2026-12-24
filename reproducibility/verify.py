"""Periksa angka tersimpan tanpa memilih ulang model menggunakan test."""
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data_preprocessing import load_processed_splits, verify_sha256
from src.feature_engineering import normalisasi_leetspeak_terjaga as normalize
from src.feature_selection import rank_features, rank_models
from src.models import ROOT, FINAL, CFG, load_bundle, predict_shared
from src.robustness import indicators
from src.experiment import paired_metrics

EXP = ROOT / "experiments"
OUT = ROOT / "results"
EVAL = OUT / "evaluation"
NAMES = list(CFG["initial"])


def check_counts(y, pred, record):
    """Hitung langsung dari label. Makro F1 dibandingkan dengan scikit-learn."""
    assert len(y) == record.n == record.tp + record.tn + record.fp + record.fn
    assert np.isin(pred, [0, 1]).all()
    assert ((y == 1) & (pred == 1)).sum() == record.tp
    assert ((y == 0) & (pred == 0)).sum() == record.tn
    assert ((y == 0) & (pred == 1)).sum() == record.fp
    assert ((y == 1) & (pred == 0)).sum() == record.fn
    np.testing.assert_allclose([record.accuracy,record.macro_f1,record.recall_spam],
                               [(y==pred).mean(), f1_score(y,pred,average="macro"),
                                record.tp/(record.tp+record.fn)],rtol=0,atol=1e-12)


def check_identity(frame, expected):
    np.testing.assert_array_equal(frame[["id_baris","label"]], expected[["id_baris","label"]])
    assert frame.id_baris.is_unique


def audit():
    if not __debug__:
        raise RuntimeError("Jalankan tanpa flag -O.")
    train, val, test = load_processed_splits()
    d = pd.concat([train,val,test],ignore_index=True)
    assert d.id_baris.is_unique and d.teks.str.casefold().is_unique
    assert d.groupby("kelompok").split.nunique().max() == 1
    normal = d.teks.map(normalize).str.lower()
    assert d.groupby(normal).kelompok.nunique().max() == 1
    original_test = pd.read_csv(ROOT / "data/raw/pembagian_awal.csv").query("split=='test'")
    assert set(original_test.id_baris)==set(test.id_baris)
    ids = list(d.id_baris)
    for file in ["baris_dikeluarkan", "pola_lintas_split_dikeluarkan", "karantina_normalisasi"]:
        ids.extend(pd.read_csv(ROOT / f"data/processed/{file}.csv").id_baris)
    assert sorted(ids)==list(range(67010))
    print("Semua ID mentah terlacak. Tidak ada irisan pola atau teks hasil normalisasi.")

    assert set(NAMES)=={"LinearSVC","ComplementNB","LightGBM"}
    feats = EXP / "feature_experiments"
    ab = pd.read_csv(feats / "ablation.csv")
    all_pred = pd.read_csv(feats / "predictions.csv")
    for r in ab.itertuples():
        sub = all_pred[all_pred.config==r.config]
        check_identity(sub,val)
        check_counts(val.label.to_numpy(), sub[r.model].to_numpy(), r)
    tuning = EXP / "hyperparameter_tuning"
    best = json.loads((tuning/"best.json").read_text())
    assert rank_features(ab).iloc[0].config==best["config"]
    folds = pd.read_csv(tuning/"fold_ids.csv")
    assert folds.id_baris.equals(train.id_baris)
    assert folds.groupby(train.kelompok).fold.nunique().max()==1
    cv = pd.read_csv(tuning/"fold_scores.csv")
    assert len(cv)==27 and set(cv.model)==set(NAMES)
    assert cv.groupby(["model","trial"]).fold.nunique().eq(3).all()
    assert cv.n_fit.add(cv.n_check).eq(len(train)).all()
    means=cv.groupby(["model","trial","params"],as_index=False).macro_f1.mean()
    means=means.sort_values(["model","macro_f1","trial"],ascending=[True,False,True])
    pd.testing.assert_frame_equal(means.reset_index(drop=True),pd.read_csv(tuning/"grid.csv"))
    assert best["params"]=={r.model:json.loads(r.params) for r in means.drop_duplicates("model").itertuples()}
    comp = EXP / "model_comparison"
    rank = pd.read_csv(comp/"ranking.csv")
    pred = pd.read_csv(comp/"validation_predictions.csv")
    check_identity(pred,val)
    assert set(rank.model)==set(NAMES)
    for r in rank.itertuples():
        check_counts(val.label.to_numpy(),pred[r.model].to_numpy(),r)
    info=json.loads((ROOT/"models/model_config.json").read_text())
    winner=info["model"]
    config=info["config"]
    assert winner==rank_models(rank).iloc[0].model and info["params"]==best["params"][winner]
    assert config==best["config"] and info["train_rows"]==len(train)
    print("Tiga kandidat, 27 fit CV dan keputusan validasi cocok.",winner,config)

    raw = pd.read_csv(EVAL/"original_predictions.csv")
    scores = pd.read_csv(EVAL/"original_metrics.csv")
    flags = pd.read_csv(EVAL/"original_flags.csv")
    check_identity(flags,test)
    pd.testing.assert_frame_equal(flags.iloc[:,2:],indicators(test.teks))
    assert len(raw)==3*len(test) and len(scores)==9
    y=test.label.to_numpy()
    clean={}
    for k in CFG["feature_sets"]:
        part=raw[raw.config==k]
        check_identity(part,test)
        clean[k]={name: part[name].to_numpy() for name in NAMES}
        bundle=load_bundle(k,info)
        assert set(bundle[1])==set(NAMES)
        for name,clf in bundle[1].items():
            for attr,value in best["params"][name].items():
                assert clf.get_params()[attr]==value
        if k==config:
            repeated=predict_shared(bundle,test.teks)
            for name in NAMES:
                np.testing.assert_array_equal(repeated[name],clean[k][name])
    for r in scores.itertuples():
        check_counts(y,clean[r.config][r.model],r)
    verify_sha256(FINAL,info["sha256"])
    np.testing.assert_array_equal(joblib.load(FINAL).predict(test.teks),clean[config][winner])
    subsets=pd.read_csv(EVAL/"natural_subsets.csv")
    assert len(subsets)==6
    for r in subsets.itertuples():
        mask=flags.flag.to_numpy()==(r.subset=="indikasi")
        check_counts(y[mask],clean[config][r.model][mask],r)
    cases=pd.read_csv(OUT/"error_analysis/original_errors.csv")
    for name in NAMES:
        ids=test.loc[clean[config][name]!=y,"id_baris"]
        assert list(ids)==list(cases.loc[cases.model==name,"id_baris"])
    imp=pd.read_csv(OUT/"tables/permutation.csv")
    np.testing.assert_allclose(imp.base,f1_score(y,clean[config][winner],average="macro"))
    np.testing.assert_allclose(imp.base-imp.shuffled,imp.drop_macro_f1,atol=1e-12)
    print("Model tersimpan, tiga prediksi utama dan subset asli cocok.")

    stress=pd.read_csv(EVAL/"stress_predictions.csv")
    groups=["config","seed","condition"]
    per_seed=pd.read_csv(EVAL/"stress_by_seed.csv")
    rows=per_seed.set_index(groups+["model"])
    assert len(stress)==36*len(test) and len(rows)==108 and rows.index.is_unique
    for key,frame in stress.groupby(groups):
        check_identity(frame,test)
        changed=frame.words_changed.to_numpy()>0
        for name in NAMES:
            r=rows.loc[(*key,name)]
            after=frame[name].to_numpy()
            check_counts(y,after,r)
            stats=paired_metrics(y,clean[key[0]][name],after,changed)
            np.testing.assert_allclose(r[list(stats)],list(stats.values()),rtol=0,atol=1e-12)
    assert stress.groupby(["seed","id_baris"]).words_changed.nunique().max()==1
    indexes=["config","model","condition"]
    summary=per_seed.drop(columns="seed").groupby(indexes).mean()
    stored=pd.read_csv(EVAL/"stress_mean.csv").set_index(indexes).sort_index()
    pd.testing.assert_frame_equal(summary,stored[summary.columns],check_dtype=False,atol=1e-12,rtol=1e-12)
    print("Seluruh hitungan asli dan 108 hasil stress test cocok dengan prediksi per ID.")
