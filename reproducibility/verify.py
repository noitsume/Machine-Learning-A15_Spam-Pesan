"""Periksa angka tersimpan tanpa memilih ulang model menggunakan test."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from src.data_preprocessing import load_processed_splits, verify_sha256
from src.feature_engineering import normalisasi_leetspeak_terjaga as normalize
from src.feature_selection import rank_features, rank_models
from src.models import ROOT, FINAL, CFG, load_bundle, predict_shared
from src.robustness import indicators, paired_inputs
from src.uts_reference import SRC, bersihkan, check_splits, load_reference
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


def check_archive(train, val, test, stress, config):
    """Audit arsip UTS tanpa melatih atau menulis ulang satu berkas pun."""
    check_splits(train, val, test)
    pipe = load_reference()
    folder = EXP / "baseline"
    ref = pd.read_csv(SRC / "validasi.csv")
    saved = pd.read_csv(folder / "uts_validation_predictions.csv")
    check_identity(saved, val)
    pd.testing.assert_frame_equal(saved[ref.columns], ref)
    np.testing.assert_array_equal(saved.prediksi, ref.prediksi_uts)
    np.testing.assert_array_equal(saved.prediksi, pipe.predict(val.teks.map(bersihkan)))
    check_counts(val.label.to_numpy(), saved.prediksi.to_numpy(),
                 pd.read_csv(folder / "uts_validation_metrics.csv").iloc[0])
    examples = pd.read_csv(SRC / "prediksi_input_sendiri.csv")
    demo = pd.read_csv(EVAL / "examples.csv")
    assert demo.Pesan.equals(examples.Pesan) and demo.SVM_UTS.equals(examples.Prediksi)
    np.testing.assert_allclose(demo.skor_UTS, examples["Skor SVM"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(demo.skor_UTS, pipe.decision_function(demo.Pesan.map(bersihkan)),
                               atol=1e-10, rtol=0)
    raw = pd.read_csv(EVAL / "uts_original_predictions.csv")
    check_identity(raw, test)
    y, before = test.label.to_numpy(), raw.prediksi.to_numpy()
    np.testing.assert_array_equal(before, pipe.predict(test.teks.map(bersihkan)))
    base = pd.read_csv(EVAL / "uts_original_metrics.csv").iloc[0]
    check_counts(y, before, base)
    natural = pd.read_csv(EVAL / "uts_uas_natural.csv")
    flags = pd.read_csv(EVAL / "original_flags.csv")
    pd.testing.assert_frame_equal(natural.iloc[2:].reset_index(drop=True),
                                  pd.read_csv(EVAL / "natural_subsets.csv"))
    assert list(natural.subset[:2]) == ["indikasi", "tanpa_indikasi"]
    for r in natural.iloc[:2].itertuples():
        mask = flags.flag.to_numpy() == (r.subset == "indikasi")
        check_counts(y[mask], before[mask], r)
    inputs = pd.read_csv(EVAL / "stress_inputs.csv").set_index(["seed", "condition"])
    archive = pd.read_csv(EVAL / "uts_stress_by_seed.csv").set_index(["seed", "condition"])
    stored = pd.read_csv(EVAL / "uts_stress_predictions.csv")
    params = CFG["stress"]
    assert len(archive) == len(inputs) == len(params["seeds"]) * len(params["conditions"])
    assert archive.index.is_unique and inputs.index.is_unique
    assert len(stored) == len(test) * len(archive)
    for seed in params["seeds"]:
        texts = paired_inputs(test, seed, params)
        for cond in params["conditions"]:
            r = archive.loc[seed, cond]
            content = texts[cond].to_csv(index=False, header=False, lineterminator="\n").encode()
            assert r.sha256 == inputs.loc[(seed, cond), "sha256"] == hashlib.sha256(content).hexdigest()
            part = stored[(stored.seed == seed) & (stored.condition == cond)]
            check_identity(part, test)
            pred = part.prediksi.to_numpy()
            check_counts(y, pred, r)
            stats = paired_metrics(y, before, pred, texts.words_changed.gt(0).to_numpy())
            np.testing.assert_allclose(r[list(stats)].to_numpy(dtype=float), list(stats.values()),
                                       rtol=0, atol=1e-12)
    table = pd.read_csv(OUT / "tables/uts_uas_accuracy_pct.csv", index_col=0)
    assert list(table.index) == ["asli", *params["conditions"]]
    assert list(table.columns) == ["SVM UTS (arsip)", *NAMES]
    original = pd.read_csv(EVAL / "original_metrics.csv").query("config == @config").set_index("model")
    clean = [base.accuracy, *original.loc[NAMES, "accuracy"]]
    np.testing.assert_allclose(table.loc["asli"], np.array(clean)*100, atol=1e-10, rtol=0)
    old = archive.groupby(level="condition").accuracy.mean()
    new = stress[stress.config == config].groupby(["condition", "model"]).accuracy.mean().unstack()
    for cond in params["conditions"]:
        acc = [old.loc[cond], *new.loc[cond, NAMES]]
        np.testing.assert_allclose(table.loc[cond], np.array(acc)*100, atol=1e-10, rtol=0)
    print("SVM UTS asli, validasi, contoh manual, test dan 12 set masukan bersama cocok.")


def check_dots(raw, stress):
    """Periksa pembanding A/D, jumlah yang lolos dan rekonstruksi dua contoh."""
    folder = EVAL / "dot_diagnostics"
    clean = raw[raw.config == "F2"].set_index("id_baris")
    dots = stress[(stress.config == "F2") & (stress.condition == "dot")]
    seeds = CFG["stress"]["seeds"]
    models = ["LinearSVC", "LightGBM"]
    common = (clean.label == 1) & clean[models].eq(1).all(axis=1)
    controls = pd.read_csv(folder / "block_inputs.csv").set_index(["seed", "model", "source"])
    records = pd.read_csv(folder / "common_losses.csv")
    recovered = pd.read_csv(folder / "recovered.csv")
    restored = pd.read_csv(folder / "restore_components.csv")
    shuffle = pd.read_csv(folder / "lexical_shuffle.csv")
    codes = ["AAA", "AAD", "ADA", "ADD", "DAA", "DAD", "DDA", "DDD"]
    assert len(controls) == len(seeds)*len(models)*len(codes) and controls.index.is_unique
    assert len(recovered) == 2*len(controls)
    for seed in seeds:
        dot = dots[dots.seed == seed].set_index("id_baris")
        trace = records[records.seed == seed].set_index("id_baris")
        missed = common & dot[models].eq(0).any(axis=1)
        np.testing.assert_array_equal(trace.index, clean.index[missed])
        for model in models:
            for source, frame in [("AAA", clean), ("DDD", dot)]:
                r = controls.loc[seed, model, source]
                check_counts(clean.label.to_numpy(), frame[model].to_numpy(), r)
                assert r.shared_tp == common.sum()
                assert r.shared_lost == (common & frame[model].eq(0)).sum()
                np.testing.assert_array_equal(trace[model+"_"+source], frame.loc[trace.index, model])
            base = controls.loc[seed, model, "DDD"]
            changes = restored[(restored.seed == seed) & (restored.model == model)]
            assert len(changes) == changes.intervention.nunique() == 10
            assert changes.original_common_lost.eq(base.shared_lost).all()
            assert (base.shared_lost - changes.rescued + changes.newly_lost == changes.common_lost).all()
            perm = shuffle[(shuffle.seed == seed) & (shuffle.model == model)]
            assert len(perm) == perm.feature.nunique() == 11
            assert (perm.fp + perm.fn - base.fp - base.fn == perm.extra_errors).all()
            lost = trace[model+"_DDD"].eq(0)
            other = next(m for m in models if m != model)
            for group, mask in [("all_common_losses", lost),
                                ("only_this_model_lost", lost & trace[other+"_DDD"].eq(1))]:
                sub = recovered[(recovered.seed == seed) & (recovered.model == model)
                                & (recovered.group == group)].set_index("source")
                assert sub.index.is_unique and set(sub.index) == set(codes)
                assert sub.lost.eq(mask.sum()).all()
                for code in codes:
                    assert sub.loc[code,"restored"] == trace.loc[mask, model+"_"+code].sum()

    terms = pd.read_csv(folder / "svm_terms.csv")
    trees = pd.read_csv(folder / "tree_paths.csv")
    cases = pd.read_csv(folder / "cases.csv").set_index("id_baris")
    single = pd.read_csv(folder / "restore_cases.csv")
    assert set(cases.index) == set(single.id_baris) == {25801, 14044}
    first = dots[dots.seed == seeds[0]].set_index("id_baris")
    for idx, case in cases.iterrows():
        t = terms[terms.id_baris == idx].set_index("feature")
        paths = trees[trees.id_baris == idx]
        assert len(paths) == paths.tree.nunique() == 100
        changed = paths.leaf_clean != paths.leaf_dot
        assert changed.sum() == case.trees_changed
        assert changed.equals(paths.first_divergence.notna())
        assert changed.equals((paths.clean_value <= paths.threshold) != (paths.dot_value <= paths.threshold))
        for state, pred in [("clean", clean), ("dot", first)]:
            np.testing.assert_allclose(t[state], t.weight*t["x_"+state], atol=1e-7)
            svm = case.intercept + t[state].sum()
            lgb = paths[state].sum()
            np.testing.assert_allclose([svm,lgb], case[[state+"_svm",state+"_lgbm"]], atol=1e-10)
            np.testing.assert_array_equal([svm>0, lgb>0], pred.loc[idx,models])
        local = single[(single.id_baris == idx) & (single.model == "LinearSVC")].set_index("intervention")
        for token in ["de","detail"]:
            delta = t.delta.get("kata|"+token, 0.0)
            np.testing.assert_allclose(local.loc["kata_"+token,"restored"], case.dot_svm-delta, atol=1e-10)
    print("Jejak sisipan titik cocok dengan prediksi per ID, bobot SVM dan nilai daun LightGBM.")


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

    assert set(NAMES)=={"LinearSVC","LogisticRegression","LightGBM"}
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
    check_identity(folds, train)
    assert folds.groupby(train.kelompok).fold.nunique().max()==1
    cv = pd.read_csv(tuning/"fold_scores.csv")
    assert len(cv)==27 and set(cv.model)==set(NAMES)
    assert cv.groupby(["model","trial"]).fold.nunique().eq(3).all()
    assert cv.n_fit.add(cv.n_check).eq(len(train)).all()
    details = pd.read_csv(tuning / "fold_metrics.csv")
    assert len(details) == len(cv)
    for idx, r in enumerate(cv.itertuples()):
        subset = folds[folds.fold == r.fold]
        assert len(subset) == r.n_check
        predicted = subset[f"{r.model}_{r.trial}"].to_numpy()
        record = details.iloc[idx]
        assert (record.model, record.params, record.fold) == (r.model, r.params, r.fold)
        check_counts(subset.label.to_numpy(), predicted, record)
        assert abs(record.macro_f1 - r.macro_f1) < 1e-12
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
            demo = pd.read_csv(EVAL / "examples.csv")
            example_pred = predict_shared(bundle, demo.Pesan.map(bersihkan))
            for name in NAMES:
                np.testing.assert_array_equal(repeated[name],clean[k][name])
                np.testing.assert_array_equal(np.where(example_pred[name], "Spam", "Ham"), demo[name])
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
    check_archive(train, val, test, per_seed, config)
    check_dots(raw, stress)
