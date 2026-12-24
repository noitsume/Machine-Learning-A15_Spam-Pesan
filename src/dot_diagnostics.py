"""Pemeriksaan pasca-evaluasi sisipan titik pada model F2 beku. Tanpa fit atau tuning."""
import hashlib
import itertools
import json

import numpy as np
import pandas as pd
from scipy.sparse import hstack, csr_matrix

from .models import ROOT, CFG, load_bundle
from .feature_engineering import LEXICAL_FEATURE_NAMES, get_feature_group_slices
from .robustness import paired_inputs
from .evaluation import metrics

EVAL = ROOT / "results/evaluation"
OUT = EVAL / "dot_diagnostics"
MODELS = ["LinearSVC", "LightGBM"]
CASES = [25801, 14044]


def raw_scores(matrix, models):
    return {"LinearSVC": models["LinearSVC"].decision_function(matrix),
            "LightGBM": models["LightGBM"].booster_.predict(matrix, raw_score=True, num_threads=4)}


def score_summary(y, scores, original, common):
    pred = scores > 0
    lost = (y == 1) & (original > 0) & ~pred
    return dict(**metrics(y, pred), lost=lost.sum(),
                recovered=((y == 1) & (original <= 0) & pred).sum(),
                shared_tp=common.sum(), shared_lost=(common & ~pred).sum())


def split_trace(tree, a, b, columns):
    """Temukan keputusan pemisah pertama. Semua fitur numerik, tanpa nilai hilang."""
    node = tree
    while "split_index" in node:
        assert node["decision_type"] == "<="
        j, cut = node["split_feature"], node["threshold"]
        left_a, left_b = float(a[j]) <= cut, float(b[j]) <= cut
        if left_a != left_b:
            return dict(first_divergence=columns[j], threshold=cut, clean_value=a[j], dot_value=b[j])
        node = node["left_child" if left_a else "right_child"]
    return {}


def explain_cases(test, features, models, X, Z, slices, before, after):
    """Rekonstruksi skor sampai kontribusi tiap fitur SVM dan nilai tiap daun LightGBM."""
    union = features.transformer_list[0][1].named_steps["tfidf"]
    columns = [kind + "|" + str(term) for kind, vec in union.transformer_list
               for term in vec.get_feature_names_out()]
    columns += ["leksikal|" + term for term in LEXICAL_FEATURE_NAMES]
    assert len(columns) == X.shape[1]
    svc = models["LinearSVC"]
    booster = models["LightGBM"].booster_
    trees = booster.dump_model()["tree_info"]
    terms, paths, details = [], [], []
    for row_id in CASES:
        i = int(np.flatnonzero(test.id_baris.to_numpy() == row_id).item())
        a = X[i].toarray().ravel()
        b = Z[i].toarray().ravel()
        parts = {"id_baris":row_id,"intercept":svc.intercept_[0]}
        for j in np.flatnonzero((a != 0) | (b != 0)):
            w = svc.coef_[0,j]
            terms.append(dict(id_baris=row_id, feature=columns[j], weight=w,
                              x_clean=a[j], x_dot=b[j], clean=w*a[j], dot=w*b[j], delta=w*b[j]-w*a[j]))
        for condition, x, target in [("clean",a,before),("dot",b,after)]:
            total = svc.intercept_[0]
            for kind, sl in slices.items():
                value = x[sl] @ svc.coef_[0,sl]
                parts[condition+"_"+kind] = value
                total += value
            np.testing.assert_allclose(total, target["LinearSVC"][i], atol=1e-7)
            parts[condition+"_svm"] = total

        leaves = booster.predict(np.stack([a,b]), pred_leaf=True, num_threads=4)
        totals = np.zeros(2)
        for k, t in enumerate(trees):
            va, vb = [booster.get_leaf_output(k,int(idx)) for idx in leaves[:,k]]
            totals += [va,vb]
            branch = split_trace(t["tree_structure"], a,b,columns)
            assert bool(branch) == (leaves[0,k] != leaves[1,k])
            paths.append(dict(id_baris=row_id, tree=k, leaf_clean=leaves[0,k], leaf_dot=leaves[1,k],
                              clean=va,dot=vb,delta=vb-va,**branch))
        np.testing.assert_allclose(totals, [before["LightGBM"][i],after["LightGBM"][i]], atol=1e-7)
        parts.update(clean_lgbm=totals[0],dot_lgbm=totals[1],trees_changed=(leaves[0]!=leaves[1]).sum())
        details.append(parts)
    pd.DataFrame(terms).to_csv(OUT/"svm_terms.csv",index=False)
    pd.DataFrame(paths).to_csv(OUT/"tree_paths.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"cases.csv",index=False)


def audit_dots(test):
    """Uji delapan kombinasi blok W, C, L dan pemulihan satu blok pada ID berpasangan."""
    OUT.mkdir(exist_ok=True)
    info = json.loads((ROOT/"models/model_config.json").read_text())
    features, models = load_bundle("F2",info)
    sl = get_feature_group_slices(features)
    assert list(sl) == ["kata","karakter","leksikal"]
    ids, y = test.id_baris.to_numpy(), test.label.to_numpy()
    X = features.transform(test.teks)
    before = raw_scores(X, models)
    good = (y == 1) & (before["LinearSVC"] > 0) & (before["LightGBM"] > 0)
    original = pd.read_csv(EVAL/"original_predictions.csv").query("config == 'F2'")
    attacked = pd.read_csv(EVAL/"stress_predictions.csv").query("config == 'F2' and condition == 'dot'")
    manifest = pd.read_csv(EVAL/"stress_inputs.csv").query("condition == 'dot'").set_index("seed")
    np.testing.assert_array_equal(ids,original.id_baris)
    for model in MODELS:
        np.testing.assert_array_equal(before[model]>0,original[model])
    controls, changes, paths, perm, recovered = [], [], [], [], []
    clean_blocks = [X[:,s] for s in sl.values()]
    for seed in CFG["stress"]["seeds"]:
        print("Audit titik",seed,flush=True)
        inputs = paired_inputs(test,seed,CFG["stress"])["dot"]
        content = inputs.to_csv(index=False,header=False,lineterminator="\n").encode()
        assert hashlib.sha256(content).hexdigest() == manifest.loc[seed,"sha256"]
        check = attacked[attacked.seed==seed]
        np.testing.assert_array_equal(ids,check.id_baris)
        Z = features.transform(inputs)
        after = raw_scores(Z,models)
        for m in MODELS:
            np.testing.assert_array_equal(after[m]>0,check[m])
        if seed == CFG["stress"]["seeds"][0]:
            explain_cases(test,features,models,X,Z,sl,before,after)

        dirty_blocks = [Z[:,s] for s in sl.values()]
        for name, clean, dot in zip(sl,clean_blocks,dirty_blocks):
            original_count = clean.nnz
            keep = clean.multiply(dot).nnz
            changes.append(dict(seed=seed,block=name,n_changed=(np.diff((clean-dot).tocsr().indptr)>0).sum(),
                                active_before=original_count,retained=keep,retention=keep/original_count))
        for j,name in enumerate(LEXICAL_FEATURE_NAMES):
            delta = dirty_blocks[2][:,j]-clean_blocks[2][:,j]
            changes.append(dict(seed=seed,block=name,n_changed=delta.nnz))

        # D = blok dari salinan bertitik, A = blok asli. Urutan kata, karakter, leksikal.
        decisions = {}
        for flags in itertools.product("AD",repeat=3):
            code = "".join(flags)
            blocks = [d if flag=="D" else a for flag,a,d in zip(flags,clean_blocks,dirty_blocks)]
            scores = raw_scores(hstack(blocks,format="csr"),models)
            for m in MODELS:
                if code in ("DDD","AAA"):
                    np.testing.assert_allclose(scores[m],(after if code=="DDD" else before)[m],atol=1e-7)
                controls.append(dict(seed=seed,source=code,model=m,
                                     **score_summary(y,scores[m],before[m],good)))
            decisions[code] = {k:v>0 for k,v in scores.items()}
        for m in MODELS:
            lost = good & ~decisions["DDD"][m]
            other = MODELS[1] if m==MODELS[0] else MODELS[0]
            for group,mask in [("all_common_losses", lost),("only_this_model_lost", lost & decisions["DDD"][other])]:
                for code,preds in decisions.items():
                    recovered.append(dict(seed=seed,group=group,model=m,source=code,
                                          lost=mask.sum(), restored=(mask & preds[m]).sum()))
        # Pertukaran baris dengan urutan yang sama dipakai untuk seluruh kolom dan kedua model.
        order = np.random.default_rng(seed).permutation(len(y))
        lex = dirty_blocks[2].toarray()
        for j,name in enumerate(LEXICAL_FEATURE_NAMES + ["all"]):
            mixed = lex.copy()
            if name=="all":
                mixed = lex[order]
            else:
                mixed[:,j] = lex[order,j]
            scores = raw_scores(hstack([*dirty_blocks[:2],csr_matrix(mixed)],format="csr"),models)
            for m in MODELS:
                perm.append(dict(seed=seed,model=m,feature=name,
                                 extra_errors=((scores[m]>0)!=y).sum()-((after[m]>0)!=y).sum(),
                                 **metrics(y,scores[m]>0)))

        # Catat ID dengan perubahan keputusan atau ketidaksepakatan pada spam semula tertangkap.
        for i in np.flatnonzero(good & ((after["LinearSVC"]<=0)|(after["LightGBM"]<=0))):
            paths.append(dict(id_baris=ids[i],seed=seed,svm_before=before["LinearSVC"][i],
                              svm_after=after["LinearSVC"][i],lgb_before=before["LightGBM"][i],
                              lgb_after=after["LightGBM"][i],
                              **{f"{m}_{code}":int(v[m][i]) for code,v in decisions.items() for m in MODELS}))
    for filename,rows in [("block_inputs",controls),("changed_features",changes),
                          ("lexical_shuffle",perm),("recovered",recovered),("common_losses",paths)]:
        pd.DataFrame(rows).to_csv(OUT/f"{filename}.csv",index=False)
    return pd.DataFrame(controls)


def restore_features(test):
    """Diagnosis eksploratif. Ganti nilai tertentu tanpa menghitung ulang norma fitur lain."""
    info = json.loads((ROOT/"models/model_config.json").read_text())
    features, models = load_bundle("F2", info)
    blocks = features.transformer_list[0][1].named_steps["tfidf"].transformer_list
    word, char = (v.get_feature_names_out() for _, v in blocks)
    W, C = len(word), len(char)
    X = features.transform(test.teks).tocsr()
    base = raw_scores(X,models)
    y = test.label.to_numpy()
    common = (y == 1) & (base["LinearSVC"] > 0) & (base["LightGBM"] > 0)
    # Selisih entri nonnol diklasifikasikan menurut kondisi sebelum dan sesudah.
    rows, details = [], []
    for seed in CFG["stress"]["seeds"]:
        text = paired_inputs(test,seed,CFG["stress"])["dot"]
        Z = features.transform(text).tocsr()
        dot = raw_scores(Z,models)
        changes = (X-Z).tocoo()
        i, j = changes.row, changes.col
        a = np.asarray(X[i,j]).ravel()
        b = np.asarray(Z[i,j]).ravel()
        masks = {}
        for kind, select in [("kata", j < W), ("karakter", (j >= W) & (j < W+C))]:
            masks[kind+"_hilang"] = select & (b==0)
            masks[kind+"_baru"] = select & (a==0)
            masks[kind+"_bobot"] = select & (a!=0) & (b!=0)
        masks["karakter_titik"] = np.isin(j, W+np.flatnonzero(np.char.find(char.astype(str),".")>=0))
        masks["karakter_.co"] = j == W+np.flatnonzero(char==".co").item()
        masks["kata_de"] = j == np.flatnonzero(word=="de").item()
        masks["kata_detail"] = j == np.flatnonzero(word=="detail").item()
        for name, mask in masks.items():
            correction = csr_matrix((changes.data[mask],(i[mask],j[mask])),shape=Z.shape)
            M = (Z+correction).tocsr()
            M.eliminate_zeros()
            restored = raw_scores(M,models)
            for m in MODELS:
                missed = common & (dot[m]<=0)
                pred = restored[m]>0
                rows.append(dict(seed=seed,model=m,intervention=name,rows_changed=len(np.unique(i[mask])),
                                 original_common_lost=missed.sum(),rescued=(missed & pred).sum(),
                                 newly_lost=(common & (dot[m]>0) & ~pred).sum(),
                                 common_lost=(common & ~pred).sum(),**metrics(y,pred)))
                if seed == CFG["stress"]["seeds"][0]:
                    for row_id in CASES:
                        t = int(np.flatnonzero(test.id_baris.to_numpy()==row_id).item())
                        details.append(dict(id_baris=row_id,seed=seed,model=m,intervention=name,
                                            before=base[m][t],dot=dot[m][t],restored=restored[m][t]))
    pd.DataFrame(rows).to_csv(OUT/"restore_components.csv",index=False)
    pd.DataFrame(details).to_csv(OUT/"restore_cases.csv",index=False)
    return pd.DataFrame(rows)
