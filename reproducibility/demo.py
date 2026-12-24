"""Hitung hasil langsung dari prediksi per ID tanpa pelatihan ulang."""
from pathlib import Path
import argparse
import json
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preprocessing import load_processed_splits
from src.feature_engineering import normalisasi_leetspeak_terjaga
from src.robustness import variants

CFG = json.loads((ROOT / "reproducibility/experiment_config.json").read_text())
STRESS = CFG["stress"]
INFO = json.loads((ROOT / "models/model_config.json").read_text())
EVAL = ROOT / "results/evaluation"


def read_choices():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["original", *STRESS["conditions"]], default="original")
    parser.add_argument("--seed", type=int, choices=STRESS["seeds"], default=STRESS["seeds"][0])
    parser.add_argument("--config", choices=CFG["feature_sets"], default=INFO["config"])
    parser.add_argument("--subset", choices=["all","flag","clear"], default="all")
    parser.add_argument("--id", type=int, help="Tampilkan teks dan prediksi satu ID test")
    return parser.parse_args()


def main(args):
    original = pd.read_csv(EVAL/"original_predictions.csv")
    original = original[original.config==args.config].set_index("id_baris")
    generated = args.condition != "original"
    if generated:
        all_pred = pd.read_csv(EVAL/"stress_predictions.csv")
        result = all_pred[(all_pred.seed==args.seed) & (all_pred.config==args.config) &
                          (all_pred.condition==args.condition)].set_index("id_baris")
    else:
        result = original
    assert result.index.equals(original.index) and result.label.equals(original.label)
    if args.subset!="all":
        flags=pd.read_csv(EVAL/"original_flags.csv").set_index("id_baris")
        result=result.loc[flags.flag==(args.subset=="flag")]
        original=original.loc[result.index]
    print(args.config,args.condition,args.subset,len(result),"SMS")
    if generated:
        print("Seed",args.seed,"SMS berubah",result.words_changed.gt(0).sum())
    print("Pilihan dari validasi asli",INFO["model"],INFO["config"])
    y = result.label
    for name in CFG["initial"]:
        z = result[name]
        old = original[name]
        tp,tn=((y==1)&(z==1)).sum(),((y==0)&(z==0)).sum()
        fp,fn=((y==0)&(z==1)).sum(),((y==1)&(z==0)).sum()
        f1_spam=2*tp/(2*tp+fp+fn)
        f1_ham=2*tn/(2*tn+fp+fn)
        print(f"\n{name}   TN {tn}   FP {fp}   FN {fn}   TP {tp}")
        print(f"Akurasi ({tn}+{tp})/{len(y)} = {(tn+tp)/len(y):.3%}")
        print(f"Recall spam {tp}/{tp+fn} = {tp/(tp+fn):.3%}")
        print(f"Macro-F1 ({f1_ham:.6f}+{f1_spam:.6f})/2 = {(f1_ham+f1_spam)/2:.6f}")
        if generated:
            missed=((y==1)&(old==0)).sum()
            lost=((y==1)&(old==1)&(z==0)).sum()
            recovered=((y==1)&(old==0)&(z==1)).sum()
            print(f"FN awal {missed} + baru lolos {lost} - pulih {recovered} = {fn}")
    if args.id is not None:
        if args.id not in result.index:
            raise SystemExit("ID tidak ada pada bagian test yang dipilih.")
        text=load_processed_splits(ROOT)[2].set_index("id_baris").loc[args.id,"teks"]
        print("\nID",args.id,"label",y.loc[args.id],"(0 ham, 1 spam)")
        print("Asli",text)
        if generated:
            v=variants(text,args.id,args.seed,STRESS["word_probability"])
            text=v[args.condition]
            print("Gangguan",text)
        if args.config!="F0":
            print("Input TF-IDF",normalisasi_leetspeak_terjaga(text).lower())
        for name in CFG["initial"]:
            print(name,original.loc[args.id,name],"->",result.loc[args.id,name])


if __name__=="__main__":
    main(read_choices())
