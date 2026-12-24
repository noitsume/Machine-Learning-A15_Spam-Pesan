"""Demo dari CSV. Tanpa training dan tanpa memuat berkas model."""
import argparse
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preprocessing import read_pairs
from src.feature_engineering import normalisasi_leetspeak_terjaga


def demo(split, level, sms_id):
    if split == "validation":
        files = ["experiments/baseline/validation_predictions.csv",
                 "experiments/model_comparison/validation_predictions.csv"]
    else:
        files = ["results/evaluation/test_predictions.csv"]
    data = pd.concat([pd.read_csv(ROOT / file) for file in files])
    pairs = read_pairs(split)
    print(f"{split} | {level} | {len(pairs)} SMS | 0 = ham, 1 = spam")
    for name, d in data.groupby("model", sort=False):
        ham, spam = d.label == 0, d.label == 1
        blocked = d[level] == 1
        tn, fp = (ham & ~blocked).sum(), (ham & blocked).sum()
        fn, tp = (spam & ~blocked).sum(), (spam & blocked).sum()
        lost = (spam & (d.clean == 1) & ~blocked).sum()
        recovered = (spam & (d.clean == 0) & blocked).sum()
        before = (spam & (d.clean == 0)).sum()
        f1_spam = 2*tp / (2*tp + fp + fn)
        f1_ham = 2*tn / (2*tn + fp + fn)
        print(f"\n{name}   TN {tn}   FP {fp}   FN {fn}   TP {tp}")
        print(f"Akurasi     ({tn} + {tp}) / {len(d)} = {(tn+tp)/len(d):.2%}")
        print(f"Recall spam {tp} / {spam.sum()} = {tp/spam.sum():.2%}")
        print(f"Macro-F1    ({f1_ham:.6f} + {f1_spam:.6f}) / 2 = {(f1_ham+f1_spam)/2:.6f}")
        print(f"FN awal {before} + baru lolos {lost} - pulih {recovered} = {fn}")
    if level != "clean":
        def norm(text):
            return normalisasi_leetspeak_terjaga(text).lower()
        original = pairs.teks_clean.map(norm)
        attacked = pairs["teks_evasion_" + level].map(norm)
        changed = pairs["changed_" + level]
        equal = (original == attacked) & changed
        print(f"\nDari {changed.sum()} SMS yang berubah, {equal.sum()} identik kembali "
              "setelah normalisasi dan huruf kecil.")
        if split == "test":
            final = data[~data.model.str.startswith("UTS ")].set_index("id_baris")
            different = pairs.loc[changed & ~equal, "id_baris"]
            wrong = final.index[final[level] != final.label]
            print(f"Teks masih berbeda {len(different)}, salah klasifikasi {len(wrong)}, "
                  f"masuk keduanya {different.isin(wrong).sum()}.")
    if sms_id is not None:
        if sms_id not in pairs.id_baris.values:
            raise SystemExit(f"ID {sms_id} tidak berada pada {split}.")
        row = pairs.set_index("id_baris").loc[sms_id]
        print(f"\nID {sms_id}, label {row.label}")
        print("Asli   ", row.teks_clean)
        print("Ringan ", row.teks_evasion_light)
        print("Sedang ", row.teks_evasion_medium)
        print("Pulih  ", normalisasi_leetspeak_terjaga(row.teks_evasion_medium))
        print(data.loc[data.id_baris == sms_id, ["model","clean","light","medium"]].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--level", choices=["clean", "light", "medium"], default="medium")
    parser.add_argument("--id", type=int, help="Perlihatkan teks dan prediksi satu SMS")
    args = parser.parse_args()
    demo(args.split, args.level, args.id)
