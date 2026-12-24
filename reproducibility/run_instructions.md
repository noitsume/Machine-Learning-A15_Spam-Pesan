# Menjalankan eksperimen A15

## Persiapan di Windows

Gunakan Python 3.12 64-bit. Perintah berikut mengunduh [repo UAS](https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan) ke folder bernama `IF2116-ML-Project-A15` sesuai contoh penamaan mata kuliah. Jika folder proyek sudah terbuka di PowerShell, mulai dari perintah `python --version`.

```powershell
git clone https://github.com/noitsume/Machine-Learning-A15_Spam-Pesan.git IF2116-ML-Project-A15
cd IF2116-ML-Project-A15
python --version
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

[Paket yang dikunci](../requirements.txt) digunakan untuk instalasi. [environment.txt](environment.txt) mencatat seluruh lingkungan saat eksperimen kelompok, termasuk paket lain. Kedua CSV sumber sudah ada di `data/raw/`. Pertahankan encoding dan akhir baris aslinya agar pemeriksaan SHA-256 lolos.

## Verifikasi model tersimpan

Jalankan dari akar repo yang masih berisi artefak asli kelompok. Gunakan hanya berkas model dari sumber yang Anda percayai. Pemeriksaan ini memuat model tanpa melatihnya ulang, mencocokkan ID dan label, lalu membandingkan setiap keputusan dengan [prediksi acuan](../results/evaluation/final_test_predictions.csv). Tidak ada berkas hasil yang ditulis ulang.

```powershell
@'
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from src.data_preprocessing import load_processed_splits
from src.evaluation import compute_binary_metrics

root = Path.cwd()
config = json.loads((root / "models/model_config.json").read_text(encoding="utf-8"))
model = joblib.load(root / "models/final_model/final_model.joblib")
_, _, test = load_processed_splits(root)
reference = pd.read_csv(root / "results/evaluation/final_test_predictions.csv")
assert np.array_equal(test.id_baris, reference.id_baris)
assert np.array_equal(test.label, reference.label_asli)
assert model.threshold == config["decision_threshold"]
p = model.predict_proba(test.teks.tolist())[:, 1]
for threshold, col in [(0.50, "pred_t05"), (model.threshold, "pred_locked")]:
    pred = (p >= threshold).astype(int)
    assert np.array_equal(pred, reference[col]), f"Prediksi berbeda pada {threshold}"
    scores = compute_binary_metrics(test.label.to_numpy(), pred, p)
    print(f"{len(pred)} cocok | t={threshold:.2f} | Macro-F1={scores['Macro_F1']:.4f} | "
          f"FP={scores['FP']} | FN={scores['FN']}")
'@ | .\.venv\Scripts\python.exe -X utf8 -
```

Keluaran acuan untuk 10.032 SMS uji

```text
10032 cocok | t=0.50 | Macro-F1=0.9939 | FP=26 | FN=32
10032 cocok | t=0.82 | Macro-F1=0.9934 | FP=10 | FN=52
```

## Pelatihan ulang

Gunakan salinan kerja terpisah bila ingin mempertahankan keluaran asli. Notebook menulis ulang hasil per tahap, termasuk model di langkah 08. Buka folder akar di VS Code dengan ekstensi Python dan Jupyter. Pilih kernel `.venv` pada tiap notebook, lalu jalankan **Restart Kernel → Run All** sesuai urutan berikut.

| Langkah | Proses dan keluaran |
| --- | --- |
| [01](../notebooks/01_data_understanding.ipynb) | Periksa hash dan kualitas 67.010 baris sumber. |
| [02](../notebooks/02_eda.ipynb) | Periksa distribusi kelas dan ciri pesan pada data latih. |
| [03](../notebooks/03_preprocessing.ipynb) | Buat pembagian data, cek pemisahan kelompok pesan, uji normalisasi, dan buat pasangan pesan samaran. |
| [04](../notebooks/04_baseline_model.ipynb) | Jalankan prediktor kelas mayoritas dan ComplementNB berbasis kata. Angka UTS dibaca sebagai referensi. |
| [05](../notebooks/05_candidate_models.ipynb) | Bandingkan ComplementNB dan LightGBM dengan TF-IDF kata dan karakter yang sama. |
| [06](../notebooks/06_advanced_experiments.ipynb) | Uji empat konfigurasi fitur dan seleksi χ². |
| [07](../notebooks/07_hyperparameter_tuning.ipynb) | Jalankan 20 percobaan ComplementNB dan 8 percobaan LightGBM di tiga fold data latih. |
| [08](../notebooks/08_model_comparison.ipynb) | Kalibrasi probabilitas dari prediksi di luar fold pelatihan. Pilih ambang dan model pada validasi, lalu simpan keduanya. |
| [09](../notebooks/09_final_model_evaluation.ipynb) | Evaluasi model terkunci pada data uji, periksa TreeSHAP, dan kelompokkan kesalahan. Konfigurasi model mencatat `test_evaluated=true` setelah selesai. |

Langkah 05–08 memerlukan waktu paling lama. [Konfigurasi acuan](experiment_config.json) mencatat eksperimen kelompok. Bandingkan hasil baru di `models/model_config.json` dan `results/evaluation/` dengan acuan tersebut. Pertahankan keputusan model yang dibuat pada validasi saat memeriksa data uji.

## Menyamakan pemilihan fitur lintas CPU

Pada pengujian Windows dengan Python 3.12.4 dan Intel Core i7-11800H, baseline ComplementNB kata menghasilkan Macro-F1 validasi 0,973383 dengan pengaturan bawaan. Setelah menonaktifkan AVX-512 untuk NumPy, daftar 30.000 fitur kata berubah dan skor kembali ke nilai acuan 0,973591. Berkas pembagian data tetap identik. [Konfigurasi NumPy](https://numpy.org/doc/2.1/reference/global_state.html) berlaku saat pustaka pertama kali diimpor.

Untuk mengulangi pengujian pada mesin yang mendukung AVX-512, jalankan blok berikut dalam **PowerShell baru** dari akar salinan kerja setelah instalasi. Pengaturan hanya berlaku untuk sesi terminal ini dan proses turunannya. Pada CPU tanpa AVX-512, lewati baris `NPY_DISABLE_CPU_FEATURES`. Perintah ini menjalankan seluruh sel dan menghasilkan kembali CSV, grafik, konfigurasi, serta model. Output yang tertanam di file notebook tetap berupa catatan asli kelompok.

```powershell
$env:NPY_DISABLE_CPU_FEATURES='AVX512F,AVX512CD,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL'
$env:LOKY_MAX_CPU_COUNT='6'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
$env:PYTHONUTF8='1'
@'
from pathlib import Path
import nbformat
from nbclient import NotebookClient

folder = Path("notebooks").resolve()
files = sorted(folder.glob("*.ipynb"))
assert len(files) == 9
for path in files:
    print("Mulai", path.name, flush=True)
    nb = nbformat.read(path, as_version=4)
    NotebookClient(nb, kernel_name="python3", timeout=3600,
                   allow_errors=False, resources={"metadata": {"path": str(folder)}}).execute()
    print("Selesai", path.name, flush=True)
'@ | .\.venv\Scripts\python.exe -X utf8 -
```

Setelah verifikasi, lihat [18 grafik](../results/figures/), [tabel](../results/tables/) dan [analisis kesalahan](../results/error_analysis/). Grafik tetap tersimpan ketika proses berjalan tanpa jendela tampilan.
