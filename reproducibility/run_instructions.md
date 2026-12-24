# Menjalankan proyek A15

Gunakan terminal di folder yang berisi `README.md` dan `requirements.txt`. Data, pasangan SMS dan model UTS sudah tersedia. Python 3.12 64-bit diuji di Windows.

## 1. Siapkan lingkungan sekali saja

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Jika menggunakan uv, jalankan `uv venv --python 3.12 .venv` lalu `uv pip install --python .venv/Scripts/python.exe -r requirements.txt`. Di Linux atau macOS gunakan `.venv/bin/python` sebagai pengganti jalur Windows. Lingkungan yang sudah disiapkan dapat langsung dipakai.

## 2. Saat presentasi

Tunjukkan asal angka 99% pada UTS, kemudian hasil tantangan ejaan di test.

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py --split validation --level clean
.\.venv\Scripts\python.exe reproducibility/demo.py --level medium
```

Tambahkan `--id` diikuti nomor `id_baris` yang ada pada bagian tersebut untuk menampilkan ketiga versi satu SMS beserta keputusan model. Pilihan kondisi adalah `clean`, `light` dan `medium`. Demo menghitung dari CSV tanpa membuka joblib dan tanpa pelatihan. Kolom `clean` tetap dipakai sebagai pembanding saat memilih kondisi lain.

## 3. Verifikasi artefak yang tersimpan

```powershell
.\.venv\Scripts\python.exe reproducibility/run_all.py --verify
```

Perintah ini memeriksa ID dan pemisahan kelompok, prediksi validasi UTS terhadap arsip, skor F0–F2, pemilihan fitur, fold, parameter, model, daftar kesalahan dan hasil inferensi pipeline akhir di tiga kondisi. Hitungan metrik dicocokkan dengan scikit-learn. Untuk mengulang inferensi kedua pipeline lama dari awal jalankan langkah 4.

## 4. Ulangi seluruh eksperimen

```powershell
.\.venv\Scripts\python.exe reproducibility/run_all.py
```

Eksekusi berurutan 01–09 memakai kernel lokal melalui nbclient dan dilanjutkan verifikasi. Waktu per notebook dicetak. Berkas hasil, keluaran notebook, konfigurasi keputusan dan pipeline akhir ditulis ulang. Jika menjalankan satu per satu, pilih kernel dari `.venv` dan ikuti urutan nomor. Jika mengubah eksperimen, jalankan kembali seluruh tahap sesudah perubahan agar hasil antar-tahap konsisten.

| Tahap | Sumber keputusan yang dapat diperiksa |
| --- | --- |
| 01–03 | [Audit, EDA dan pembagian](../results/tables/) |
| 04 | [Baseline dan pemeriksaan UTS](../experiments/baseline/) |
| 05–06 | [F0](../experiments/candidate_models/) dan [perbandingan fitur](../experiments/feature_experiments/) |
| 07 | [Skor tiap fold dan ID](../experiments/hyperparameter_tuning/) |
| 08 | [Peringkat validasi](../experiments/model_comparison/ranking.csv) dan [model terpilih](../models/model_config.json) |
| 09 | [Prediksi dan metrik akhir](../results/evaluation/), [kesalahan](../results/error_analysis/) dan [pengacakan fitur](../results/tables/permutation.csv) |

Pemeriksaan SHA-256 mengharuskan berkas data asli dan model UTS sesuai arsip. Jangan membuka lalu menyimpan ulang CSV dengan spreadsheet. Untuk perubahan eksperimen yang memang mengganti sumber atau generator, dokumentasikan versi data baru secara terpisah.
