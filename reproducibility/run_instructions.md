# Menjalankan eksperimen A15

## Demo saat presentasi

Unduh [demo.html](../results/demo.html) lalu buka di browser. Berkas dapat digunakan offline tanpa server atau instalasi. Bagian awal menampilkan dua ejaan promosi yang dipakai pada UTS. Buka rincian untuk melihat seluruh tujuh contoh. Pilih nama model UAS pada tabel untuk melihat perhitungan. Kondisi asli dengan atau tanpa indikasi ejaan hanya tersedia pada fitur utama. Untuk gangguan sintetis, pilih F0/F1/F2 dan satu seed atau rata-rata tiga pengulangan.

## Lingkungan eksperimen

Gunakan terminal pada folder yang memuat README.md. Contoh memakai Python 3.12 64-bit dan PowerShell. Pada Linux atau macOS gunakan `.venv/bin/python`.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Bila memakai uv, gunakan `uv venv --python 3.12 .venv` diikuti `uv pip install --python .venv/Scripts/python.exe -r requirements.txt`. Lingkungan yang sudah siap dapat langsung digunakan. [Versi dan catatan waktu](environment.txt).

## Periksa satu keputusan

```powershell
.\.venv\Scripts\python.exe reproducibility/demo.py
.\.venv\Scripts\python.exe reproducibility/demo.py --subset flag
.\.venv\Scripts\python.exe reproducibility/demo.py --config F2 --condition dot --seed 1042 --id 25801
.\.venv\Scripts\python.exe reproducibility/demo.py --config F2 --condition dot --seed 1042 --id 14044
```

Demo menghitung dari prediksi CSV. `--id` memanggil kembali generator untuk ID tersebut. Pilihan kondisi adalah original, digit, swap, dot dan mixed. Gunakan seed 1042, 2042 atau 3042. Gunakan `--subset clear` untuk pesan yang tidak memenuhi aturan indikator pada teks asli.

## Verifikasi cepat

```powershell
.\.venv\Scripts\python.exe reproducibility/run_all.py --verify
```

Periksa model UTS asli, kecocokan setiap prediksi validasi, masukan bersama untuk 12 uji UTS, skor 27 pelatihan CV dari prediksi per ID, cakupan seluruh ID mentah dan test, kebocoran, pemilihan fitur, parameter, pemenang, prediksi hasil pemuatan ulang ketiga kandidat pada test asli, rincian kesalahan dan metrik dari 108 kombinasi pendukung. Verifikasi membaca prediksi gangguan yang tersimpan. Untuk sisipan titik, pemeriksaan juga mencocokkan kelompok spam semula tertangkap, hitungan pemulihan, penjumlahan bobot SVM dan nilai daun LightGBM pada dua contoh. Untuk menjalankan kembali inferensi sintetis dari model, gunakan notebook 09 setelah 01–08 atau jalankan semua tahap.

## Eksekusi lengkap

```powershell
.\.venv\Scripts\python.exe reproducibility/run_all.py
```

Perintah ini menjalankan notebook 01–09, memeriksa hasil dan memperbarui demo. Notebook, berkas kontrol, model dan hasil eksperimen lokal akan ditulis ulang. Pilih kernel dari .venv bila menjalankan notebook secara manual. Jalankan berurutan dan gunakan `python reproducibility/export_demo.py` di lingkungan yang sama untuk memperbarui HTML dari CSV setelah run manual.

| Tahap | Hasil yang dapat diperiksa |
| --- | --- |
| 01–03 | [Validasi dan contoh UTS](../experiments/baseline/uts_examples.csv), [audit pembersihan, EDA dan pembagian](../results/tables/) |
| 04–05 | [Prediksi tiga kandidat F0](../experiments/baseline/f0_predictions.csv) |
| 06 | [F0–F2 dan pemilihan fitur bersama](../experiments/feature_experiments/) |
| 07 | [Skor tiap fold](../experiments/hyperparameter_tuning/fold_metrics.csv), [prediksi per ID](../experiments/hyperparameter_tuning/fold_ids.csv) dan [grid](../experiments/hyperparameter_tuning/grid.csv) |
| 08 | [Peringkat dan kontrol beku](../experiments/model_comparison/) serta [keputusan akhir](../models/model_config.json) |
| 09 | [Akurasi UTS dan UAS](../results/tables/uts_uas_accuracy_pct.csv), [hasil asli dan sintetis](../results/evaluation/), [daftar salah](../results/error_analysis/), [pengacakan fitur](../results/tables/permutation.csv) dan [diagnosis titik](../results/evaluation/dot_diagnostics/README.md) |

## Mengulang hanya evaluasi dan diagnosis

Jika data olahan, arsip dan contoh dari tahap 01 serta tiga berkas kontrol dari tahap 08 masih tersedia, buka [notebook 09](../notebooks/09_final_model_evaluation.ipynb) di lingkungan proyek dan jalankan seluruh sel berurutan. Tahap ini tidak melatih model. Bagian akhir notebook menghasilkan [sepuluh CSV](../results/evaluation/dot_diagnostics/) termasuk delapan kombinasi blok, skor dua contoh dan uji pemulihan fitur. Hitungan pada Tabel 16 bagian kedua menjumlahkan tiga pengulangan. Gunakan `--verify` setelahnya. Ekspor demo ke `results/demo.html` tetap membiarkan folder laporan kosong.

Sumber dan pembagian data memiliki checksum. Simpan CSV tanpa mengubah enkode atau akhir baris. Gunakan hanya model joblib tepercaya. Tiga berkas kontrol masing-masing memuat transformasi fitur dan tiga algoritma untuk membandingkan F0–F2 pada parameter tetap. Model final siap pakai terpisah di `models/final_model/final_model.joblib`.
