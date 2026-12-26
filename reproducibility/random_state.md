# Reproduksi A15

- Manifest awal menggunakan berkas UTS yang sudah tetap. Pemeriksaan checksum sumber, pembersihan, karantina pola dan karantina setelah normalisasi ada di [data_preprocessing.py](../src/data_preprocessing.py). Tidak ada undian ulang ID test.
- StratifiedGroupKFold memakai tiga fold, shuffle aktif dan seed 42. [ID per fold](../experiments/hyperparameter_tuning/fold_ids.csv) mencatat fold pemeriksaan untuk setiap SMS train. Kunci kelompok memastikan satu pola hanya hadir dalam satu fold.
- LinearSVC, Logistic Regression dan LightGBM menerima random_state=42. LightGBM memakai CPU, empat thread, deterministic dan force_col_wise. Logistic Regression memakai solver lbfgs. [Konfigurasi](experiment_config.json) digunakan oleh kode pelatihan dan evaluasi.
- Permutation importance memakai tiga pengulangan dengan seed 42 pada test asli. Tiap pengulangan memakai permutasi baris yang sama untuk mengacak satu blok bergantian. Model tetap.
- Tiga seed gangguan adalah 1042, 2042 dan 3042. Seed lokal untuk sebuah pesan adalah `seed × 1.000.000 + id_baris` dengan generator Python `random.Random`. Pemilihan kata bersifat deterministik dan tidak membaca label atau keluaran model. Mengubah urutan SMS tidak mengubah variasi untuk ID yang sama.
- [Masukan per kondisi](../results/evaluation/stress_inputs.csv) diikat ke SHA-256 dari satu kolom teks CSV berurutan, UTF-8, LF, tanpa header dan indeks. Satu baris per ID test. Nilai per seed ada di [stress_by_seed.csv](../results/evaluation/stress_by_seed.csv).
- Versi pustaka, CPU dan lingkungan berbeda bisa memengaruhi operasi numerik. Checksum artefak joblib memeriksa kecocokan berkas dengan konfigurasi satu eksekusi. Muat hanya berkas model yang tepercaya.
