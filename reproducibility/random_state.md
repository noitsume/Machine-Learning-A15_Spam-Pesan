# Random state dan batas reproduksi

- Konfigurasi utama [experiment_config.json](experiment_config.json) memakai seed 42. Pembagian berasal dari manifest UTS yang tetap. Tidak ada pengacakan ulang train, validasi dan test.
- CV memakai StratifiedGroupKFold dengan tiga fold, shuffle aktif dan seed 42. [Daftar fold per ID](../experiments/hyperparameter_tuning/fold_ids.csv) mencatat satu fold evaluasi untuk tiap SMS train.
- Base seed pasangan validasi 42 dan test 1042. Generator NumPy terpisah menambah 101 untuk ringan dan 202 untuk sedang. Urutan SMS dan versi NumPy dipertahankan. Hash pasangan dan manifest memeriksa kecocokan dengan versi awal.
- LightGBM menggunakan CPU, empat thread, seed 42, `deterministic=True` dan `force_col_wise=True`. ComplementNB dan Dummy mayoritas tidak memerlukan pengacakan. Semua keputusan memakai label dari `predict`.
- Pengacakan fitur memakai seed 42 dan tiga pengulangan. Dalam setiap pengulangan, urutan baris acak yang sama dipakai bergantian untuk setiap blok. Kosakata, bobot, blok lain dan label tetap.
- Versi pustaka atau arsitektur CPU lain dapat memengaruhi perhitungan numerik. SHA-256 pipeline akhir mengikat berkas lokal ke konfigurasi di satu eksekusi. Dua hasil serialisasi tidak harus identik secara biner.
