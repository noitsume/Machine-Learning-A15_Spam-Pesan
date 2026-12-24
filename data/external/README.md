# Pembanding asli UTS A15

Ketiga berkas berasal dari [commit UTS 82140d9](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil). Model dipakai bersama kosakata dan bobot yang telah dilatih. Tidak ada fit ulang pada UTS.

| Berkas lokal | Sumber | Fungsi |
| --- | --- | --- |
| `logistic_regression_kata.joblib` | [hasil/model](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/model) | Logistic Regression dengan TF-IDF kata |
| `svm_kata_karakter.joblib` | [hasil/model](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/model) | Linear SVM dengan TF-IDF kata dan karakter |
| `prediksi_validasi.csv` | [hasil/evaluasi](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/evaluasi) | Membuktikan kembali ID, teks, label dan dua kolom prediksi |

[src/models.py](../../src/models.py) memeriksa SHA-256 sebelum pemuatan. Gunakan hanya artefak tepercaya karena joblib dapat menjalankan kode saat dibaca. Versi scikit-learn dipertahankan sama dengan [lingkungan UTS](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/requirements.txt).

UTS melaporkan validasi. Pengujian berpasangan dan skor test untuk model UTS dihitung selama proyek UAS. Contoh kecil percobaan awal tersedia di [prediksi sendiri](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil/prediksi_sendiri).
