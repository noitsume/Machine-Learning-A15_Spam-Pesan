# A15 · Acuan Milestone 1

Berkas ini berasal dari [commit UTS 82140d9](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07/hasil). Semua SMS berlabel berasal dari SuperSMS yang sama. Tidak ada tambahan data latih.

| Berkas UAS | Asal di folder hasil UTS | Pemeriksaan |
| --- | --- | --- |
| [svm_kata_karakter.joblib](uts/svm_kata_karakter.joblib) | model/svm_kata_karakter.joblib | Salinan biner identik, SHA-256 `92194bd3517b4758ab14a6c121bf4a6d3dbe4f8758c2a6e4ae17efb2f4fdab58` |
| [konfigurasi.json](uts/konfigurasi.json) | model/konfigurasi.json | Seluruh parameter SVM dicocokkan dengan pipeline |
| [validasi.csv](uts/validasi.csv) | evaluasi/prediksi_validasi.csv | Kolom id_baris, label dan prediksi SVM kata-karakter yang disingkat menjadi prediksi_uts |
| [split.csv](uts/split.csv) | preprocessing/pembagian_data.csv | Kolom id_baris dan split untuk memeriksa keanggotaan setiap bagian |
| [prediksi_input_sendiri.csv](uts/prediksi_input_sendiri.csv) | prediksi_sendiri/prediksi_input_sendiri.csv | Seluruh tujuh contoh, keputusan dan skor UTS |

[Notebook 01](../../notebooks/01_data_understanding.ipynb) memuat [arsip](../../src/uts_reference.py) lalu membandingkan seluruh prediksi validasi, contoh dan ID. Teks dinormalisasi dengan Unicode NFKC dan spasi dirapikan. Vektor memakai TF-IDF kata 1–2 gram (maksimal 30.000 fitur) dan karakter 3–5 gram (50.000), huruf kecil, minimal dua dokumen, sublinear TF, smooth IDF dan norma L2 per blok. LinearSVC memakai C=1, penalty=l2, loss=squared_hinge, dual=auto, tol=0,0001, max_iter=5000 dan random_state=42. Angka di dalam kata tetap dibiarkan. Pemrosesan URL dan angka dalam kunci kelompok UTS hanya menentukan pembagian data.

[Notebook 09](../../notebooks/09_final_model_evaluation.ipynb) menguji arsip pada seluruh test dan salinan yang sama dengan tiga kandidat UAS setelah seleksi. Arsip UTS pernah dilatih pada 46.301 SMS. UAS mengeluarkan tiga ID train tambahan berdasarkan risiko tumpang tindih setelah normalisasi. Perbandingan antarmilestone menggambarkan dua pipeline lengkap. Untuk mengukur satu perubahan fitur gunakan kontrol F0–F2 pada data latih UAS yang sama.
