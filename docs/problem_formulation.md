# A15 · Masalah dan rancangan eksperimen

**Bagaimana pengaruh normalisasi penyamaran ejaan dan penambahan fitur leksikal terhadap kemampuan ComplementNB dan LightGBM dalam mendeteksi SMS spam?**

Pada UTS, Linear SVM mengenali 9.857 dari 9.955 pesan validasi dengan benar. Bagaimana jika huruf pada pesan yang sama diganti angka, misalnya `Discount` menjadi `D1scount`? Kami mempertahankan ID dan label supaya perubahan keputusan dapat ditelusuri.

## Tiga pertanyaan penelitian

1. Kandidat mana yang lebih baik ketika memakai fitur yang sama? Bandingkan ComplementNB dan LightGBM pada setiap konfigurasi, lalu periksa keduanya setelah tuning.
2. Apakah normalisasi membuat prediksi lebih tahan terhadap perubahan ejaan? Bandingkan F0 dan F1 pada model serta parameter yang sama. F1 ke F2 mengukur pengaruh tambahan fitur leksikal.
3. Kelompok fitur apa yang paling berpengaruh, dan pesan seperti apa yang masih salah? Periksa penurunan Macro-F1 setelah pengacakan, lalu baca contoh FP dan FN bersama label aslinya.

## Rancangan sebelum pengujian akhir

- **F0** memakai TF-IDF kata 1–2 dan karakter 3–5. **F1** menormalkan ejaan sebelum TF-IDF. **F2** menambahkan 10 fitur gaya dari teks sebelum normalisasi, diskalakan dengan nilai absolut maksimum di train. Angka tambahan akibat samaran masih terlihat di cabang ini.
- TF-IDF memakai minimal dua dokumen per fitur, frekuensi lokal `1 + ln(tf)` untuk hitungan positif dan IDF dengan smoothing. Setiap cabang dinormalisasi L2. Batas 10.000 kata/frasa dan 15.000 potongan karakter menekan penggunaan memori dan waktu CPU. Model SVM asli UTS memakai batas 30.000 dan 50.000. Perbandingan UTS–UAS berlaku untuk pipeline lengkap.
- **Sebelum tuning**, alpha 1 dan batas 15 daun dipakai pada ketiga konfigurasi. Ambil nilai Macro-F1 yang lebih rendah dari kondisi asli dan sedang per kandidat. Rata-ratakan dua nilai minimum, lalu pilih konfigurasi bersama dengan rata-rata terbesar. Jika seri, pilih F dengan nomor lebih kecil. Kondisi ringan memperlihatkan transisi.
- **Grid search** menguji alpha 1 dan 0,1 untuk ComplementNB serta batas 15 dan 31 daun untuk LightGBM. Alpha mengatur penghalusan hitungan fitur kelas lain. Batas daun membatasi jumlah wilayah keputusan dalam satu pohon. Enam puluh pohon, laju belajar 0,15, 15% fitur per pohon, maksimal 31 bin dan empat thread adalah batas komputasi tetap. [Konfigurasi lengkap](../reproducibility/experiment_config.json).
- Tiga fold berkelompok memakai train saja. Per fold, kedua model berbagi matriks yang dipelajari ulang dari dua fold. Pilih parameter dengan rata-rata Macro-F1 tertinggi pada fold tersisa dalam ejaan asli. Jika seri, pakai nilai pertama pada grid. Ada 2 model × 2 nilai × 3 fold = 12 pelatihan.
- **Sesudah tuning**, latih kedua kandidat dengan 46.301 SMS asli. Pilih nilai minimum Macro-F1 validasi asli dan sedang yang tertinggi. Jika seri, pakai skor asli lalu urutan alfabet nama model. Aturan minimum mencegah keunggulan pada satu kondisi menutupi kelemahan di kondisi lain. Ini keputusan kelompok, bukan aturan baku. Validasi dipakai beberapa kali untuk memilih, sehingga skornya bisa optimistis.
- **Kunci model di notebook 08.** Notebook 09 menerapkan `predict` pada pipeline tersimpan dan kedua model UTS. Tanpa pelatihan pada validasi, tanpa pencarian ambang di test. Test ini juga pernah dinilai di versi UAS lama. Konfirmasi independen akan memerlukan sampel baru.

## Dari keputusan ke nilai

Kelas positif adalah spam. TP berarti spam tertangkap, FN spam lolos, TN ham diterima dan FP ham salah diblokir.

| Ukuran | Perhitungan | Makna |
| --- | --- | --- |
| Akurasi | (TP + TN) / N | Bagian SMS yang benar |
| Precision spam | TP / (TP + FP) | Bagian prediksi spam yang benar |
| Recall spam | TP / (TP + FN) | Bagian seluruh spam yang tertangkap |
| F1 spam | 2TP / (2TP + FP + FN) | Menimbang precision dan recall spam |
| F1 ham | 2TN / (2TN + FP + FN) | Perhitungan simetris untuk ham |
| Macro-F1 | (F1 spam + F1 ham) / 2 | Kedua kelas mendapat bobot sama |
| Penurunan akurasi | 100 × (akurasi asli − akurasi samaran) | Selisih dalam poin persentase |
| Spam baru lolos | label = 1, prediksi asli = 1, prediksi samaran = 0 | Kehilangan di antara deteksi awal |

Jika tak ada prediksi spam, precision spam ditulis nol. Rasio spam baru lolos memakai TP asli sebagai penyebut dan dibiarkan kosong bila TP asli nol. Selisih FN juga dipengaruhi spam yang kembali tertangkap. Itulah alasan kami menyimpan prediksi per SMS.
