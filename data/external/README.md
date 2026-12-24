# Sumber pembanding

Eksperimen ini tidak memakai dataset eksternal tambahan. Sumber utama ada di [data/raw](../raw/). LinearSVC melanjutkan algoritma dengan hasil validasi terbaik di [UTS A15](https://github.com/noitsume/UTS-IF-A-Pagi-A15-Spam-Pesan/tree/82140d9be62bc1b7c1f44ba8377bb7978d169b07).

Model UTS lama dilatih dengan kosakata dan jumlah baris berbeda. Kami melatih ulang LinearSVC, ComplementNB dan LightGBM pada 46.298 ID train yang sama. Skor UTS historis hanya digunakan untuk menjelaskan latar proyek. Tidak ada model UTS tersimpan yang dipakai untuk inferensi eksperimen ini.
