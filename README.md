# PixelLab — Image Compression Studio

PixelLab adalah aplikasi web untuk mempelajari dan mencoba dua metode kompresi citra:

- **Lossless — Huffman Coding**: mengubah data piksel RGBA menjadi bitstream dengan kode panjang variabel. Aplikasi menyediakan visualisasi frekuensi simbol, proses penggabungan node, tabel kode, bitstream, decoding, dan verifikasi bahwa data piksel dapat dipulihkan secara identik.
- **Lossy — JPEG**: mengompresi gambar menggunakan encoder JPEG (Pillow/libjpeg) dengan pengaturan kualitas. Aplikasi menampilkan gambar hasil, ukuran file, MSE, dan PSNR.

Aplikasi dibuat menggunakan Python dan Streamlit.

## 1. Struktur project

```text
pixellab-streamlit/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .streamlit/
    └── config.toml
```

## 2. Jalankan di komputer sendiri

Pastikan Python 3.10 atau lebih baru sudah terpasang.

### Windows

```bash
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi akan terbuka pada alamat lokal yang ditampilkan di terminal, biasanya:

```text
http://localhost:8501
```

## 3. Upload ke GitHub

1. Buat repository baru di GitHub, misalnya `pixellab-image-compression`.
2. Upload seluruh isi folder project ini, bukan hanya `app.py`.
3. Pastikan `app.py` berada di root repository.
4. Pastikan `requirements.txt` juga berada di root repository.
5. Commit file ke branch `main`.

Alternatif menggunakan Git:

```bash
git init
git add .
git commit -m "Initial commit: PixelLab image compression app"
git branch -M main
git remote add origin https://github.com/USERNAME/pixellab-image-compression.git
git push -u origin main
```

Ganti `USERNAME` dengan username GitHub milikmu.

## 4. Deploy ke Streamlit Community Cloud

1. Buka https://share.streamlit.io/
2. Login menggunakan akun GitHub.
3. Klik **Create app** atau **New app**.
4. Pilih repository `pixellab-image-compression`.
5. Pilih branch `main`.
6. Isi **Main file path** dengan `app.py`.
7. Klik **Deploy**.

Streamlit Cloud akan membaca `requirements.txt` dan memasang library secara otomatis.

## 5. Cara menggunakan aplikasi

1. Buka aplikasi PixelLab.
2. Upload gambar PNG, JPG, JPEG, WEBP, BMP, atau TIFF.
3. Pilih metode pada sidebar:
   - `Lossless · Huffman`
   - `Lossy · JPEG`
4. Jika memilih JPEG, atur kualitas kompresi.
5. Klik **Compress image**.
6. Lihat hasil pada tab **Results & Download**.
7. Buka tab **Coding Process** untuk mempelajari proses algoritma.
8. Unduh file kompresi dan/atau gambar hasil rekonstruksi.

## 6. File hasil kompresi

### Huffman

- `.huffimg`: container khusus PixelLab berisi metadata, codebook Huffman, dan bitstream.
- `.png`: gambar hasil rekonstruksi yang dapat dibuka dengan aplikasi gambar biasa.

File `.huffimg` bukan PNG/JPG. File tersebut perlu dibaca dengan fungsi `huffman_decompress_file()` pada `app.py`.

### JPEG

- `.jpg`: file JPEG standar yang dapat dibuka di perangkat umum.

## 7. Penjelasan evaluasi

### Huffman Coding

Aplikasi menampilkan:
- Matriks piksel RGBA (contoh bagian awal gambar).
- Frekuensi simbol byte.
- Proses penggabungan dua node dengan frekuensi terendah.
- Huffman tree (jika jumlah simbol cukup kecil agar visualisasi tetap terbaca).
- Tabel kode Huffman.
- Contoh bitstream hasil encoding.
- Verifikasi decoding byte-for-byte.

Rasio `raw pixel data / encoded payload` merupakan pengukuran langsung efisiensi Huffman terhadap data piksel mentah.

**Catatan:** file PNG dan JPEG sudah terkompresi. Karena itu, file `.huffimg` tidak selalu lebih kecil daripada file input. Aplikasi melaporkan ukuran aktual dan tidak menjamin setiap gambar akan menjadi lebih kecil.

### JPEG

Aplikasi menggunakan encoder JPEG dari Pillow/libjpeg. Tahapan konseptual JPEG meliputi:
1. Konversi RGB ke YCbCr.
2. Chroma subsampling.
3. Pembagian menjadi blok 8×8.
4. Discrete Cosine Transform (DCT).
5. Kuantisasi.
6. Entropy coding.

DCT dan kuantisasi dilakukan oleh encoder JPEG; aplikasi menjelaskan pipeline-nya dan mengevaluasi hasil rekonstruksi, bukan menampilkan setiap koefisien internal encoder.

Metrik:
- **MSE**: Mean Squared Error.
- **PSNR**: Peak Signal-to-Noise Ratio.
- **Compression ratio**: ukuran file awal dibagi ukuran file hasil.
- **Saving (%)**: persentase penghematan ukuran file.

## 8. Batasan aplikasi

- Huffman bekerja pada byte RGBA dari gambar yang sudah didekode. Karena implementasi encoding berjalan di Python, aplikasi membatasi input Huffman hingga 4 juta piksel agar deployment cloud tetap responsif.
- JPEG menggunakan Pillow/libjpeg.
- JPEG tidak mempertahankan transparansi; area transparan diratakan ke latar putih.
- Hasil ukuran file bergantung pada gambar input dan format awal. PNG/JPEG yang sudah terkompresi dapat menghasilkan ukuran output Huffman yang lebih besar.
- Aplikasi demo ini ditujukan untuk pembelajaran dan eksperimen, bukan pengganti encoder produksi yang dioptimalkan.

## 9. Teknologi

- Python
- Streamlit
- Pillow
- NumPy
- Pandas
- Plotly
