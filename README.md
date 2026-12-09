# PixZip Compress — Sistem Kompresi Gambar

PixZip Compress adalah aplikasi web untuk mempelajari dan mencoba dua metode kompresi citra:

- **Lossless — Huffman Coding (tanpa kehilangan data):** data piksel RGBA diubah menjadi bitstream menggunakan kode dengan panjang bervariasi. Aplikasi menampilkan frekuensi simbol, proses penggabungan simpul, pohon Huffman, tabel kode, contoh bitstream, serta verifikasi decoding.
- **Lossy — JPEG (dengan kehilangan sebagian data):** gambar dikompresi menggunakan encoder JPEG dengan pengaturan kualitas. Aplikasi menampilkan perbandingan gambar, ukuran berkas, MSE, dan PSNR.

Aplikasi dibuat menggunakan Python dan Streamlit.

## 1. Struktur folder

```text
PixZip_Compress/
├── app.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── image_compression_classical_huffman_jpeg_visual.ipynb
└── .streamlit/
    └── config.toml
```

## 2. Menjalankan aplikasi di komputer

Pastikan Python sudah terpasang. Pada Windows, buka PowerShell di folder project lalu jalankan:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m streamlit run app.py
```

Aplikasi akan terbuka di `http://localhost:8501`.

## 3. Mengunggah perubahan ke GitHub

```powershell
git add .
git commit -m "Update PixZip Compress interface"
git push
```

Repository: https://github.com/Mahdaannisa/PixZip_Compress

## 4. Deployment ke Streamlit Community Cloud

1. Buka https://share.streamlit.io/
2. Masuk menggunakan akun GitHub.
3. Pilih **Create app**.
4. Pilih repository `Mahdaannisa/PixZip_Compress`.
5. Pilih branch `main`.
6. Isi jalur file utama dengan `app.py`.
7. Klik **Deploy**.

Streamlit akan membaca `requirements.txt` dan memasang library yang dibutuhkan secara otomatis.

## 5. Cara menggunakan aplikasi

1. Buka PixZip Compress.
2. Unggah gambar berformat PNG, JPG, JPEG, WEBP, BMP, atau TIFF.
3. Pilih metode kompresi pada bagian **Ruang Kerja**:
   - **Tanpa Kehilangan Data — Huffman**
   - **Dengan Kehilangan Data — JPEG**
4. Jika memilih JPEG, atur kualitas kompresi.
5. Klik **Kompres Gambar**.
6. Amati hasil pada tab **Hasil & Unduh**.
7. Buka tab **Proses Pengodean** untuk mempelajari tahapan algoritma.
8. Unduh berkas kompresi atau gambar hasil rekonstruksi.

## 6. Berkas hasil kompresi

### Huffman Coding

- `.huffimg`: format khusus PixZip Compress yang menyimpan metadata, tabel kode Huffman, dan bitstream.
- `.png`: gambar hasil rekonstruksi yang dapat dibuka dengan aplikasi gambar biasa.

Berkas `.huffimg` bukan berkas PNG/JPG. Untuk membacanya kembali, gunakan fungsi `huffman_decompress_file()` pada `app.py`.

### JPEG

- `.jpg`: berkas JPEG standar yang dapat dibuka di perangkat umum.

## 7. Metrik evaluasi

### Huffman Coding

Aplikasi menampilkan:
- Contoh matriks piksel RGBA.
- Frekuensi kemunculan simbol byte.
- Proses penggabungan dua simpul dengan frekuensi terendah.
- Pohon Huffman untuk jumlah simbol yang masih dapat divisualisasikan dengan jelas.
- Tabel kode Huffman.
- Contoh bitstream hasil pengodean.
- Verifikasi bahwa data hasil decoding identik dengan data awal.

Rasio data piksel mentah terhadap bitstream menunjukkan efisiensi Huffman pada data piksel sebelum dikompresi.

**Catatan:** PNG dan JPEG sudah merupakan format terkompresi. Karena itu, berkas `.huffimg` tidak selalu lebih kecil daripada berkas awal. Aplikasi menampilkan ukuran aktual dan tidak menjamin semua gambar akan menjadi lebih kecil.

### JPEG

Tahapan konseptual JPEG meliputi:
1. Konversi RGB ke YCbCr.
2. Chroma subsampling.
3. Pembagian gambar menjadi blok 8×8.
4. Discrete Cosine Transform (DCT).
5. Kuantisasi.
6. Pengodean entropi.

DCT dan kuantisasi dijalankan oleh encoder JPEG dari Pillow/libjpeg. Aplikasi menjelaskan alur tersebut dan mengevaluasi gambar hasil rekonstruksi.

Metrik yang ditampilkan:
- **MSE (Mean Squared Error):** rata-rata kuadrat perbedaan nilai piksel.
- **PSNR (Peak Signal-to-Noise Ratio):** ukuran kualitas rekonstruksi dalam desibel.
- **Rasio kompresi:** ukuran berkas awal dibandingkan ukuran berkas hasil.
- **Penghematan ukuran:** persentase perubahan ukuran berkas.

## 8. Batasan aplikasi

- Huffman memproses byte RGBA dari gambar yang sudah didekode. Untuk menjaga aplikasi tetap responsif saat dijalankan di cloud, ukuran gambar Huffman dibatasi hingga 4 juta piksel.
- JPEG menggunakan encoder Pillow/libjpeg.
- JPEG tidak mempertahankan transparansi; area transparan diratakan ke latar putih.
- Hasil ukuran berkas bergantung pada gambar dan format awal. Gambar PNG/JPEG yang sudah terkompresi dapat menghasilkan berkas Huffman yang lebih besar.
- Aplikasi ditujukan untuk pembelajaran dan eksperimen pengolahan citra.

## 9. Teknologi

Python · Streamlit · Pillow · NumPy · Pandas · Plotly
