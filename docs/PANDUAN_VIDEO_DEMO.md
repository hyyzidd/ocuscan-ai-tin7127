# Panduan Video Demonstrasi Produk (Durasi 3–5 Menit)
**Proyek**: OcuScan AI — Deteksi Katarak & Penyakit Mata Multi-Platform (TIN7127)

---

## Pembagian Segmen Video (Target Total: 4 Menit 15 Detik)

### Segmen 1: Pembukaan & Formulasi Masalah (00:00 – 00:45)
- **Pembicara**: Anggota 1 (Ketua)
- **Visual**: Slide judul + tampilan awal repositori proyek & arsitektur sistem.
- **Poin Bicara**:
  - Perkenalan kelompok (Nama & NIM, Kelas B1/B2, Mata Kuliah TIN7127 Kecerdasan Buatan).
  - Masalah klinis: keterbatasan akses dokter spesialis mata untuk skrining awal katarak, konjungtivitis, dan pterigium di fasilitas kesehatan primer.
  - Solusi **OcuScan AI**: model CNN terkompresi format **ONNX** (FP32, FP16, INT8) yang dapat berjalan secara offline di perangkat mobile/browser maupun via Cloud API & Desktop CLI.

### Segmen 2: Model AI, Anti-Overfitting & Kompresi ONNX (00:45 – 01:45)
- **Pembicara**: Anggota 2
- **Visual**: Terminal menjalankan `npm run prepare-data` dan `npm run train` (atau menampilkan log pelatihan + ukuran file di folder `models/`).
- **Poin Bicara**:
  - Dataset 1.200 citra anterior mata `64x64` RGB untuk 4 kelas (`Normal`, `Cataract`, `Conjunctivitis`, `Pterygium`) dengan split terstratifikasi 70/15/15.
  - Penanganan overfitting: augmentasi citra online, L2 weight decay, Dropout 0.2, Cosine Annealing LR, dan Best Validation Checkpoint.
  - Kompresi model: Global Magnitude Pruning (35% sparsity) + kuantisasi Float16 & Per-Channel INT8 (`DequantizeLinear`), menghasilkan penurunan ukuran file signifikan (~50% pada FP16 dan ~74% pada INT8).

### Segmen 3: Live Demo Multi-Platform (01:45 – 03:25)
- **Pembicara**: Anggota 3 & Anggota 4
- **Visual**:
  1. **Platform 1 — Web/Mobile PWA (`http://localhost:3000`)**:
     - Tunjukkan mode **Edge Browser (ONNX-Web WASM)** — klik sampel `Cataract` dan `Conjunctivitis`, tunjukkan pratinjau tensor `64x64`, probabilitas 4 kelas, biomarker opasitas pupil/hiperemia sklera, dan rekomendasi klinis.
     - Ubah tampilan ke mode responsif HP (DevTools Mobile View) dan tunjukkan tombol **Kamera Live** / upload foto mata.
     - Klik tombol **"Bandingkan FP32 vs FP16 vs INT8"** untuk menunjukkan konsistensi prediksi.
  2. **Platform 2 — Cloud REST API**:
     - Ubah dropdown Mode Inferensi ke **Cloud REST API (ONNX-Node)**, jalankan skrining, lalu buka tab **Riwayat & Arsitektur** untuk melihat log request yang masuk ke server Express.
  3. **Platform 3 — Desktop Clinical CLI**:
     - Buka terminal baru dan jalankan `node src/desktop/cli.js --batch data/samples --variant int8` serta `node src/desktop/cli.js --compare data/samples/cataract_test_1.png`.

### Segmen 4: Evaluasi Kinerja, Konsistensi & Penutup (03:25 – 04:15)
- **Pembicara**: Anggota 1 / Anggota 4
- **Visual**: Buka tab **Evaluasi & Benchmark** di Web Dashboard + jalankan `npm test` di terminal.
- **Poin Bicara**:
  - Tunjukkan metrik aktual pada 180 citra *Test Set* (Accuracy, Macro F1-Score, Confusion Matrix 4x4, Latensi ms, dan RAM Delta).
  - Tunjukkan hasil validasi konsistensi lintas platform (Desktop CLI vs Cloud API vs Web Browser) serta seluruh automated test `npm test` yang lulus.
  - Penutup: ringkasan kontribusi & tautan repositori GitHub kelompok.
