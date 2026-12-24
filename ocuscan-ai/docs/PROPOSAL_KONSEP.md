# Proposal Konsep Tugas Besar UAS
**Mata Kuliah**: Kecerdasan Buatan (TIN7127) — 3 SKS  
**Semester / Kelas**: Semester 5 / Kelas B1 & B2  
**Domain Proyek**: Smart Healthcare & Medical Diagnostics  
**Judul Proyek**: **OcuScan AI — Sistem Skrining Penyakit Mata dan Katarak Berbasis Citra Anterior Menggunakan Model CNN ONNX Terkompresi Multi-Platform**

---

## 1. Identitas Kelompok
| No | Nama Mahasiswa | NIM | Peran dalam Proyek |
|---|---|---|---|
| 1 | *[Isi Nama Anggota 1]* | *[NIM]* | Ketua Kelompok & Arsitektur Model CNN / Optimasi ONNX |
| 2 | *[Isi Nama Anggota 2]* | *[NIM]* | Kurasi Dataset Citra Medis & Preprocessing Pipeline |
| 3 | *[Isi Nama Anggota 3]* | *[NIM]* | Pengembangan Aplikasi Mobile/Web PWA (ONNX-Web WASM) |
| 4 | *[Isi Nama Anggota 4]* | *[NIM]* | Pengembangan Cloud REST API, Desktop CLI & Evaluasi Benchmark |

---

## 2. Latar Belakang & Formulasi Masalah (SubCPMK-08 / 11)
Gangguan penglihatan akibat katarak, infeksi permukaan mata (konjungtivitis), dan lesi fibrovaskular (pterigium) merupakan penyebab utama penurunan produktivitas dan kebutaan yang sebenarnya dapat dicegah apabila terdeteksi secara dini. Di banyak fasilitas kesehatan tingkat pertama (Puskesmas/klinik daerah), ketersediaan dokter spesialis mata (Sp.M) dan alat *slit-lamp* masih terbatas, sementara beban skrining awal membutuhkan solusi cepat, terjangkau, dan menjaga privasi citra medis pasien.

### Pemetaan Variabel AI
- **Input ($X$)**: Citra RGB anterior mata berukuran $64 \times 64 \times 3$ yang dinormalisasi ke rentang $[-1, 1]$ (`NCHW` tensor `[1, 3, 64, 64]`).
- **Target Output ($Y$)**: Klasifikasi multi-kelas ($K = 4$):
  1. `0 — Normal` (Mata sehat, pupil gelap jernih, sklera bersih)
  2. `1 — Cataract` (Kekeruhan/opasitas lensa sentral pada area pupil)
  3. `2 — Conjunctivitis` (Hiperemia vaskular / kemerahan difus pada sklera)
  4. `3 — Pterygium` (Pertumbuhan jaringan fibrovaskular berbentuk baji ke limbus kornea)
- **Fungsi Objektif**: Minimalisasi *Categorical Cross-Entropy Loss* dengan regularisasi L2 (*weight decay*) dan *Dropout* untuk mencegah *overfitting*, serta *Global Magnitude Pruning* + kuantisasi FP16 dan INT8 guna memperkecil ukuran model pada deployment edge/mobile.

---

## 3. Rancangan Solusi Teknis
1. **Model AI & Optimasi (Komponen 1)**:
   - Arsitektur 4-layer Convolutional Neural Network (CNN) dengan *Global Average Pooling* dan *Dense Head* (`26.020` parameter).
   - Optimasi: Augmentasi data online (*flip*, *brightness/contrast jitter*), L2 *Weight Decay*, *Dropout (0.2)*, *Cosine Annealing LR*, *Magnitude Pruning (35%)*, serta konversi ke format **ONNX** dalam 3 varian presisi: **FP32**, **FP16**, dan **Per-Channel INT8 (`DequantizeLinear`)**.
2. **Aplikasi Multi-Platform (Komponen 2)**:
   - **Platform 1 — Mobile-First PWA & Web Dashboard**: Menjalankan inferensi langsung di browser/HP melalui `onnxruntime-web` (WASM) tanpa mengirim foto pasien ke server (*privacy-preserving edge AI*), lengkap dengan dukungan kamera HP/WebRTC dan galeri uji klinis.
   - **Platform 2 — Cloud REST API**: Server Node.js Express dengan `onnxruntime-node` (`/api/predict`, `/api/compare`) untuk integrasi sistem klinik/EMR.
   - **Platform 3 — Desktop Clinical CLI**: Aplikasi terminal lokal (`src/desktop/cli.js`) untuk pemindaian batch folder citra pasien dan audit konsistensi antar varian model.
3. **Pengujian & Evaluasi (Komponen 3)**:
   - Metrik klasifikasi: *Accuracy, Precision, Recall, F1-Score, Confusion Matrix* pada 180 citra *held-out Test Set*.
   - Metrik sistem: Ukuran model (KB), rasio kompresi, latensi (Mean, P50, P95, P99 ms), penggunaan RAM (MB), serta konsistensi prediksi lintas platform.

---

## 4. Jadwal Pelaksanaan (Minggu 09 – 16)
- **Minggu 09–10**: Pembentukan kelompok, perumusan masalah medis, desain generator & kurasi dataset citra mata, pengumpulan Proposal Konsep.
- **Minggu 11–12**: Pelatihan CNN, penanganan overfitting, *pruning*, dan ekspor model ONNX (FP32, FP16, INT8).
- **Minggu 13–14**: Pengembangan Mobile/Web PWA (`onnxruntime-web`), Cloud REST API (`onnxruntime-node`), dan Desktop CLI.
- **Minggu 15**: Pengujian kinerja komputasi, validasi konsistensi lintas platform, dan penyusunan makalah ilmiah akhir.
- **Minggu 16**: Presentasi kelompok, *live demo* multi-platform, dan penilaian UAS.
