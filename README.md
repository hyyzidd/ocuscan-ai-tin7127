# OcuScan AI — Skrining Katarak & Penyakit Mata Multi-Platform (All-in-One)

> **Tugas Besar Project UAS Kelompok | TIN7127 Kecerdasan Buatan (Semester 5)**  
> **Domain:** *Smart Healthcare & Medical Diagnostics* — Pengenalan citra medis mata (*Normal, Cataract, Conjunctivitis, Pterygium*) menggunakan model **CNN ONNX terkompresi (FP32 / FP16 / INT8)** secara konsisten pada **4 platform terintegrasi**: Native Android App, Web Dashboard/PWA, Cloud REST API, dan Desktop Clinical CLI.

---

## Arsitektur Sistem Multi-Platform (4 Platform Terintegrasi)

```mermaid
flowchart LR
    D["Dataset Citra Mata<br/>1.200 RGB 64x64 (Sintetis Terkurasi)"] --> T["Pelatihan CNN + Anti-Overfitting<br/>(Augmentasi, L2, Dropout, Cosine LR)"]
    T --> O["Optimasi & Ekspor ONNX<br/>Pruning 35% + FP16 / INT8"]
    O --> P1["Platform 1: Native Android App<br/>OcuScanAI.apk (Kamera Live + Grafik Identik)"]
    O --> P2["Platform 2: Web Dashboard / PWA<br/>onnxruntime-web (WASM Lokal + Kamera Live)"]
    O --> P3["Platform 3: Cloud REST API<br/>Express + onnxruntime-node (LAN Wi-Fi)"]
    O --> P4["Platform 4: Desktop Clinical CLI<br/>Batch Scan & Live Parity Test"]
```

---

## Fitur Utama yang Selaras di Web & Android App

1. **Skrining Mata & Kamera Live:**
   - **Kamera Live dengan retikel lingkaran pemusatan pupil** (WebRTC di Web, `Camera2` native di Android), tombol balik kamera, unggah foto galeri, dan **12 sampel citra uji klinis** (*Normal, Cataract, Conjunctivitis, Pterygium*).
   - Pratinjau **Citra Input Asli** & **Tensor CNN `64×64`** sebelum masuk ke jaringan saraf.
   - **Dual Inference Mode:** Offline/Edge langsung di perangkat (`onnxruntime-web` WASM di Web, Pure-Java ONNX CNN Engine di Android) maupun **Cloud REST API** di laptop.
   - Pilihan 3 varian model (`INT8`, `FP16`, `FP32`) + tombol **Bandingkan FP32 vs FP16 vs INT8**.
   - Banner diagnosis berwarna, **grafik batang probabilitas 4 kelas**, **4 indikator biomarker visual**, serta rekomendasi klinis.
2. **Evaluasi & Benchmark (Grafik Asli di Kedua Platform):**
   - 4 KPI Cards, **grafik batang kompresi ukuran model**, tabel perbandingan metrik, **Confusion Matrix `4×4` berwarna**, **kurva Accuracy (Train vs Val)**, dan **kurva Loss (Train vs Val)**.
   - Tombol live **Uji Konsistensi Mobile vs Cloud API (4 Kelas)** di Android & tabel validasi lintas platform.
3. **Riwayat & Arsitektur:**
   - Riwayat pemindaian lokal + sinkronisasi Cloud API.
   - Pengaturan koneksi Wi-Fi LAN laptop ke HP + tombol **Unduh Mobile APK** langsung dari pojok kanan atas Web Dashboard.

---

## Ringkasan Hasil Evaluasi (180 Citra Held-Out Test Set)

| Varian Model ONNX | Ukuran File | Reduksi Ukuran | Accuracy | Macro F1 | Latensi Mean | Latensi P95 |
|---|---:|---:|---:|---:|---:|---:|
| **FP32 Baseline** | 103,09 KB | 0% (1,00×) | 96,11% | 96,11% | 0,247 ms | 0,507 ms |
| **FP16 + Pruned (35%)** | 52,96 KB | **48,63%** (1,95×) | 96,11% | 96,11% | 0,278 ms | 0,496 ms |
| **INT8 + Pruned (35%)** | **28,95 KB** | **71,92%** (3,56×) | **96,11%** | **96,11%** | 0,679 ms | 1,029 ms |

- **Konsistensi Lintas Varian (FP32 ↔ INT8):** **97,78%**
- **Konsistensi Desktop Node ↔ Cloud REST API:** **100%** (max |Δp| = `0`)
- **Konsistensi Pure-Java Android ONNX Engine ↔ `onnxruntime-node`:** max |Δp| = **`0.0000006`** pada seluruh varian (FP32, FP16, INT8)

> **Catatan Transparansi Dataset:** Dataset 1.200 citra mata anterior (`data/dataset_rgb.bin`) dibangkitkan secara terkurasi (*synthetic-realistic*) melalui `src/ml/generate_dataset.js` untuk keperluan simulasi, penelitian, dan demo akademik. Sistem ini merupakan pendukung keputusan (*decision support*) dan tidak menggantikan diagnosis dokter spesialis mata.

---

## Struktur Repositori

```text
ocuscan-ai/
├── data/
│   ├── dataset_rgb.bin               # 1.200 citra RGB 64x64 terkurasi
│   ├── dataset_manifest.json         # Split terstratifikasi 840 Train / 180 Val / 180 Test
│   └── samples/                      # 12 sampel PNG held-out siap uji
├── mobile-android/                   # Native Android App (Java + Camera2 + ONNX Engine)
│   ├── build_apk.ps1                 # Skrip build APK otomatis (aapt2 + javac + d8 + apksigner)
│   ├── build/OcuScanAI.apk           # APK siap instal (~334 KB, offline FP32/FP16/INT8 + grafik lengkap)
│   └── app/src/main/
│       ├── assets/                   # 3 model ONNX + 12 PNG sampel + JSON evaluasi & training
│       └── java/id/ac/tin7127/ocuscan/
├── models/
│   ├── ocuscan_cnn_fp32.onnx         # Model CNN baseline FP32 (103,09 KB)
│   ├── ocuscan_cnn_fp16.onnx         # Model Pruned + Float16 (52,96 KB)
│   ├── ocuscan_cnn_int8.onnx         # Model Pruned + Per-Channel INT8 (28,95 KB)
│   └── training_history.json         # Kurva akurasi/loss 18 epoch & statistik pruning
├── src/
│   ├── ml/                           # Generator dataset, trainer CNN, ONNX builder, engine
│   ├── api/server.js                 # Cloud REST API + Web Dashboard Host + APK Host
│   ├── desktop/cli.js                # Desktop Clinical CLI (batch, compare, parity test)
│   ├── eval/benchmark.js             # Benchmark akurasi, kompresi, latensi, RAM, konsistensi
│   └── web/public/                   # Web Dashboard / PWA (Kamera Live + WASM + Grafik)
├── reports/
├── docs/
├── tests/verify_all.js
├── START_OCUSCAN.bat                 # Peluncur All-in-One Windows
└── START_DESKTOP_CLI.bat             # Peluncur Desktop CLI Windows
```

---

## Cara Menjalankan Proyek

```bash
# 1. Instal dependensi (hanya pertama kali)
npm install

# 2. Jalankan Server All-in-One (Web Dashboard + Cloud REST API + Hosting Android APK)
npm run start:all
# Atau klik ganda START_OCUSCAN.bat

# 3. Jalankan Desktop Clinical CLI (terminal terpisah)
npm run desktop
# Uji konsistensi live Desktop vs Cloud API:
node src/desktop/cli.js --parity http://localhost:3000

# 4. Pengujian & Build Ulang APK (opsional)
npm test
npm run evaluate
npm run build:apk
```
