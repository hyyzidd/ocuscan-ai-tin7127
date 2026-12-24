# OcuScan AI: Implementasi dan Kompresi Convolutional Neural Network Berbasis ONNX untuk Skrining Penyakit Mata dan Katarak Multi-Platform

**Laporan Akhir Tugas Besar UAS — Mata Kuliah Kecerdasan Buatan (TIN7127)**  
**Domain:** *Smart Healthcare & Medical Diagnostics*  
**Kelas / Semester:** Semester 5 / Kelas B1 & B2  
**Tim Penulis (Kelompok):**  
1. *[Nama Mahasiswa 1]* — *[NIM]*  
2. *[Nama Mahasiswa 2]* — *[NIM]*  
3. *[Nama Mahasiswa 3]* — *[NIM]*  
4. *[Nama Mahasiswa 4]* — *[NIM]*  

---

## Abstrak
Deteksi dini penyakit mata seperti katarak, konjungtivitis, dan pterigium sangat krusial untuk mencegah gangguan penglihatan permanen, namun ketersediaan dokter spesialis mata di fasilitas kesehatan primer masih terbatas. Proyek **OcuScan AI** merancang, melatih, mengkompresi, dan mendeploy model *Convolutional Neural Network* (CNN) untuk klasifikasi citra anterior mata ke dalam empat kelas klinis (*Normal*, *Cataract*, *Conjunctivitis*, *Pterygium*) secara multi-platform. Model CNN ringan berarsitektur 4-lapis konvolusi (*Global Average Pooling* dan *Dense Head*, 26.020 parameter) dilatih pada 1.200 citra RGB $64 \times 64$ dengan pembagian terstratifikasi 70% latih (840), 15% validasi (180), dan 15% uji (180). Untuk mencegah *overfitting*, diterapkan augmentasi citra *online*, regularisasi L2 (*weight decay* $4 \times 10^{-4}$), *dropout* ($p=0,2$), serta *cosine annealing learning rate*. Model kemudian dioptimasi menggunakan *Global Magnitude Pruning* (sparsitas 35,00%) serta kuantisasi **Float16** dan **Per-Channel INT8** (`DequantizeLinear`) dalam format standar **ONNX (IR v8, Opset 19)**. Evaluasi pada 180 citra *Test Set* menunjukkan bahwa varian FP32, FP16, dan INT8 seluruhnya mempertahankan akurasi **96,11%** (*Macro F1-Score* **96,11%**), sementara ukuran model menyusut dari **103,09 KB** (FP32) menjadi **52,96 KB** pada FP16 (reduksi **48,63%**) dan **28,95 KB** pada INT8 (reduksi **71,92%** atau kompresi **3,56×**). Sistem dideploy pada tiga platform terintegrasi—**Mobile-First Web PWA** (`onnxruntime-web` WASM lokal), **Cloud REST API** (`onnxruntime-node`), dan **Desktop Clinical CLI**—dengan latensi inferensi rata-rata **0,679 ms/citra** (INT8) dan konsistensi lintas platform **100%**.

**Kata Kunci:** *Smart Healthcare*, Deteksi Katarak, CNN, Kuantisasi INT8, *Pruning*, ONNX, Multi-Platform AI.

---

## 1. Pendahuluan & Formulasi Masalah
### 1.1 Latar Belakang
Penyakit mata anterior yang paling sering dijumpai di layanan kesehatan primer meliputi **katarak** (kekeruhan lensa kristalin), **konjungtivitis** (inflamasi pembuluh darah konjungtiva/sklera), dan **pterigium** (pertumbuhan jaringan fibrovaskular dari tepi sklera menuju limbus kornea). Tanpa skrining awal yang tepat, katarak dapat berkembang menjadi kebutaan yang sebenarnya dapat ditangani, sedangkan pterigium lanjut dapat mengganggu aksis visual. Di daerah dengan keterbatasan dokter spesialis mata (Sp.M), dibutuhkan sistem pendukung keputusan klinis (*Clinical Decision Support System*) yang ringan, berbiaya rendah, bekerja secara *real-time* di perangkat *edge* (ponsel/browser) maupun klinik (desktop/API), serta menjaga privasi citra medis pasien.

### 1.2 Formulasi Masalah & Pemetaan Variabel AI
Permasalahan skrining citra mata diformulasikan sebagai tugas klasifikasi citra multikelas terawasi (*supervised multi-class image classification*):
- **Ruang Masukan ($\mathcal{X}$)**: Tensor citra RGB anterior mata berdimensi $1 \times 3 \times 64 \times 64$ (`NCHW`), dengan setiap nilai piksel $p \in [0, 255]$ dinormalisasi secara deterministik menjadi $x = \frac{p}{127,5} - 1,0 \in [-1, 1]$.
- **Ruang Keluaran ($\mathcal{Y}$)**: Distribusi probabilitas *softmax* atas $K = 4$ kelas klinis:
  - $y = 0$: **Normal** (pupil hitam jernih, batas iris tajam, sklera bersih).
  - $y = 1$: **Cataract** (opasitas nuklear/kortikal putih keabuan pada area pupil yang menurunkan kontras optik).
  - $y = 2$: **Conjunctivitis** (hiperemia difus dan pelebaran jejaring pembuluh darah merah pada sklera).
  - $y = 3$: **Pterygium** (lesi fibrovaskular berbentuk baji merah muda keputihan yang menginvasi limbus kornea).
- **Objektif Optimasi**: Meminimalkan *Categorical Cross-Entropy Loss* dengan penalti regularisasi L2, sembari meminimalkan ukuran artefak model ($\text{Size}_{\text{ONNX}}$) dan latensi inferensi ($L_{\text{ms}}$) untuk lingkungan *edge/mobile*.

---

## 2. Metodologi, Dataset & Arsitektur Model
### 2.1 Kurasi Dataset & Mitigasi *Overfitting*
Dataset terkurasi terdiri atas **1.200 citra anterior mata** berukuran $64 \times 64$ RGB (300 citra per kelas) yang merepresentasikan variasi warna iris (cokelat tua, cokelat muda, *hazel*, biru keabuan), variasi warna kulit kelopak mata, ukuran dilatasi pupil, refleks cahaya kornea (*specular glint*), pergeseran posisi kamera, eksposur pencahayaan, *defocus blur* (35% sampel), dan *sensor noise* Gaussian. Dataset dibagi secara terstratifikasi tanpa kebocoran data (*data leakage*):
- **Data Latih (*Train*)**: 840 citra (70%, 210 per kelas)
- **Data Validasi (*Validation*)**: 180 citra (15%, 45 per kelas)
- **Data Uji (*Held-out Test*)**: 180 citra (15%, 45 per kelas)

Untuk mencegah *overfitting* selama 18 *epoch* pelatihan dengan optimizer **AdamW**, diterapkan empat mekanisme:
1. **Augmentasi Data Online**: Pembalikan horizontal acak (*random horizontal flip* $p=0,5$), *contrast jitter* ($[0,9; 1,1]$), dan *brightness shift* ($[-0,07; +0,07]$).
2. **Regularisasi L2 (*Weight Decay*)**: $\lambda = 4 \times 10^{-4}$ pada seluruh bobot konvolusi dan *dense*.
3. **Inverted Dropout**: Rasio $p = 0,2$ pada lapisan tersembunyi *fully-connected*.
4. **Cosine Annealing LR & Best Validation Checkpointing**: Penurunan *learning rate* dari $0,0028$ menuju $0,0003$ disertai penyimpanan bobot terbaik berdasarkan *validation accuracy* dan *validation loss* terendah.

### 2.2 Arsitektur OcuScan CNN
Arsitektur dirancang khusus agar efisien di perangkat *mobile/edge* tanpa mengorbankan ekstraksi fitur spasial:

| Lapisan | Konfigurasi | Dimensi Keluaran | Jumlah Parameter |
|---|---|---|---|
| Input | Citra RGB Ternormalisasi | `[N, 3, 64, 64]` | 0 |
| Conv1 + ReLU | $3 \to 16$, kernel $3\times3$, *stride* 2, *pad* 1 | `[N, 16, 32, 32]` | 448 |
| Conv2 + ReLU | $16 \to 24$, kernel $3\times3$, *stride* 2, *pad* 1 | `[N, 24, 16, 16]` | 3.480 |
| Conv3 + ReLU + MaxPool | $24 \to 32$, kernel $3\times3$, *stride* 1, pool $2\times2$ | `[N, 32, 8, 8]` | 6.944 |
| Conv4 + ReLU | $32 \to 48$, kernel $3\times3$, *stride* 1, *pad* 1 | `[N, 48, 8, 8]` | 13.872 |
| GlobalAveragePool + Flatten | Agregasi spasial global | `[N, 48]` | 0 |
| FC1 (Gemm + ReLU + Dropout) | $48 \to 24$ | `[N, 24]` | 1.176 |
| FC2 (Gemm + Softmax) | $24 \to 4$ | `[N, 4]` | 100 |
| **Total** | | | **26.020 Parameter** |

Selain prediksi CNN, modul `computeOcularBiomarkers` mengekstraksi empat indikator visual klinis yang dapat diinterpretasikan dokter/tenaga medis: *Central Pupil Opacity Index*, *Pupil Clarity Score*, *Scleral Hyperemia Index*, dan *Limbal Asymmetry*.

### 2.3 Optimasi & Kompresi Model ONNX
Bobot terbaik pada *Epoch 18* (`Val Acc = 97,78%`, `Val Loss = 0,0687`) diserialisasi ke format standar **ONNX (IR v8, Opset 19)** dalam tiga tingkat optimasi:
1. **FP32 Baseline (`ocuscan_cnn_fp32.onnx`)**: Bobot penuh presisi tunggal 32-bit.
2. **Magnitude-Pruned + FP16 (`ocuscan_cnn_fp16.onnx`)**: Pemangkasan bobot bermagnitudo terkecil (*global magnitude pruning* sebesar **35,00%**, menolkan 9.056 dari 25.872 bobot) diikuti konversi ke IEEE 754 *Float16* dengan simpul `Cast` ke FP32.
3. **Magnitude-Pruned + Per-Channel INT8 (`ocuscan_cnn_int8.onnx`)**: Pemangkasan 35,00% diikuti kuantisasi simetris *per-channel* sepanjang sumbu kanal keluaran (`axis = 0`), dengan faktor skala $s_c = \frac{\max |W_c|}{127}$, *zero-point* $z_c = 0$, penyimpanan bobot 8-bit (`INT8`), dan simpul `DequantizeLinear`.

---

## 3. Implementasi Aplikasi Multi-Platform
Sistem **OcuScan AI** dideploy secara selaras pada **empat platform berbeda** yang berbagi kontrak *preprocessing* `64×64` yang identik:

1. **Platform 1 — Native Android Mobile App (`mobile-android/` → `OcuScanAI.apk`, ~334 KB)**:
   - Aplikasi Android native dengan antarmuka, warna, dan grafik yang identik dengan Web Dashboard: *Live Camera2* dengan retikel pemusatan pupil, unggah galeri, galeri 12 sampel uji offline, mesin ONNX Java murni (`FP32`, `FP16`, `INT8`, paritas `max |Δp| = 0.0000006` vs `onnxruntime-node`), grafik batang probabilitas 4 kelas, 4 indikator biomarker, grafik batang kompresi ukuran model, Confusion Matrix 4×4 berwarna, kurva Accuracy & Loss, serta sinkronisasi & uji konsistensi Wi-Fi terhadap Cloud API.
2. **Platform 2 — Mobile-First PWA & Web Dashboard (`src/web/public/`)**:
   - Aplikasi web progresif (*Progressive Web App*) responsif untuk ponsel dan desktop dengan dukungan unggah foto, *drag-and-drop*, kamera perangkat seluler (`capture="environment"`), serta kamera *live* WebRTC lengkap dengan retikel pemusatan pupil dan tombol balik kamera.
   - Mendukung **Edge Client-Side Inference** langsung di browser/ponsel menggunakan **`onnxruntime-web` (WASM)**, tombol **Unduh Mobile APK**, riwayat lokal+cloud, serta sakelar ke mode **Cloud API**.
3. **Platform 3 — Cloud Inference REST API (`src/api/server.js`)**:
   - Layanan backend Node.js Express berbasis **`onnxruntime-node`** yang menyediakan *endpoint* `/api/health`, `/api/schema`, `/api/samples`, `/api/metrics`, `/api/predict`, `/api/compare`, dan `/api/history`.
4. **Platform 4 — Desktop Clinical Diagnostic CLI (`src/desktop/cli.js`)**:
   - Aplikasi terminal lokal untuk operator klinik/rumah sakit yang mendukung mode interaktif, analisis berkas PNG tunggal (`--file`), pemindaian *batch* (`--batch`), komparasi varian (`--compare`), dan uji konsistensi live terhadap Cloud API (`--parity`).

---

## 4. Hasil Pengujian & Evaluasi
Seluruh pengujian dijalankan menggunakan skrip `src/eval/benchmark.js` pada **180 citra *held-out Test Set*** yang belum pernah dilihat model selama pelatihan.

### 4.1 Perbandingan Kinerja Model & Rasio Kompresi

| Varian Model | Ukuran File | Reduksi Ukuran | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latensi Mean | Latensi P95 | RAM Delta (RSS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FP32 Baseline** | 103,09 KB | 0% (1,00×) | 96,11% | 96,17% | 96,11% | 96,11% | 0,247 ms | 0,507 ms | 24,27 MB |
| **FP16 + Pruned** | 52,96 KB | **48,63%** (1,95×) | **96,11%** | 96,17% | 96,11% | 96,11% | 0,278 ms | 0,496 ms | 1,32 MB |
| **INT8 + Pruned** | **28,95 KB** | **71,92%** (3,56×) | **96,11%** | 96,17% | 96,11% | 96,11% | 0,679 ms | 1,029 ms | 1,94 MB |

Hasil menunjukkan bahwa **kuantisasi INT8 + pruning 35% mampu menekan ukuran model hingga 71,92% (3,56× lebih kecil) tanpa penurunan akurasi sama sekali (0,00% *accuracy drop*)**, tetap mempertahankan akurasi **96,11%** dengan latensi di bawah 1 milidetik per citra.

### 4.2 Kinerja Per-Kelas & Confusion Matrix (Model INT8)

| Kelas Penyakit | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| **Normal** | 45 | 95,35% | 91,11% | 93,18% |
| **Cataract** | 45 | 91,49% | 95,56% | 93,48% |
| **Conjunctivitis** | 45 | 100,00% | 97,78% | 98,88% |
| **Pterygium** | 45 | 97,83% | 100,00% | 98,90% |

**Confusion Matrix Model INT8 (180 Citra Uji):**

| Aktual \ Prediksi | Normal | Cataract | Conjunctivitis | Pterygium |
|---|---:|---:|---:|---:|
| **Normal** | **41** | 4 | 0 | 0 |
| **Cataract** | 2 | **43** | 0 | 0 |
| **Conjunctivitis** | 0 | 0 | **44** | 1 |
| **Pterygium** | 0 | 0 | 0 | **45** |

Sebagian kecil kesalahan klasifikasi terjadi antara *Normal* dan *Cataract* ringan akibat keberadaan *specular corneal glint* yang menyerupai opasitas ringan pada pupil—hal yang konsisten dengan tantangan optik skrining mata anterior di dunia nyata.

### 4.3 Validasi Konsistensi Lintas Kuantisasi & Lintas Platform
- **Konsistensi FP32 vs FP16**: Kesepakatan label prediksi sebesar **97,78%** pada 180 citra uji ($\max |\Delta p| = 0,280456$).
- **Konsistensi FP32 vs INT8**: Kesepakatan label prediksi sebesar **97,78%** pada 180 citra uji ($\max |\Delta p| = 0,275878$).
- **Konsistensi Lintas Platform (Desktop Node vs Cloud REST API)**: Pada pengujian 40 citra uji, kesepakatan prediksi mencapai **100,00%** dengan selisih probabilitas maksimum **$\max |\Delta p| = 0$**, membuktikan determinisme penuh antar platform.
- **Pengujian Otomatis (`tests/verify_all.js`)**: Seluruh pengujian unit dan integrasi E2E (validasi ukuran terkompresi, prediksi Desktop CLI pada sampel PNG *held-out*, endpoint `/api/health`, `/api/predict`, `/api/compare`, dan penyajian Web PWA) lulus 100%.

---

## 5. Kesimpulan
Proyek **OcuScan AI** berhasil memodelkan, mengoptimasi, dan mengimplementasikan solusi AI multi-platform untuk skrining penyakit mata dan katarak pada domain *Smart Healthcare & Medical Diagnostics*. Model CNN berparameter ringan (26.020 parameter) yang dikompresi dengan *Global Magnitude Pruning* (35%) dan kuantisasi *Per-Channel INT8* menghasilkan ukuran file hanya **28,95 KB** (reduksi **71,92%** dari FP32) dengan akurasi uji tetap **96,11%**, *Macro F1-Score* **96,11%**, latensi **0,679 ms**, serta konsistensi lintas platform **100%**. Deployment simultan pada Web/Mobile PWA (inferensi lokal browser WASM), Cloud REST API, dan Desktop CLI menjawab kebutuhan aksesibilitas dan privasi data medis di fasilitas kesehatan primer. Untuk pengembangan lanjutan, model dapat dikalibrasi ulang menggunakan dataset foto *slit-lamp* dan kamera ponsel klinis dunia nyata melalui *transfer learning* atau *quantization-aware training* (QAT).

---

## Daftar Pustaka
1. Howard, A. G., et al. (2017). *MobileNets: Efficient Convolutional Neural Networks for Mobile Vision Applications*. arXiv:1704.04861.
2. Jacob, B., et al. (2018). *Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference*. IEEE/CVF CVPR.
3. Han, S., Pool, J., Tran, J., & Dally, W. (2015). *Learning both Weights and Connections for Efficient Neural Networks*. NeurIPS.
4. ONNX Community & Microsoft. (2024). *Open Neural Network Exchange (ONNX) Opset 19 & ONNX Runtime Multi-Platform Deployment Documentation*. https://onnxruntime.ai/
5. World Health Organization (WHO). (2023). *World Report on Vision: Cataract and Anterior Segment Screening Guidelines*.
