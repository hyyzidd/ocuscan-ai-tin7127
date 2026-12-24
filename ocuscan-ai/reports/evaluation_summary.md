# Laporan Evaluasi & Benchmark OcuScan AI

Tanggal Evaluasi: 2026-12-09T07:22:54.755Z
Jumlah Sampel Uji (Held-Out Test Set): **180 citra**

## 1. Perbandingan Kinerja Model & Kompresi

| Varian Model | Ukuran (KB) | Reduksi Ukuran | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latensi Mean (ms) | Latensi P95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FP32 | 103.09 KB | 0% (1x) | 96.11% | 96.17% | 96.11% | 96.11% | 0.247 ms | 0.507 ms |
| FP16 | 52.96 KB | 48.63% (1.95x) | 96.11% | 96.17% | 96.11% | 96.11% | 0.278 ms | 0.496 ms |
| INT8 | 28.95 KB | 71.92% (3.56x) | 96.11% | 96.17% | 96.11% | 96.11% | 0.679 ms | 1.029 ms |

## 2. Metrik Per-Kelas (Model INT8 Terkompresi)

| Kelas | Support | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|
| Normal | 45 | 95.35% | 91.11% | 93.18% |
| Cataract | 45 | 91.49% | 95.56% | 93.48% |
| Conjunctivitis | 45 | 100% | 97.78% | 98.88% |
| Pterygium | 45 | 97.83% | 100% | 98.9% |

## 3. Konsistensi Kuantisasi & Lintas Platform
- **Kesepakatan Prediksi FP32 vs FP16**: 97.78% (max Δprob = 0.280456)
- **Kesepakatan Prediksi FP32 vs INT8**: 97.78% (max Δprob = 0.275878)
- **Konsistensi Desktop Node vs Cloud REST API**: 100% pada 40 citra uji (max Δprob = 0)