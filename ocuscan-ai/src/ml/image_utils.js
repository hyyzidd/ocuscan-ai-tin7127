/**
 * Shared Image Preprocessing, Tensor Contract, and Clinical Metadata for OcuScan AI.
 * Used identically across Training, Cloud API, Desktop CLI, and Evaluation.
 */

const IMG_SIZE = 64;
const CHANNELS = 3;
const INPUT_LEN = CHANNELS * IMG_SIZE * IMG_SIZE; // 12288

const CLASSES = [
  {
    id: 0,
    name: 'Normal',
    labelId: 'Mata Normal (Lensa Jernih)',
    severity: 'Normal / Sehat',
    urgency: 'Rutin (Pemeriksaan tahunan)',
    color: '#10b981',
    description: 'Struktur kornea, iris, dan pupil tampak jernih tanpa tanda kekeruhan lensa atau hiperemia vaskular signifikan.',
    recommendation: 'Pertahankan kesehatan mata dengan pencahayaan cukup, istirahat layar berkala (aturan 20-20-20), dan kontrol rutin 1 kali per tahun.'
  },
  {
    id: 1,
    name: 'Cataract',
    labelId: 'Indikasi Katarak (Kekeruhan Lensa)',
    severity: 'Perlu Evaluasi Dokter Mata',
    urgency: 'Prioritas Sedang–Tinggi (Rujuk Poli Mata)',
    color: '#f59e0b',
    description: 'Terdeteksi pola kekeruhan/opasitas pada area pupil-lensa sentral yang menurunkan kontras optik pupil.',
    recommendation: 'Segera konsultasikan ke dokter spesialis mata (Sp.M) untuk pemeriksaan slit-lamp guna menilai derajat kekeruhan lensa dan kebutuhan terapi/fakoemulsifikasi.'
  },
  {
    id: 2,
    name: 'Conjunctivitis',
    labelId: 'Indikasi Konjungtivitis (Mata Merah)',
    severity: 'Inflamasi Akut / Infeksi Permukaan',
    urgency: 'Prioritas Sedang (1–2 hari)',
    color: '#ef4444',
    description: 'Terdeteksi peningkatan vaskularisasi kemerahan (hiperemia) difus pada area konjungtiva/sklera mata.',
    recommendation: 'Hindari mengucek mata, jaga kebersihan tangan, hentikan pemakaian lensa kontak sementara, dan periksakan ke fasilitas kesehatan untuk evaluasi etiologi (bakteri/virus/alergi).'
  },
  {
    id: 3,
    name: 'Pterygium',
    labelId: 'Indikasi Pterigium (Jaringan Fibrovaskular)',
    severity: 'Lesi Pertumbuhan Konjungtiva',
    urgency: 'Prioritas Terjadwal (Konsultasi Sp.M)',
    color: '#8b5cf6',
    description: 'Terdeteksi pola jaringan fibrovaskular berbentuk baji/segitiga yang menjalar dari tepi sklera menuju limbus kornea.',
    recommendation: 'Gunakan pelindung sinar UV (kacamata anti-UV) di luar ruangan dan konsultasikan ke dokter mata untuk memantau progresivitas invasi ke kornea.'
  }
];

/**
 * Deterministic Mulberry32 PRNG for reproducible dataset generation and splits.
 */
function createRng(seed = 71272026) {
  let a = seed >>> 0;
  return function next() {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randUniform(rng, min, max) {
  return min + (max - min) * rng();
}

function randNormal(rng, mean = 0, std = 1) {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z0 = Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
  return mean + z0 * std;
}

function clampByte(v) {
  return v < 0 ? 0 : v > 255 ? 255 : Math.round(v);
}

/**
 * Resize RGBA buffer (bilinear) to 64x64 and convert to NCHW Float32Array normalized to [-1, 1].
 * Preprocessing contract: x_norm = pixel / 127.5 - 1.0
 */
function rgbaToNchwFloat32(rgba, srcWidth, srcHeight) {
  const out = new Float32Array(INPUT_LEN);
  const planeSize = IMG_SIZE * IMG_SIZE;

  for (let y = 0; y < IMG_SIZE; y++) {
    const sy = ((y + 0.5) * srcHeight) / IMG_SIZE - 0.5;
    const y0 = Math.max(0, Math.floor(sy));
    const y1 = Math.min(srcHeight - 1, y0 + 1);
    const fy = Math.max(0, sy - y0);

    for (let x = 0; x < IMG_SIZE; x++) {
      const sx = ((x + 0.5) * srcWidth) / IMG_SIZE - 0.5;
      const x0 = Math.max(0, Math.floor(sx));
      const x1 = Math.min(srcWidth - 1, x0 + 1);
      const fx = Math.max(0, sx - x0);

      const idx00 = (y0 * srcWidth + x0) * 4;
      const idx10 = (y0 * srcWidth + x1) * 4;
      const idx01 = (y1 * srcWidth + x0) * 4;
      const idx11 = (y1 * srcWidth + x1) * 4;

      const w00 = (1 - fx) * (1 - fy);
      const w10 = fx * (1 - fy);
      const w01 = (1 - fx) * fy;
      const w11 = fx * fy;

      const r = rgba[idx00] * w00 + rgba[idx10] * w10 + rgba[idx01] * w01 + rgba[idx11] * w11;
      const g = rgba[idx00 + 1] * w00 + rgba[idx10 + 1] * w10 + rgba[idx01 + 1] * w01 + rgba[idx11 + 1] * w11;
      const b = rgba[idx00 + 2] * w00 + rgba[idx10 + 2] * w10 + rgba[idx01 + 2] * w01 + rgba[idx11 + 2] * w11;

      const pIdx = y * IMG_SIZE + x;
      out[pIdx] = r / 127.5 - 1.0;
      out[planeSize + pIdx] = g / 127.5 - 1.0;
      out[2 * planeSize + pIdx] = b / 127.5 - 1.0;
    }
  }
  return out;
}

/**
 * Convert NCHW Float32Array ([-1, 1]) back to packed RGB Uint8Array (H*W*3) for PNG export.
 */
function nchwFloat32ToRgbBytes(tensor, offset = 0) {
  const planeSize = IMG_SIZE * IMG_SIZE;
  const rgb = new Uint8Array(planeSize * 3);
  for (let i = 0; i < planeSize; i++) {
    const r = (tensor[offset + i] + 1.0) * 127.5;
    const g = (tensor[offset + planeSize + i] + 1.0) * 127.5;
    const b = (tensor[offset + 2 * planeSize + i] + 1.0) * 127.5;
    rgb[i * 3] = clampByte(r);
    rgb[i * 3 + 1] = clampByte(g);
    rgb[i * 3 + 2] = clampByte(b);
  }
  return rgb;
}

/**
 * Compute interpretable ocular visual biomarkers from a normalized NCHW Float32 tensor.
 * Used as supplementary clinical indicators alongside CNN logits.
 */
function computeOcularBiomarkers(nchwTensor) {
  const plane = IMG_SIZE * IMG_SIZE;
  let centerLumSum = 0;
  let centerSatSum = 0;
  let centerCount = 0;

  let scleraRedSum = 0;
  let scleraCount = 0;

  let nasalFleshSum = 0;
  let nasalCount = 0;
  let temporalFleshSum = 0;
  let temporalCount = 0;

  const cx = IMG_SIZE / 2;
  const cy = IMG_SIZE / 2;

  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const idx = y * IMG_SIZE + x;
      const r = (nchwTensor[idx] + 1.0) * 0.5;
      const g = (nchwTensor[plane + idx] + 1.0) * 0.5;
      const b = (nchwTensor[2 * plane + idx] + 1.0) * 0.5;
      const dist = Math.hypot(x - cx, y - cy);

      if (dist <= 9.5) {
        const lum = 0.299 * r + 0.587 * g + 0.114 * b;
        const maxC = Math.max(r, g, b);
        const minC = Math.min(r, g, b);
        const sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0;
        centerLumSum += lum;
        centerSatSum += sat;
        centerCount++;
      }

      if (dist >= 16 && dist <= 28 && Math.abs(y - cy) <= 13) {
        const rednessExcess = Math.max(0, r - 0.5 * (g + b));
        scleraRedSum += rednessExcess;
        scleraCount++;

        const fleshScore = Math.max(0, r - b * 0.9) * (1.0 - Math.abs(g - 0.55));
        if (x < cx - 8) {
          nasalFleshSum += fleshScore;
          nasalCount++;
        } else if (x > cx + 8) {
          temporalFleshSum += fleshScore;
          temporalCount++;
        }
      }
    }
  }

  const centralOpacityIndex = Number(((centerLumSum / Math.max(1, centerCount)) * 100).toFixed(1));
  const pupilClarityScore = Number(Math.max(0, 100 - centralOpacityIndex * 1.15).toFixed(1));
  const scleralHyperemiaIndex = Number(((scleraRedSum / Math.max(1, scleraCount)) * 250).toFixed(1));
  const limbalAsymmetry = Number(
    (Math.abs((nasalFleshSum / Math.max(1, nasalCount)) - (temporalFleshSum / Math.max(1, temporalCount))) * 200).toFixed(1)
  );

  return {
    centralOpacityIndex,
    pupilClarityScore,
    scleralHyperemiaIndex,
    limbalAsymmetry,
    pupilSaturationPct: Number(((centerSatSum / Math.max(1, centerCount)) * 100).toFixed(1))
  };
}

module.exports = {
  IMG_SIZE,
  CHANNELS,
  INPUT_LEN,
  CLASSES,
  createRng,
  randUniform,
  randNormal,
  clampByte,
  rgbaToNchwFloat32,
  nchwFloat32ToRgbBytes,
  computeOcularBiomarkers
};
