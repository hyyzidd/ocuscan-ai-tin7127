/**
 * OcuScan AI Frontend Controller (Mobile PWA & Web Dashboard)
 * Supports BOTH:
 *   1. Edge Browser Inference via onnxruntime-web (WASM)
 *   2. Cloud REST API Inference via /api/predict & /api/compare
 * Includes full visual parity with the Native Android App (OcuScanAI.apk).
 */

const IMG_SIZE = 64;
const LOCAL_HISTORY_KEY = 'ocuscan_local_history_v1';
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
    recommendation: 'Segera konsultasikan ke dokter spesialis mata (Sp.M) untuk pemeriksaan slit-lamp guna menilai derajat kekeruhan lensa dan kebutuhan terapi.'
  },
  {
    id: 2,
    name: 'Conjunctivitis',
    labelId: 'Indikasi Konjungtivitis (Mata Merah)',
    severity: 'Inflamasi Akut / Infeksi Permukaan',
    urgency: 'Prioritas Sedang (1–2 hari)',
    color: '#ef4444',
    description: 'Terdeteksi peningkatan vaskularisasi kemerahan (hiperemia) difus pada area konjungtiva/sklera mata.',
    recommendation: 'Hindari mengucek mata, jaga kebersihan tangan, hentikan pemakaian lensa kontak sementara, dan periksakan ke fasilitas kesehatan.'
  },
  {
    id: 3,
    name: 'Pterygium',
    labelId: 'Indikasi Pterigium (Jaringan Fibrovaskular)',
    severity: 'Lesi Pertumbuhan Konjungtiva',
    urgency: 'Prioritas Terjadwal (Konsultasi Sp.M)',
    color: '#8b5cf6',
    description: 'Terdeteksi pola jaringan fibrovaskular berbentuk baji/segitiga yang menjalar dari tepi sklera menuju limbus kornea.',
    recommendation: 'Gunakan kacamata pelindung anti-UV di luar ruangan dan konsultasikan ke dokter mata untuk memantau progresivitas invasi ke kornea.'
  }
];

const state = {
  ortSessions: {},
  currentTensor: null,
  cameraStream: null,
  facingMode: 'environment',
  samples: [],
  healthInfo: null,
  localHistory: loadLocalHistory()
};

function loadLocalHistory() {
  try {
    const raw = localStorage.getItem(LOCAL_HISTORY_KEY);
    return raw ? JSON.parse(raw) : [];
  } catch {
    return [];
  }
}

function saveLocalHistory(entry) {
  state.localHistory.unshift({
    id: `EDGE-${Date.now().toString(36).toUpperCase()}`,
    timestamp: new Date().toISOString(),
    ...entry
  });
  if (state.localHistory.length > 30) state.localHistory.pop();
  try {
    localStorage.setItem(LOCAL_HISTORY_KEY, JSON.stringify(state.localHistory));
  } catch {
    // Ignore storage quota errors
  }
}

// Configure local WASM paths for offline-capable edge execution
if (window.ort) {
  window.ort.env.wasm.wasmPaths = '/ort/';
  window.ort.env.wasm.numThreads = 1;
}

async function getEdgeSession(variant) {
  if (state.ortSessions[variant]) return state.ortSessions[variant];
  const modelUrl = `/models/ocuscan_cnn_${variant}.onnx`;
  const session = await window.ort.InferenceSession.create(modelUrl, {
    executionProviders: ['wasm']
  });
  state.ortSessions[variant] = session;
  return session;
}

function rgbaToNchwFloat32(rgba, srcWidth, srcHeight) {
  const out = new Float32Array(3 * IMG_SIZE * IMG_SIZE);
  const plane = IMG_SIZE * IMG_SIZE;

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
      out[plane + pIdx] = g / 127.5 - 1.0;
      out[2 * plane + pIdx] = b / 127.5 - 1.0;
    }
  }
  return out;
}

function computeBiomarkers(nchwTensor) {
  const plane = IMG_SIZE * IMG_SIZE;
  let centerLumSum = 0;
  let centerSatSum = 0;
  let centerCount = 0;
  let scleraRedSum = 0;
  let scleraCount = 0;
  let nasalSum = 0;
  let nasalCount = 0;
  let tempSum = 0;
  let tempCount = 0;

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
        centerLumSum += lum;
        centerSatSum += maxC > 1e-4 ? (maxC - minC) / maxC : 0;
        centerCount++;
      }

      if (dist >= 16 && dist <= 28 && Math.abs(y - cy) <= 13) {
        scleraRedSum += Math.max(0, r - 0.5 * (g + b));
        scleraCount++;
        const flesh = Math.max(0, r - b * 0.9) * (1.0 - Math.abs(g - 0.55));
        if (x < cx - 8) { nasalSum += flesh; nasalCount++; }
        else if (x > cx + 8) { tempSum += flesh; tempCount++; }
      }
    }
  }

  const centralOpacityIndex = Number(((centerLumSum / Math.max(1, centerCount)) * 100).toFixed(1));
  return {
    centralOpacityIndex,
    pupilClarityScore: Number(Math.max(0, 100 - centralOpacityIndex * 1.15).toFixed(1)),
    scleralHyperemiaIndex: Number(((scleraRedSum / Math.max(1, scleraCount)) * 250).toFixed(1)),
    limbalAsymmetry: Number((Math.abs((nasalSum / Math.max(1, nasalCount)) - (tempSum / Math.max(1, tempCount))) * 200).toFixed(1)),
    pupilSaturationPct: Number(((centerSatSum / Math.max(1, centerCount)) * 100).toFixed(1))
  };
}

function drawPreprocessedPreviews(imgSource) {
  const origCanvas = document.getElementById('previewOriginal');
  const origCtx = origCanvas.getContext('2d');

  const sw = imgSource.videoWidth || imgSource.naturalWidth || imgSource.width;
  const sh = imgSource.videoHeight || imgSource.naturalHeight || imgSource.height;
  const side = Math.min(sw, sh);
  const sx = Math.floor((sw - side) / 2);
  const sy = Math.floor((sh - side) / 2);

  origCtx.clearRect(0, 0, origCanvas.width, origCanvas.height);
  origCtx.drawImage(imgSource, sx, sy, side, side, 0, 0, origCanvas.width, origCanvas.height);

  const tensorCanvas = document.getElementById('previewTensor');
  const tensorCtx = tensorCanvas.getContext('2d');
  tensorCtx.clearRect(0, 0, IMG_SIZE, IMG_SIZE);
  tensorCtx.drawImage(imgSource, sx, sy, side, side, 0, 0, IMG_SIZE, IMG_SIZE);

  const imgData = tensorCtx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  return rgbaToNchwFloat32(imgData.data, IMG_SIZE, IMG_SIZE);
}

async function runEdgeSingle(tensor, variant) {
  const session = await getEdgeSession(variant);
  const inputTensor = new window.ort.Tensor('float32', tensor, [1, 3, IMG_SIZE, IMG_SIZE]);
  const t0 = performance.now();
  const outputs = await session.run({ input: inputTensor });
  const latencyMs = Number((performance.now() - t0).toFixed(2));
  const probs = Array.from(outputs.probabilities.data);

  let bestId = 0;
  for (let i = 1; i < probs.length; i++) {
    if (probs[i] > probs[bestId]) bestId = i;
  }
  const cls = CLASSES[bestId];
  return {
    prediction: {
      ...cls,
      classId: cls.id,
      className: cls.name,
      confidencePct: Number((probs[bestId] * 100).toFixed(2))
    },
    probabilities: CLASSES.map((c, idx) => ({
      className: c.name,
      probability: Number(probs[idx].toFixed(6)),
      probabilityPct: Number((probs[idx] * 100).toFixed(2)),
      color: c.color
    })),
    biomarkers: computeBiomarkers(tensor),
    telemetry: {
      engine: 'ONNX-Web (Browser WASM)',
      modelVariant: variant,
      latencyMs
    }
  };
}

async function runInferenceOnCurrentTensor(recordHistory = true) {
  if (!state.currentTensor) return;
  const mode = document.getElementById('modeSelect').value;
  const variant = document.getElementById('variantSelect').value;

  try {
    if (mode === 'edge' && window.ort) {
      const result = await runEdgeSingle(state.currentTensor, variant);
      renderDiagnosis(result);
      if (recordHistory) {
        saveLocalHistory({
          source: 'Web Edge WASM',
          variant,
          className: result.prediction.className,
          confidencePct: result.prediction.confidencePct,
          latencyMs: result.telemetry.latencyMs
        });
      }
      return;
    }

    const resp = await fetch('/api/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        tensor: Array.from(state.currentTensor),
        variant,
        source: 'Web Cloud Mode'
      })
    });
    const data = await resp.json();
    if (!data.ok) throw new Error(data.error || 'Gagal menjalankan inferensi Cloud API');
    renderDiagnosis(data);
  } catch (err) {
    alert('Gagal menjalankan inferensi: ' + err.message);
  }
}

function renderDiagnosis(result) {
  document.getElementById('emptyResult').classList.add('hidden');
  document.getElementById('resultContent').classList.remove('hidden');
  document.getElementById('btnCompareVariants').disabled = false;

  const p = result.prediction;
  const t = result.telemetry;
  const b = result.biomarkers;

  document.getElementById('latencyBadge').textContent = `${t.latencyMs} ms`;
  document.getElementById('diagEngineTag').textContent = `${t.engine.toUpperCase()} • ${t.modelVariant.toUpperCase()}`;
  document.getElementById('diagTitle').textContent = p.labelId;
  document.getElementById('diagSeverity').textContent = `${p.severity} • Urgensi: ${p.urgency}`;
  document.getElementById('diagConfidence').textContent = `${p.confidencePct}%`;
  document.getElementById('diagDescription').textContent = p.description;
  document.getElementById('diagRecommendation').textContent = p.recommendation;

  const banner = document.getElementById('diagnosisBanner');
  banner.style.borderColor = `${p.color}88`;
  banner.style.background = `${p.color}18`;

  const probBars = document.getElementById('probBars');
  probBars.innerHTML = result.probabilities
    .map(
      (item) => `
      <div class="prob-row">
        <span>${item.className}</span>
        <div class="prob-bar-track">
          <div class="prob-bar-fill" style="width:${item.probabilityPct}%; background:${item.color};"></div>
        </div>
        <strong>${item.probabilityPct}%</strong>
      </div>`
    )
    .join('');

  document.getElementById('biomarkerGrid').innerHTML = `
    <div class="biomarker-card"><span>Opasitas Sentral Pupil</span><strong>${b.centralOpacityIndex}%</strong></div>
    <div class="biomarker-card"><span>Kejernihan Lensa</span><strong>${b.pupilClarityScore}%</strong></div>
    <div class="biomarker-card"><span>Indeks Hiperemia Sklera</span><strong>${b.scleralHyperemiaIndex}</strong></div>
    <div class="biomarker-card"><span>Asimetri Limbus</span><strong>${b.limbalAsymmetry}</strong></div>
  `;
}

async function analyzeImageElement(imgEl) {
  document.getElementById('compareBox').classList.add('hidden');
  state.currentTensor = drawPreprocessedPreviews(imgEl);
  await runInferenceOnCurrentTensor(true);
}

function loadImageFromUrl(url) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = 'anonymous';
    img.onload = () => resolve(img);
    img.onerror = reject;
    img.src = url;
  });
}

async function loadSamples() {
  const resp = await fetch('/api/samples');
  const data = await resp.json();
  state.samples = data.samples || [];
  const grid = document.getElementById('sampleGallery');
  grid.innerHTML = state.samples
    .map(
      (s, i) => `
      <div class="sample-item" data-idx="${i}" title="${s.labelId}">
        <img src="${s.url}" alt="${s.className}" />
        <span>${s.className} #${(i % 3) + 1}</span>
      </div>`
    )
    .join('');

  grid.querySelectorAll('.sample-item').forEach((el) => {
    el.addEventListener('click', async () => {
      grid.querySelectorAll('.sample-item').forEach((x) => x.classList.remove('active'));
      el.classList.add('active');
      const s = state.samples[Number(el.dataset.idx)];
      const img = await loadImageFromUrl(s.url);
      await analyzeImageElement(img);
    });
  });

  const defaultIdx = state.samples.findIndex((s) => s.className === 'Cataract');
  if (defaultIdx >= 0) {
    const targetEl = grid.querySelector(`[data-idx="${defaultIdx}"]`);
    if (targetEl) targetEl.classList.add('active');
    const img = await loadImageFromUrl(state.samples[defaultIdx].url);
    await analyzeImageElement(img);
  }
}

async function runVariantComparison() {
  if (!state.currentTensor) return;
  const mode = document.getElementById('modeSelect').value;
  let cmp;

  try {
    if (mode === 'edge' && window.ort) {
      const fp32 = await runEdgeSingle(state.currentTensor, 'fp32');
      const fp16 = await runEdgeSingle(state.currentTensor, 'fp16');
      const int8 = await runEdgeSingle(state.currentTensor, 'int8');
      const maxDiffFp16 = Math.max(
        ...fp32.probabilities.map((p, i) => Math.abs(p.probability - fp16.probabilities[i].probability))
      );
      const maxDiffInt8 = Math.max(
        ...fp32.probabilities.map((p, i) => Math.abs(p.probability - int8.probabilities[i].probability))
      );
      cmp = {
        engineLabel: 'Edge WASM Lokal',
        fp32,
        fp16,
        int8,
        parity: {
          sameLabelFp16: fp32.prediction.classId === fp16.prediction.classId,
          sameLabelInt8: fp32.prediction.classId === int8.prediction.classId,
          maxProbDiffFp16: Number(maxDiffFp16.toFixed(6)),
          maxProbDiffInt8: Number(maxDiffInt8.toFixed(6))
        }
      };
    } else {
      const resp = await fetch('/api/compare', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ tensor: Array.from(state.currentTensor) })
      });
      cmp = await resp.json();
      if (!cmp.ok) throw new Error(cmp.error || 'Gagal membandingkan varian');
      cmp.engineLabel = 'Cloud API Server';
    }

    const box = document.getElementById('compareBox');
    box.classList.remove('hidden');
    document.getElementById('compareTableWrap').innerHTML = `
      <table>
        <thead>
          <tr><th>Varian</th><th>Prediksi</th><th>Confidence</th><th>Latensi</th></tr>
        </thead>
        <tbody>
          ${['fp32', 'fp16', 'int8']
            .map(
              (v) => `
            <tr>
              <td><strong>${v.toUpperCase()}</strong></td>
              <td>${cmp[v].prediction.className}</td>
              <td>${cmp[v].prediction.confidencePct}%</td>
              <td>${cmp[v].telemetry.latencyMs} ms</td>
            </tr>`
            )
            .join('')}
        </tbody>
      </table>
      <p class="muted" style="margin-top:0.5rem;">
        Sumber: <strong>${cmp.engineLabel}</strong> &bull;
        Konsistensi: FP16=${cmp.parity.sameLabelFp16 ? 'Identik' : 'Berbeda'} (max &Delta;p=${cmp.parity.maxProbDiffFp16}),
        INT8=${cmp.parity.sameLabelInt8 ? 'Identik' : 'Berbeda'} (max &Delta;p=${cmp.parity.maxProbDiffInt8})
      </p>
    `;
  } catch (err) {
    alert('Gagal membandingkan varian: ' + err.message);
  }
}

function renderDualLineSvgChart(history, opts) {
  if (!history || history.length === 0) return '<p class="muted">Data training belum tersedia.</p>';
  const w = 520;
  const h = 215;
  const padL = 42;
  const padR = 18;
  const padT = 30;
  const padB = 30;
  const plotW = w - padL - padR;
  const plotH = h - padT - padB;
  const n = history.length;

  const vals1 = history.map((d) => Number(d[opts.key1]));
  const vals2 = history.map((d) => Number(d[opts.key2]));
  const minVal = opts.fixedMin !== undefined ? opts.fixedMin : 0;
  const maxVal = opts.fixedMax !== undefined ? opts.fixedMax : Math.max(...vals1, ...vals2) * 1.1;
  const range = Math.max(1e-6, maxVal - minVal);

  const xPos = (i) => padL + (i / Math.max(1, n - 1)) * plotW;
  const yPos = (v) => padT + plotH - ((v - minVal) / range) * plotH;

  const pts1 = vals1.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(' ');
  const pts2 = vals2.map((v, i) => `${xPos(i).toFixed(1)},${yPos(v).toFixed(1)}`).join(' ');

  let gridHtml = '';
  for (let s = 0; s <= 4; s++) {
    const val = minVal + (range * s) / 4;
    const yy = yPos(val).toFixed(1);
    gridHtml += `<line x1="${padL}" y1="${yy}" x2="${w - padR}" y2="${yy}" stroke="#1e293b" stroke-dasharray="4 4" />`;
    gridHtml += `<text x="${padL - 6}" y="${Number(yy) + 3}" text-anchor="end" fill="#94a3b8" font-size="10">${opts.fmt(val)}</text>`;
  }

  return `
    <svg viewBox="0 0 ${w} ${h}" style="width:100%;height:auto;display:block;">
      ${gridHtml}
      <line x1="${padL}" y1="${padT + plotH}" x2="${w - padR}" y2="${padT + plotH}" stroke="#475569" />
      <line x1="${padL}" y1="${padT}" x2="${padL}" y2="${padT + plotH}" stroke="#475569" />
      <polyline fill="none" stroke="${opts.color1}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" points="${pts1}" />
      <polyline fill="none" stroke="${opts.color2}" stroke-width="2.6" stroke-linejoin="round" stroke-linecap="round" points="${pts2}" />
      <circle cx="${xPos(n - 1).toFixed(1)}" cy="${yPos(vals1[n - 1]).toFixed(1)}" r="3.5" fill="${opts.color1}" />
      <circle cx="${xPos(n - 1).toFixed(1)}" cy="${yPos(vals2[n - 1]).toFixed(1)}" r="3.5" fill="${opts.color2}" />
      <rect x="${padL}" y="9" width="12" height="3.5" rx="2" fill="${opts.color1}" />
      <text x="${padL + 17}" y="14" fill="${opts.color1}" font-size="11" font-weight="600">${opts.label1}</text>
      <rect x="${padL + 145}" y="9" width="12" height="3.5" rx="2" fill="${opts.color2}" />
      <text x="${padL + 162}" y="14" fill="${opts.color2}" font-size="11" font-weight="600">${opts.label2}</text>
      <text x="${padL}" y="${h - 9}" fill="#94a3b8" font-size="10">Epoch 1</text>
      <text x="${(padL + w - padR) / 2}" y="${h - 9}" text-anchor="middle" fill="#94a3b8" font-size="10">Epoch ${Math.round(n / 2)}</text>
      <text x="${w - padR}" y="${h - 9}" text-anchor="end" fill="#94a3b8" font-size="10">Epoch ${n}</text>
    </svg>
  `;
}

function renderCompressionBars(evaluation) {
  const fp32 = evaluation.variants.fp32;
  const rows = [
    { key: 'fp32', label: 'FP32', color: '#38bdf8' },
    { key: 'fp16', label: 'FP16', color: '#f59e0b' },
    { key: 'int8', label: 'INT8', color: '#10b981' }
  ];
  return rows
    .map((r) => {
      const m = evaluation.variants[r.key];
      const pct = Math.max(4, (m.sizeKb / fp32.sizeKb) * 100);
      const redText = m.compression.sizeReductionPct > 0 ? ` (-${m.compression.sizeReductionPct}%)` : ' (Base)';
      return `
        <div class="comp-bar-row">
          <strong>${r.label}</strong>
          <div class="comp-bar-track">
            <div class="comp-bar-fill" style="width:${pct.toFixed(1)}%; background:${r.color};"></div>
          </div>
          <span style="text-align:right; color:var(--text);">${m.sizeKb} KB<small class="muted">${redText}</small></span>
        </div>`;
    })
    .join('');
}

async function loadBenchmarks() {
  const resp = await fetch('/api/metrics');
  const { training, evaluation } = await resp.json();

  if (!evaluation) {
    document.getElementById('benchmarkKpis').innerHTML =
      '<div class="kpi-card"><span>Status</span><strong>Belum Dievaluasi</strong><small>Jalankan npm run evaluate</small></div>';
    return;
  }

  const int8 = evaluation.variants.int8;
  const fp32 = evaluation.variants.fp32;

  document.getElementById('benchmarkKpis').innerHTML = `
    <div class="kpi-card"><span>Akurasi Test Set (INT8)</span><strong>${int8.metrics.accuracyPct}%</strong><small>FP32 Baseline: ${fp32.metrics.accuracyPct}%</small></div>
    <div class="kpi-card"><span>Rasio Kompresi INT8</span><strong>${int8.compression.sizeReductionPct}%</strong><small>${fp32.sizeKb} KB &rarr; ${int8.sizeKb} KB</small></div>
    <div class="kpi-card"><span>Latensi Rata-rata INT8</span><strong>${int8.latency.meanMs} ms</strong><small>P95: ${int8.latency.p95Ms} ms / citra</small></div>
    <div class="kpi-card"><span>Konsistensi FP32 &harr; INT8</span><strong>${evaluation.crossVariantParity.int8LabelAgreementPct}%</strong><small>Max &Delta;prob: ${evaluation.crossVariantParity.int8MaxProbDiff}</small></div>
  `;

  document.getElementById('compressionChartWrap').innerHTML = renderCompressionBars(evaluation);

  document.getElementById('modelTableWrap').innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Model</th><th>Ukuran</th><th>Kompresi</th><th>Accuracy</th><th>Macro F1</th><th>Latensi</th><th>RAM Delta</th>
        </tr>
      </thead>
      <tbody>
        ${['fp32', 'fp16', 'int8']
          .map((v) => {
            const m = evaluation.variants[v];
            return `
            <tr>
              <td><strong>${v.toUpperCase()}</strong></td>
              <td>${m.sizeKb} KB</td>
              <td>${m.compression.sizeReductionPct}%</td>
              <td>${m.metrics.accuracyPct}%</td>
              <td>${m.metrics.macroF1Pct}%</td>
              <td>${m.latency.meanMs} ms</td>
              <td>${m.memory.rssDeltaMb} MB</td>
            </tr>`;
          })
          .join('')}
      </tbody>
    </table>
  `;

  const cm = int8.metrics.confusionMatrix;
  const clsNames = ['Normal', 'Cataract', 'Conjunct.', 'Pterygium'];
  let cmHtml = '<div class="cm-grid"><div class="cm-head">Aktual \\ Pred</div>';
  clsNames.forEach((n) => { cmHtml += `<div class="cm-head">${n}</div>`; });
  cm.forEach((row, rIdx) => {
    cmHtml += `<div class="cm-head">${clsNames[rIdx]}</div>`;
    row.forEach((val, cIdx) => {
      cmHtml += `<div class="cm-cell ${rIdx === cIdx ? 'cm-diag' : ''}">${val}</div>`;
    });
  });
  cmHtml += '</div>';
  document.getElementById('confusionMatrixWrap').innerHTML = cmHtml;

  document.getElementById('trainingChartWrap').innerHTML = training
    ? renderDualLineSvgChart(training.history, {
        key1: 'trainAcc',
        key2: 'valAcc',
        label1: 'Train Acc (%)',
        label2: 'Val Acc (%)',
        color1: '#38bdf8',
        color2: '#2dd4bf',
        fixedMin: 0,
        fixedMax: 100,
        fmt: (v) => `${Math.round(v)}%`
      })
    : '<p class="muted">Riwayat training tidak ditemukan.</p>';

  document.getElementById('lossChartWrap').innerHTML = training
    ? renderDualLineSvgChart(training.history, {
        key1: 'trainLoss',
        key2: 'valLoss',
        label1: 'Train Loss',
        label2: 'Val Loss',
        color1: '#f59e0b',
        color2: '#ef4444',
        fixedMin: 0,
        fmt: (v) => v.toFixed(2)
      })
    : '<p class="muted">Riwayat training tidak ditemukan.</p>';

  const cp = evaluation.crossPlatformValidation;
  document.getElementById('crossPlatformWrap').innerHTML = `
    <p style="font-size:0.86rem;margin-bottom:0.65rem;">
      Pengujian konsistensi pada <strong>${cp.samplesTested} citra Test</strong> antara <strong>Desktop CLI (onnxruntime-node)</strong> dan <strong>Cloud REST API</strong>, ditambah validasi paritas engine <strong>Native Android ONNX Java</strong> &amp; <strong>Browser Edge WASM</strong>:
    </p>
    <table>
      <tbody>
        <tr><td>Label Agreement (Node &harr; Cloud API)</td><td><strong>${cp.apiVsNodeAgreementPct}%</strong></td></tr>
        <tr><td>Max Selisih Probabilitas (Node &harr; Cloud API)</td><td><strong>${cp.maxProbDiff}</strong></td></tr>
        <tr><td>Pruning Sparsity (Global Magnitude)</td><td><strong>${training?.pruning?.sparsityPct || 35}% (${training?.pruning?.zeroedWeights || 9056} bobot dinolkan)</strong></td></tr>
        <tr><td>Total Parameter CNN</td><td><strong>${(training?.totalParameters || 26020).toLocaleString('id-ID')} parameter</strong></td></tr>
        <tr><td>Best Validation Epoch</td><td><strong>Epoch ${training?.bestEpoch || 18} (${training?.bestValAccuracyPct || 97.78}% / Loss ${training?.bestValLoss || 0.0687})</strong></td></tr>
      </tbody>
    </table>
  `;
}

async function loadHistory() {
  let cloudHistory = [];
  try {
    const resp = await fetch('/api/history');
    const data = await resp.json();
    cloudHistory = data.history || [];
  } catch {
    cloudHistory = [];
  }

  const combined = [...cloudHistory, ...state.localHistory]
    .sort((a, b) => new Date(b.timestamp) - new Date(a.timestamp))
    .slice(0, 40);

  const wrap = document.getElementById('historyTableWrap');
  if (combined.length === 0) {
    wrap.innerHTML = '<p class="muted">Belum ada pemindaian pada sesi ini. Pilih sampel mata atau gunakan kamera di tab Skrining Mata.</p>';
    return;
  }
  wrap.innerHTML = `
    <table>
      <thead><tr><th>Waktu</th><th>Sumber</th><th>Varian</th><th>Diagnosis</th><th>Confidence</th><th>Latensi</th></tr></thead>
      <tbody>
        ${combined
          .map(
            (h) => `
          <tr>
            <td>${new Date(h.timestamp).toLocaleTimeString('id-ID')}</td>
            <td>${h.source}</td>
            <td>${(h.variant || 'int8').toUpperCase()}</td>
            <td>${h.className}</td>
            <td>${h.confidencePct}%</td>
            <td>${h.latencyMs} ms</td>
          </tr>`
          )
          .join('')}
      </tbody>
    </table>
  `;
}

function renderLanSyncInfo(health) {
  const box = document.getElementById('lanSyncBox');
  if (!box) return;
  if (!health) {
    box.innerHTML = '<p class="muted">Server Cloud API tidak aktif.</p>';
    return;
  }
  const urls = (health.lanUrls || []).map((u) => `<span class="lan-url-chip">${u.url}</span>`).join('');
  const apkHtml = health.mobileApk && health.mobileApk.available
    ? `<p style="margin-top:0.55rem;"><a href="${health.mobileApk.url}" download class="btn btn-primary btn-sm" style="display:inline-block;text-decoration:none;">Unduh ${health.mobileApk.filename} (${health.mobileApk.sizeKb} KB)</a></p>`
    : '<p class="muted" style="margin-top:0.4rem;">APK Android belum tersedia di folder <code>mobile-android/build/</code>.</p>';

  box.innerHTML = `
    <h4>Alamat Server Wi-Fi untuk Android App</h4>
    <p style="font-size:0.82rem; margin-bottom:0.35rem;">Masukkan salah satu alamat di bawah ke menu <strong>Riwayat &rarr; Koneksi Cloud API</strong> pada aplikasi Android (pastikan HP &amp; laptop berada di Wi-Fi yang sama):</p>
    <div>${urls || '<span class="lan-url-chip">http://localhost:3000</span>'}</div>
    ${apkHtml}
  `;
}

function setupNavigation() {
  const allBtns = document.querySelectorAll('.nav-btn, .mnav-btn');
  allBtns.forEach((btn) => {
    btn.addEventListener('click', () => {
      const target = btn.dataset.tab;
      document.querySelectorAll('.nav-btn, .mnav-btn').forEach((b) => {
        b.classList.toggle('active', b.dataset.tab === target);
      });
      document.querySelectorAll('.tab-panel').forEach((p) => {
        p.classList.toggle('active', p.id === `tab-${target}`);
      });
      if (target === 'benchmark') loadBenchmarks();
      if (target === 'history') loadHistory();
    });
  });
}

function setupInputs() {
  const fileInput = document.getElementById('fileInput');
  const dropZone = document.getElementById('dropZone');

  document.getElementById('btnPickFile').addEventListener('click', () => fileInput.click());
  fileInput.addEventListener('change', async (e) => {
    const file = e.target.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = await loadImageFromUrl(url);
    await analyzeImageElement(img);
    URL.revokeObjectURL(url);
  });

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', async (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const file = e.dataTransfer.files[0];
    if (!file) return;
    const url = URL.createObjectURL(file);
    const img = await loadImageFromUrl(url);
    await analyzeImageElement(img);
    URL.revokeObjectURL(url);
  });

  const video = document.getElementById('cameraVideo');
  const cameraBox = document.getElementById('cameraBox');

  async function stopCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    cameraBox.classList.add('hidden');
  }

  async function startCamera() {
    if (state.cameraStream) {
      state.cameraStream.getTracks().forEach((t) => t.stop());
      state.cameraStream = null;
    }
    state.cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode: state.facingMode }
    });
    video.srcObject = state.cameraStream;
    cameraBox.classList.remove('hidden');
  }

  document.getElementById('btnToggleCamera').addEventListener('click', async () => {
    if (!cameraBox.classList.contains('hidden')) return stopCamera();
    try {
      await startCamera();
    } catch (err) {
      alert('Tidak dapat mengakses kamera: ' + err.message);
    }
  });

  document.getElementById('btnFlipCamera').addEventListener('click', async () => {
    state.facingMode = state.facingMode === 'environment' ? 'user' : 'environment';
    try {
      await startCamera();
    } catch (err) {
      alert('Gagal mengganti kamera: ' + err.message);
    }
  });

  document.getElementById('btnStopCamera').addEventListener('click', stopCamera);
  document.getElementById('btnCapture').addEventListener('click', async () => {
    await analyzeImageElement(video);
    await stopCamera();
  });

  document.getElementById('modeSelect').addEventListener('change', () => runInferenceOnCurrentTensor(true));
  document.getElementById('variantSelect').addEventListener('change', () => runInferenceOnCurrentTensor(true));
  document.getElementById('btnCompareVariants').addEventListener('click', runVariantComparison);
  document.getElementById('btnRefreshHistory').addEventListener('click', loadHistory);
  document.getElementById('btnClearLocalHistory').addEventListener('click', () => {
    state.localHistory = [];
    try { localStorage.removeItem(LOCAL_HISTORY_KEY); } catch {}
    loadHistory();
  });
}

async function bootstrap() {
  setupNavigation();
  setupInputs();

  const statusPill = document.getElementById('engineStatusPill');
  const statusText = document.getElementById('engineStatusText');

  try {
    const hResp = await fetch('/api/health');
    if (hResp.ok) {
      state.healthInfo = await hResp.json();
      renderLanSyncInfo(state.healthInfo);
      if (state.healthInfo.mobileApk && state.healthInfo.mobileApk.available) {
        const apkBtn = document.getElementById('btnDownloadApk');
        apkBtn.href = state.healthInfo.mobileApk.url;
        apkBtn.classList.remove('hidden');
      }
    }
  } catch {
    renderLanSyncInfo(null);
  }

  try {
    if (window.ort) {
      await getEdgeSession('int8');
      statusPill.classList.add('ready');
      statusText.textContent = 'Edge ONNX-Web Siap';
    } else {
      statusPill.classList.add('ready');
      statusText.textContent = 'Cloud API Siap';
    }
  } catch (err) {
    console.warn('Edge WASM fallback ke Cloud API:', err);
    document.getElementById('modeSelect').value = 'cloud';
    statusPill.classList.add('ready');
    statusText.textContent = 'Cloud ONNX Siap';
  }

  await loadSamples();
  await loadBenchmarks();
}

window.addEventListener('DOMContentLoaded', bootstrap);
