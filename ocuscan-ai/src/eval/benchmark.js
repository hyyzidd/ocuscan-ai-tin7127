/**
 * OcuScan AI - Comprehensive Model & Multi-Platform System Evaluation Benchmark
 * Evaluates on the held-out Test Split (180 images):
 *   1. Classification metrics (Accuracy, Macro Precision, Recall, F1, 4x4 Confusion Matrix) for FP32, FP16, INT8
 *   2. Compression & Sparsity comparison (file size KB, compression ratio %)
 *   3. Latency benchmark (mean, P50, P95, P99 ms) & RAM/Memory delta (RSS & Heap MB)
 *   4. Cross-variant parity (FP32 vs FP16, FP32 vs INT8 label agreement & max prob delta)
 *   5. Cross-platform consistency (Direct onnxruntime-node vs Cloud REST API HTTP)
 *
 * Outputs:
 *   - reports/evaluation_report.json
 *   - reports/evaluation_summary.md
 */

const fs = require('fs');
const path = require('path');
const http = require('http');
const ort = require('onnxruntime-node');
const { IMG_SIZE, CHANNELS, INPUT_LEN, CLASSES } = require('../ml/image_utils');
const { createApp } = require('../api/server');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const DATA_DIR = path.join(ROOT_DIR, 'data');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const REPORTS_DIR = path.join(ROOT_DIR, 'reports');

function loadTestSplit() {
  const manifest = JSON.parse(fs.readFileSync(path.join(DATA_DIR, 'dataset_manifest.json'), 'utf-8'));
  const rawBin = fs.readFileSync(path.join(DATA_DIR, 'dataset_rgb.bin'));
  const perImgBytes = IMG_SIZE * IMG_SIZE * CHANNELS;
  const planeSize = IMG_SIZE * IMG_SIZE;

  const testSamples = manifest.splits.test.map((idx) => {
    const t = new Float32Array(INPUT_LEN);
    const base = idx * perImgBytes;
    for (let i = 0; i < planeSize; i++) {
      t[i] = rawBin[base + i * 3] / 127.5 - 1.0;
      t[planeSize + i] = rawBin[base + i * 3 + 1] / 127.5 - 1.0;
      t[2 * planeSize + i] = rawBin[base + i * 3 + 2] / 127.5 - 1.0;
    }
    return { idx, label: manifest.labels[idx], tensor: t };
  });

  return { manifest, testSamples };
}

function computeClassificationMetrics(yTrue, yPred) {
  const k = CLASSES.length;
  const cm = Array.from({ length: k }, () => new Array(k).fill(0));
  let correct = 0;

  for (let i = 0; i < yTrue.length; i++) {
    cm[yTrue[i]][yPred[i]]++;
    if (yTrue[i] === yPred[i]) correct++;
  }

  const perClass = [];
  let sumP = 0;
  let sumR = 0;
  let sumF1 = 0;

  for (let c = 0; c < k; c++) {
    const tp = cm[c][c];
    let fp = 0;
    let fn = 0;
    for (let r = 0; r < k; r++) {
      if (r !== c) {
        fp += cm[r][c];
        fn += cm[c][r];
      }
    }
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    sumP += precision;
    sumR += recall;
    sumF1 += f1;

    perClass.push({
      className: CLASSES[c].name,
      support: tp + fn,
      precisionPct: Number((precision * 100).toFixed(2)),
      recallPct: Number((recall * 100).toFixed(2)),
      f1Pct: Number((f1 * 100).toFixed(2))
    });
  }

  return {
    totalTested: yTrue.length,
    correct,
    accuracyPct: Number(((correct / yTrue.length) * 100).toFixed(2)),
    macroPrecisionPct: Number(((sumP / k) * 100).toFixed(2)),
    macroRecallPct: Number(((sumR / k) * 100).toFixed(2)),
    macroF1Pct: Number(((sumF1 / k) * 100).toFixed(2)),
    confusionMatrix: cm,
    perClass
  };
}

function percentile(sortedArr, p) {
  if (sortedArr.length === 0) return 0;
  const idx = Math.min(sortedArr.length - 1, Math.floor((p / 100) * sortedArr.length));
  return Number(sortedArr[idx].toFixed(3));
}

async function benchmarkVariant(variant, testSamples, fp32SizeBytes) {
  const modelPath = path.join(MODELS_DIR, `ocuscan_cnn_${variant}.onnx`);
  const sizeBytes = fs.statSync(modelPath).size;

  const memBefore = process.memoryUsage();
  const session = await ort.InferenceSession.create(modelPath);

  // Warmup
  for (let w = 0; w < 5; w++) {
    const warmTensor = new ort.Tensor('float32', testSamples[w].tensor, [1, 3, IMG_SIZE, IMG_SIZE]);
    await session.run({ input: warmTensor });
  }

  const yTrue = [];
  const yPred = [];
  const probsList = [];
  const latencies = [];

  for (const sample of testSamples) {
    const inputTensor = new ort.Tensor('float32', sample.tensor, [1, 3, IMG_SIZE, IMG_SIZE]);
    const t0 = performance.now();
    const out = await session.run({ input: inputTensor });
    const dt = performance.now() - t0;
    latencies.push(dt);

    const probs = Array.from(out.probabilities.data);
    let pred = 0;
    for (let c = 1; c < probs.length; c++) {
      if (probs[c] > probs[pred]) pred = c;
    }
    yTrue.push(sample.label);
    yPred.push(pred);
    probsList.push(probs);
  }

  const memAfter = process.memoryUsage();
  const sortedLat = [...latencies].sort((a, b) => a - b);
  const meanLat = latencies.reduce((a, b) => a + b, 0) / latencies.length;

  const metrics = computeClassificationMetrics(yTrue, yPred);
  const sizeReductionPct = Number((((fp32SizeBytes - sizeBytes) / fp32SizeBytes) * 100).toFixed(2));

  return {
    variant,
    file: `ocuscan_cnn_${variant}.onnx`,
    sizeBytes,
    sizeKb: Number((sizeBytes / 1024).toFixed(2)),
    compression: {
      sizeReductionPct,
      compressionRatio: Number((fp32SizeBytes / sizeBytes).toFixed(2))
    },
    metrics,
    latency: {
      meanMs: Number(meanLat.toFixed(3)),
      p50Ms: percentile(sortedLat, 50),
      p95Ms: percentile(sortedLat, 95),
      p99Ms: percentile(sortedLat, 99)
    },
    memory: {
      rssDeltaMb: Number(((memAfter.rss - memBefore.rss) / (1024 * 1024)).toFixed(2)),
      heapUsedMb: Number((memAfter.heapUsed / (1024 * 1024)).toFixed(2))
    },
    yPred,
    probsList
  };
}

function postJson(port, urlPath, payload) {
  return new Promise((resolve, reject) => {
    const body = JSON.stringify(payload);
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: urlPath,
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(body)
        }
      },
      (res) => {
        let data = '';
        res.on('data', (chunk) => (data += chunk));
        res.on('end', () => {
          try {
            resolve(JSON.parse(data));
          } catch (e) {
            reject(e);
          }
        });
      }
    );
    req.on('error', reject);
    req.write(body);
    req.end();
  });
}

async function runCrossPlatformParity(testSamples, int8ProbsList, int8Preds) {
  const { app } = await createApp();
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const port = server.address().port;

  const subsetCount = Math.min(40, testSamples.length);
  let agreed = 0;
  let maxProbDiff = 0;

  try {
    for (let i = 0; i < subsetCount; i++) {
      const apiRes = await postJson(port, '/api/predict', {
        tensor: Array.from(testSamples[i].tensor),
        variant: 'int8',
        source: 'Benchmark Cross-Platform'
      });
      if (apiRes.prediction.classId === int8Preds[i]) agreed++;
      for (let c = 0; c < CLASSES.length; c++) {
        const diff = Math.abs(apiRes.probabilities[c].probability - int8ProbsList[i][c]);
        if (diff > maxProbDiff) maxProbDiff = diff;
      }
    }
  } finally {
    server.close();
  }

  return {
    samplesTested: subsetCount,
    apiVsNodeAgreementPct: Number(((agreed / subsetCount) * 100).toFixed(2)),
    maxProbDiff: Number(maxProbDiff.toFixed(6))
  };
}

async function main() {
  fs.mkdirSync(REPORTS_DIR, { recursive: true });
  const { testSamples } = loadTestSplit();
  const fp32SizeBytes = fs.statSync(path.join(MODELS_DIR, 'ocuscan_cnn_fp32.onnx')).size;

  console.log(`[OcuScan Eval] Running benchmark on ${testSamples.length} held-out Test images...`);
  const fp32 = await benchmarkVariant('fp32', testSamples, fp32SizeBytes);
  const fp16 = await benchmarkVariant('fp16', testSamples, fp32SizeBytes);
  const int8 = await benchmarkVariant('int8', testSamples, fp32SizeBytes);

  // Cross-variant parity (FP32 vs FP16, FP32 vs INT8)
  let fp16Agree = 0;
  let int8Agree = 0;
  let fp16MaxDiff = 0;
  let int8MaxDiff = 0;

  for (let i = 0; i < testSamples.length; i++) {
    if (fp32.yPred[i] === fp16.yPred[i]) fp16Agree++;
    if (fp32.yPred[i] === int8.yPred[i]) int8Agree++;
    for (let c = 0; c < CLASSES.length; c++) {
      fp16MaxDiff = Math.max(fp16MaxDiff, Math.abs(fp32.probsList[i][c] - fp16.probsList[i][c]));
      int8MaxDiff = Math.max(int8MaxDiff, Math.abs(fp32.probsList[i][c] - int8.probsList[i][c]));
    }
  }

  const crossVariantParity = {
    fp16LabelAgreementPct: Number(((fp16Agree / testSamples.length) * 100).toFixed(2)),
    fp16MaxProbDiff: Number(fp16MaxDiff.toFixed(6)),
    int8LabelAgreementPct: Number(((int8Agree / testSamples.length) * 100).toFixed(2)),
    int8MaxProbDiff: Number(int8MaxDiff.toFixed(6))
  };

  const crossPlatformValidation = await runCrossPlatformParity(testSamples, int8.probsList, int8.yPred);

  // Strip raw prediction arrays from saved JSON report
  const stripRaw = ({ yPred, probsList, ...rest }) => rest;

  const report = {
    project: 'OcuScan AI',
    evaluatedAt: new Date().toISOString(),
    testSamplesCount: testSamples.length,
    variants: {
      fp32: stripRaw(fp32),
      fp16: stripRaw(fp16),
      int8: stripRaw(int8)
    },
    crossVariantParity,
    crossPlatformValidation
  };

  fs.writeFileSync(path.join(REPORTS_DIR, 'evaluation_report.json'), JSON.stringify(report, null, 2));

  const md = [
    '# Laporan Evaluasi & Benchmark OcuScan AI',
    '',
    `Tanggal Evaluasi: ${report.evaluatedAt}`,
    `Jumlah Sampel Uji (Held-Out Test Set): **${report.testSamplesCount} citra**`,
    '',
    '## 1. Perbandingan Kinerja Model & Kompresi',
    '',
    '| Varian Model | Ukuran (KB) | Reduksi Ukuran | Accuracy | Macro Precision | Macro Recall | Macro F1 | Latensi Mean (ms) | Latensi P95 (ms) |',
    '|---|---:|---:|---:|---:|---:|---:|---:|---:|',
    ...[fp32, fp16, int8].map(
      (v) =>
        `| ${v.variant.toUpperCase()} | ${v.sizeKb} KB | ${v.compression.sizeReductionPct}% (${v.compression.compressionRatio}x) | ${v.metrics.accuracyPct}% | ${v.metrics.macroPrecisionPct}% | ${v.metrics.macroRecallPct}% | ${v.metrics.macroF1Pct}% | ${v.latency.meanMs} ms | ${v.latency.p95Ms} ms |`
    ),
    '',
    '## 2. Metrik Per-Kelas (Model INT8 Terkompresi)',
    '',
    '| Kelas | Support | Precision | Recall | F1-Score |',
    '|---|---:|---:|---:|---:|',
    ...int8.metrics.perClass.map(
      (c) => `| ${c.className} | ${c.support} | ${c.precisionPct}% | ${c.recallPct}% | ${c.f1Pct}% |`
    ),
    '',
    '## 3. Konsistensi Kuantisasi & Lintas Platform',
    `- **Kesepakatan Prediksi FP32 vs FP16**: ${crossVariantParity.fp16LabelAgreementPct}% (max Δprob = ${crossVariantParity.fp16MaxProbDiff})`,
    `- **Kesepakatan Prediksi FP32 vs INT8**: ${crossVariantParity.int8LabelAgreementPct}% (max Δprob = ${crossVariantParity.int8MaxProbDiff})`,
    `- **Konsistensi Desktop Node vs Cloud REST API**: ${crossPlatformValidation.apiVsNodeAgreementPct}% pada ${crossPlatformValidation.samplesTested} citra uji (max Δprob = ${crossPlatformValidation.maxProbDiff})`
  ].join('\n');

  fs.writeFileSync(path.join(REPORTS_DIR, 'evaluation_summary.md'), md);

  console.log('[OcuScan Eval] Benchmark completed!');
  console.log(`  FP32: Acc=${fp32.metrics.accuracyPct}% | F1=${fp32.metrics.macroF1Pct}% | Size=${fp32.sizeKb} KB | Lat=${fp32.latency.meanMs} ms`);
  console.log(`  FP16: Acc=${fp16.metrics.accuracyPct}% | F1=${fp16.metrics.macroF1Pct}% | Size=${fp16.sizeKb} KB (-${fp16.compression.sizeReductionPct}%) | Lat=${fp16.latency.meanMs} ms`);
  console.log(`  INT8: Acc=${int8.metrics.accuracyPct}% | F1=${int8.metrics.macroF1Pct}% | Size=${int8.sizeKb} KB (-${int8.compression.sizeReductionPct}%) | Lat=${int8.latency.meanMs} ms`);
  console.log(`  Cross-Platform Parity (Node vs API): ${crossPlatformValidation.apiVsNodeAgreementPct}%`);
}

if (require.main === module) {
  main().catch((err) => {
    console.error('[OcuScan Eval] Error:', err);
    process.exit(1);
  });
}
