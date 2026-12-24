/**
 * OcuScan AI - Desktop Terminal Diagnostic CLI (Platform 3)
 * Runs local ONNX inference via onnxruntime-node (no browser required)
 * for clinical workstations, batch patient screening, FP32/FP16/INT8 parity checks,
 * and live cross-platform verification against the Cloud REST API.
 *
 * Usage:
 *   node src/desktop/cli.js                                (Interactive menu)
 *   node src/desktop/cli.js --file data/samples/cataract_test_1.png --variant int8
 *   node src/desktop/cli.js --batch data/samples           (Batch scan all PNG files)
 *   node src/desktop/cli.js --compare data/samples/cataract_test_1.png
 *   node src/desktop/cli.js --parity http://localhost:3000 (Cross-platform parity vs Cloud API)
 */

const fs = require('fs');
const http = require('http');
const https = require('https');
const path = require('path');
const readline = require('readline');
const { OcuScanInferenceEngine } = require('../ml/inference_engine');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const SAMPLES_DIR = path.join(ROOT_DIR, 'data', 'samples');

function printHeader() {
  console.log('======================================================================');
  console.log('   OCUSCAN AI - DESKTOP CLINICAL DIAGNOSTIC TERMINAL (ONNX-NODE)');
  console.log('   Deteksi Katarak, Konjungtivitis & Pterigium | TIN7127 AI Project');
  console.log('======================================================================');
}

function printResult(filePath, result) {
  const p = result.prediction;
  const b = result.biomarkers;
  const t = result.telemetry;

  console.log(`\nCitra      : ${path.basename(filePath)} (${t.sourceImage?.originalWidth || 64}x${t.sourceImage?.originalHeight || 64})`);
  console.log(`Model      : ${t.modelVariant.toUpperCase()} (${t.engine}) | Latensi: ${t.latencyMs} ms`);
  console.log(`Diagnosis  : ${p.labelId} [${p.className}]`);
  console.log(`Keyakinan  : ${p.confidencePct}% | Urgensi: ${p.urgency}`);
  console.log('Distribusi Probabilitas:');
  for (const item of result.probabilities) {
    const barLen = Math.round(item.probabilityPct / 4);
    const bar = '#'.repeat(barLen).padEnd(25, '.');
    console.log(`  - ${item.className.padEnd(15)} [${bar}] ${String(item.probabilityPct).padStart(6)}%`);
  }
  console.log('Biomarker Visual:');
  console.log(`  - Opasitas Sentral Pupil : ${b.centralOpacityIndex}% (Kejernihan: ${b.pupilClarityScore}%)`);
  console.log(`  - Indeks Hiperemia Sklera: ${b.scleralHyperemiaIndex} | Asimetri Limbus: ${b.limbalAsymmetry}`);
  console.log(`Rekomendasi: ${p.recommendation}`);
}

function postJson(urlStr, payload) {
  return new Promise((resolve, reject) => {
    const u = new URL(urlStr);
    const lib = u.protocol === 'https:' ? https : http;
    const data = JSON.stringify(payload);
    const req = lib.request(
      {
        hostname: u.hostname,
        port: u.port || (u.protocol === 'https:' ? 443 : 80),
        path: u.pathname + u.search,
        method: 'POST',
        timeout: 6000,
        headers: {
          'Content-Type': 'application/json',
          'Content-Length': Buffer.byteLength(data)
        }
      },
      (res) => {
        let body = '';
        res.on('data', (c) => (body += c));
        res.on('end', () => {
          try {
            resolve({ status: res.statusCode, json: JSON.parse(body) });
          } catch (e) {
            reject(new Error(`Invalid JSON (HTTP ${res.statusCode})`));
          }
        });
      }
    );
    req.on('error', reject);
    req.on('timeout', () => { req.destroy(); reject(new Error('Request timeout')); });
    req.write(data);
    req.end();
  });
}

async function runBatchScan(engine, folderPath, variant = 'int8') {
  if (!fs.existsSync(folderPath)) {
    throw new Error(`Direktori tidak ditemukan: ${folderPath}`);
  }
  const files = fs.readdirSync(folderPath).filter((f) => f.toLowerCase().endsWith('.png')).sort();
  if (files.length === 0) {
    console.log('Tidak ada file PNG ditemukan pada direktori tersebut.');
    return;
  }

  console.log(`\n[Batch Scan] Memindai ${files.length} citra mata menggunakan model ${variant.toUpperCase()}...\n`);
  console.log('No  | Nama File                       | Prediksi       | Confidence | Latensi (ms) | Opasitas | Hiperemia');
  console.log('-'.repeat(103));

  let totalLatency = 0;
  for (let i = 0; i < files.length; i++) {
    const full = path.join(folderPath, files[i]);
    const res = await engine.predictPngFile(full, variant);
    totalLatency += res.telemetry.latencyMs;
    console.log(
      `${String(i + 1).padStart(2)}  | ${files[i].padEnd(31)} | ${res.prediction.className.padEnd(14)} | ` +
      `${String(res.prediction.confidencePct + '%').padStart(10)} | ` +
      `${String(res.telemetry.latencyMs).padStart(12)} | ` +
      `${String(res.biomarkers.centralOpacityIndex + '%').padStart(8)} | ` +
      `${String(res.biomarkers.scleralHyperemiaIndex).padStart(9)}`
    );
  }
  console.log('-'.repeat(103));
  console.log(`Rata-rata latensi inferensi (${variant.toUpperCase()}): ${(totalLatency / files.length).toFixed(3)} ms/citra`);
}

async function runCompareFile(engine, filePath) {
  const buf = fs.readFileSync(filePath);
  const { tensor } = engine.preprocessFromPngBuffer(buf);
  const cmp = await engine.compareVariants(tensor);

  console.log(`\n[Komparasi Lintas Varian ONNX] File: ${path.basename(filePath)}`);
  console.log('Varian | Prediksi       | Confidence | Latensi (ms)');
  console.log('-'.repeat(56));
  for (const key of ['fp32', 'fp16', 'int8']) {
    const r = cmp[key];
    console.log(
      `${key.toUpperCase().padEnd(6)} | ${r.prediction.className.padEnd(14)} | ` +
      `${String(r.prediction.confidencePct + '%').padStart(10)} | ` +
      `${String(r.telemetry.latencyMs).padStart(12)}`
    );
  }
  console.log(
    `\nKonsistensi Prediksi: FP16=${cmp.parity.sameLabelFp16 ? 'SAMA' : 'BEDA'} (max Δp=${cmp.parity.maxProbDiffFp16}), ` +
    `INT8=${cmp.parity.sameLabelInt8 ? 'SAMA' : 'BEDA'} (max Δp=${cmp.parity.maxProbDiffInt8})`
  );
}

async function runCrossPlatformParity(engine, baseUrl = 'http://localhost:3000') {
  const testFiles = [
    'normal_test_1.png',
    'cataract_test_1.png',
    'conjunctivitis_test_1.png',
    'pterygium_test_1.png'
  ];
  const cleanUrl = baseUrl.replace(/\/+$/, '');
  console.log(`\n[Uji Konsistensi Lintas Platform] Desktop Local ONNX vs Cloud API (${cleanUrl})`);
  console.log('Sampel                    | Desktop INT8    | Cloud API INT8  | Max Δp     | Status');
  console.log('-'.repeat(86));

  let maxOverall = 0;
  let allMatch = true;
  for (const fname of testFiles) {
    const fpath = path.join(SAMPLES_DIR, fname);
    const buf = fs.readFileSync(fpath);
    const { tensor } = engine.preprocessFromPngBuffer(buf);
    const localRes = await engine.predictTensor(tensor, 'int8');
    const apiResp = await postJson(`${cleanUrl}/api/predict`, {
      tensor: Array.from(tensor),
      variant: 'int8',
      source: 'Desktop CLI Parity Test'
    });
    if (!apiResp.json || !apiResp.json.ok) {
      throw new Error(`Cloud API gagal pada ${fname}: ${apiResp.json?.error || apiResp.status}`);
    }
    const cloudRes = apiResp.json;
    const maxDiff = Math.max(
      ...localRes.probabilities.map((p, i) => Math.abs(p.probability - cloudRes.probabilities[i].probability))
    );
    maxOverall = Math.max(maxOverall, maxDiff);
    const same = localRes.prediction.classId === cloudRes.prediction.classId;
    if (!same) allMatch = false;

    const lText = `${localRes.prediction.className} ${localRes.prediction.confidencePct}%`.padEnd(15);
    const cText = `${cloudRes.prediction.className} ${cloudRes.prediction.confidencePct}%`.padEnd(15);
    console.log(
      `${fname.padEnd(25)} | ${lText} | ${cText} | ${maxDiff.toFixed(6).padEnd(10)} | ${same ? 'IDENTIK' : 'BEDA'}`
    );
  }
  console.log('-'.repeat(86));
  console.log(`Hasil: ${allMatch ? 'PASS (KONSISTEN IDENTIK)' : 'PERBEDAAN TERDETEKSI'} | Max Δp keseluruhan = ${maxOverall.toFixed(6)}`);
}

async function interactiveLoop(engine) {
  const rl = readline.createInterface({ input: process.stdin, output: process.stdout });
  const ask = (q) => new Promise((resolve) => rl.question(q, resolve));

  while (true) {
    console.log('\nMenu Desktop Terminal OcuScan AI:');
    console.log('  1. Batch Scan semua citra sampel klinis (data/samples/)');
    console.log('  2. Analisis 1 file citra PNG tertentu');
    console.log('  3. Bandingkan model FP32 vs FP16 vs INT8 pada 1 citra');
    console.log('  4. Uji Konsistensi Desktop CLI vs Cloud REST API');
    console.log('  5. Keluar');

    const choice = (await ask('\nPilih menu [1-5]: ')).trim();
    if (choice === '1') {
      const v = ((await ask('Pilih varian model (int8/fp16/fp32) [default: int8]: ')).trim() || 'int8').toLowerCase();
      await runBatchScan(engine, SAMPLES_DIR, v);
    } else if (choice === '2') {
      const samples = fs.existsSync(SAMPLES_DIR) ? fs.readdirSync(SAMPLES_DIR).filter((f) => f.endsWith('.png')) : [];
      if (samples.length > 0) {
        console.log('Contoh file di data/samples/: ' + samples.slice(0, 6).join(', '));
      }
      const rawPath = (await ask('Masukkan path file PNG (contoh: data/samples/cataract_test_1.png): ')).trim();
      const target = path.isAbsolute(rawPath) ? rawPath : path.resolve(ROOT_DIR, rawPath);
      const v = ((await ask('Varian model (int8/fp16/fp32) [default: int8]: ')).trim() || 'int8').toLowerCase();
      try {
        const res = await engine.predictPngFile(target, v);
        printResult(target, res);
      } catch (e) {
        console.error('Error:', e.message);
      }
    } else if (choice === '3') {
      const rawPath = (await ask('Masukkan path file PNG [default: data/samples/cataract_test_1.png]: ')).trim() || 'data/samples/cataract_test_1.png';
      const target = path.isAbsolute(rawPath) ? rawPath : path.resolve(ROOT_DIR, rawPath);
      try {
        await runCompareFile(engine, target);
      } catch (e) {
        console.error('Error:', e.message);
      }
    } else if (choice === '4') {
      const url = (await ask('URL Cloud API [default: http://localhost:3000]: ')).trim() || 'http://localhost:3000';
      try {
        await runCrossPlatformParity(engine, url);
      } catch (e) {
        console.error('Gagal terhubung ke Cloud API:', e.message);
      }
    } else if (choice === '5') {
      console.log('Keluar dari OcuScan AI Desktop CLI.');
      rl.close();
      break;
    } else {
      console.log('Pilihan tidak valid.');
    }
  }
}

async function main() {
  printHeader();
  const engine = new OcuScanInferenceEngine();
  await engine.init(['int8', 'fp16', 'fp32']);

  const args = process.argv.slice(2);
  const fileIdx = args.indexOf('--file');
  const batchIdx = args.indexOf('--batch');
  const compareIdx = args.indexOf('--compare');
  const parityIdx = args.indexOf('--parity');
  const varIdx = args.indexOf('--variant');
  const variant = varIdx >= 0 && args[varIdx + 1] ? args[varIdx + 1].toLowerCase() : 'int8';

  if (fileIdx >= 0 && args[fileIdx + 1]) {
    const target = path.resolve(ROOT_DIR, args[fileIdx + 1]);
    const res = await engine.predictPngFile(target, variant);
    printResult(target, res);
    return;
  }

  if (compareIdx >= 0 && args[compareIdx + 1]) {
    const target = path.resolve(ROOT_DIR, args[compareIdx + 1]);
    await runCompareFile(engine, target);
    return;
  }

  if (parityIdx >= 0) {
    const url = args[parityIdx + 1] && !args[parityIdx + 1].startsWith('--') ? args[parityIdx + 1] : 'http://localhost:3000';
    await runCrossPlatformParity(engine, url);
    return;
  }

  if (batchIdx >= 0) {
    const folder = args[batchIdx + 1] ? path.resolve(ROOT_DIR, args[batchIdx + 1]) : SAMPLES_DIR;
    await runBatchScan(engine, folder, variant);
    return;
  }

  await interactiveLoop(engine);
}

if (require.main === module) {
  main().catch((err) => {
    console.error('[OcuScan Desktop CLI] Error:', err.message);
    process.exit(1);
  });
}
