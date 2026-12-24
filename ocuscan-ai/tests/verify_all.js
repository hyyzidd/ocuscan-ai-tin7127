/**
 * Automated End-to-End Verification Suite for OcuScan AI.
 */

const assert = require('assert');
const fs = require('fs');
const path = require('path');
const http = require('http');
const { OcuScanInferenceEngine } = require('../src/ml/inference_engine');
const { createApp } = require('../src/api/server');

const ROOT_DIR = path.resolve(__dirname, '..');

function httpRequest(port, method, reqPath, bodyObj = null) {
  return new Promise((resolve, reject) => {
    const body = bodyObj ? JSON.stringify(bodyObj) : null;
    const req = http.request(
      {
        hostname: '127.0.0.1',
        port,
        path: reqPath,
        method,
        headers: body
          ? { 'Content-Type': 'application/json', 'Content-Length': Buffer.byteLength(body) }
          : {}
      },
      (res) => {
        let data = '';
        res.on('data', (c) => (data += c));
        res.on('end', () => {
          resolve({ status: res.statusCode, body: data });
        });
      }
    );
    req.on('error', reject);
    if (body) req.write(body);
    req.end();
  });
}

async function main() {
  console.log('[Test 1] Verifying dataset, ONNX model artifacts & compression ratios...');
  const fp32Path = path.join(ROOT_DIR, 'models', 'ocuscan_cnn_fp32.onnx');
  const fp16Path = path.join(ROOT_DIR, 'models', 'ocuscan_cnn_fp16.onnx');
  const int8Path = path.join(ROOT_DIR, 'models', 'ocuscan_cnn_int8.onnx');
  assert(fs.existsSync(fp32Path), 'Missing FP32 ONNX');
  assert(fs.existsSync(fp16Path), 'Missing FP16 ONNX');
  assert(fs.existsSync(int8Path), 'Missing INT8 ONNX');

  const fp32Size = fs.statSync(fp32Path).size;
  const fp16Size = fs.statSync(fp16Path).size;
  const int8Size = fs.statSync(int8Path).size;
  assert(fp16Size < fp32Size * 0.65, `FP16 should be substantially smaller than FP32 (${fp16Size} vs ${fp32Size})`);
  assert(int8Size < fp32Size * 0.4, `INT8 should be <40% of FP32 size (${int8Size} vs ${fp32Size})`);
  console.log(`  PASS: Sizes FP32=${fp32Size}B, FP16=${fp16Size}B, INT8=${int8Size}B`);

  console.log('[Test 2] Verifying Desktop Inference Engine on held-out PNG samples...');
  const engine = new OcuScanInferenceEngine();
  await engine.init(['int8', 'fp16', 'fp32']);

  const catSample = path.join(ROOT_DIR, 'data', 'samples', 'cataract_test_1.png');
  const normSample = path.join(ROOT_DIR, 'data', 'samples', 'normal_test_1.png');
  const resCat = await engine.predictPngFile(catSample, 'int8');
  const resNorm = await engine.predictPngFile(normSample, 'int8');
  assert.strictEqual(resCat.prediction.className, 'Cataract', `Expected Cataract, got ${resCat.prediction.className}`);
  assert.strictEqual(resNorm.prediction.className, 'Normal', `Expected Normal, got ${resNorm.prediction.className}`);
  console.log(`  PASS: Cataract=${resCat.prediction.confidencePct}%, Normal=${resNorm.prediction.confidencePct}%`);

  console.log('[Test 3] Verifying Cloud REST API & Web PWA Static Endpoints...');
  const { app } = await createApp();
  const server = await new Promise((resolve) => {
    const s = app.listen(0, '127.0.0.1', () => resolve(s));
  });
  const port = server.address().port;

  try {
    const healthRes = await httpRequest(port, 'GET', '/api/health');
    assert.strictEqual(healthRes.status, 200);
    const healthJson = JSON.parse(healthRes.body);
    assert.strictEqual(healthJson.status, 'ok');
    assert(healthJson.mobileApk && healthJson.mobileApk.available, 'OcuScanAI.apk should be served by server');

    const schemaRes = await httpRequest(port, 'GET', '/api/schema');
    assert.strictEqual(schemaRes.status, 200);

    const apkRes = await httpRequest(port, 'GET', '/mobile/OcuScanAI.apk');
    assert.strictEqual(apkRes.status, 200);

    const htmlRes = await httpRequest(port, 'GET', '/');
    assert.strictEqual(htmlRes.status, 200);
    assert(htmlRes.body.includes('OcuScan AI'), 'Web PWA HTML missing title');
    assert(htmlRes.body.includes('btnDownloadApk'), 'Web UI missing APK download button');
    assert(htmlRes.body.includes('lossChartWrap'), 'Web UI missing Loss curve chart container');
    assert(htmlRes.body.includes('compressionChartWrap'), 'Web UI missing Compression bar chart container');

    const b64 = fs.readFileSync(catSample).toString('base64');
    const predRes = await httpRequest(port, 'POST', '/api/predict', { imageBase64: b64, variant: 'int8' });
    assert.strictEqual(predRes.status, 200);
    const predJson = JSON.parse(predRes.body);
    assert.strictEqual(predJson.ok, true);
    assert.strictEqual(predJson.prediction.className, resCat.prediction.className);

    const catSample2 = path.join(ROOT_DIR, 'data', 'samples', 'cataract_test_2.png');
    const b64_2 = fs.readFileSync(catSample2).toString('base64');
    const cmpRes = await httpRequest(port, 'POST', '/api/compare', { imageBase64: b64_2 });
    assert.strictEqual(cmpRes.status, 200);
    const cmpJson = JSON.parse(cmpRes.body);
    assert.strictEqual(cmpJson.ok, true);
    assert(cmpJson.parity.sameLabelInt8, 'FP32 and INT8 should agree on cataract_test_2.png');
    assert(cmpJson.parity.sameLabelFp16, 'FP32 and FP16 should agree on cataract_test_2.png');
    console.log('  PASS: Cloud API /api/health, /api/predict, /api/compare, and Web UI all verified.');
  } finally {
    server.close();
  }

  console.log('\nALL E2E TESTS PASSED!');
}

main().catch((err) => {
  console.error('TEST FAILED:', err);
  process.exit(1);
});
