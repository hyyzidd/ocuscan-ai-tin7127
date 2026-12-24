/**
 * OcuScan AI - Cloud Inference REST API & Multi-Platform Web/Mobile Server
 * Serves:
 *   - Cloud REST API (/api/health, /api/schema, /api/predict, /api/compare, /api/samples, /api/metrics, /api/history)
 *   - Mobile-First PWA & Web Dashboard (src/web/public)
 *   - Local ONNX models (/models/*.onnx) & onnxruntime-web WASM (/ort/*)
 *   - Held-out Clinical Sample Gallery (/samples/*.png)
 *   - Compiled Android Mobile APK (/mobile/OcuScanAI.apk)
 */

const fs = require('fs');
const os = require('os');
const path = require('path');
const express = require('express');
const cors = require('cors');
const { OcuScanInferenceEngine } = require('../ml/inference_engine');
const { CLASSES, INPUT_LEN } = require('../ml/image_utils');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const MODELS_DIR = path.join(ROOT_DIR, 'models');
const REPORTS_DIR = path.join(ROOT_DIR, 'reports');
const DATA_DIR = path.join(ROOT_DIR, 'data');
const SAMPLES_DIR = path.join(DATA_DIR, 'samples');
const WEB_PUBLIC_DIR = path.join(ROOT_DIR, 'src', 'web', 'public');
const ORT_WEB_DIST = path.join(ROOT_DIR, 'node_modules', 'onnxruntime-web', 'dist');
const MOBILE_BUILD_DIR = path.join(ROOT_DIR, 'mobile-android', 'build');

const PORT = Number(process.env.PORT || 3000);

function getLanUrls(port) {
  const urls = [];
  const nets = os.networkInterfaces();
  for (const name of Object.keys(nets)) {
    for (const net of nets[name] || []) {
      if (net.family === 'IPv4' && !net.internal && !net.address.startsWith('169.254.')) {
        urls.push({ iface: name, ip: net.address, url: `http://${net.address}:${port}` });
      }
    }
  }
  return urls;
}

function getMobileApkInfo() {
  const apkPath = path.join(MOBILE_BUILD_DIR, 'OcuScanAI.apk');
  if (fs.existsSync(apkPath)) {
    const stat = fs.statSync(apkPath);
    return {
      available: true,
      filename: 'OcuScanAI.apk',
      url: '/mobile/OcuScanAI.apk',
      sizeBytes: stat.size,
      sizeKb: Number((stat.size / 1024).toFixed(2))
    };
  }
  return { available: false };
}

async function createApp() {
  const app = express();
  app.use(cors());
  app.use(express.json({ limit: '10mb' }));

  const engine = new OcuScanInferenceEngine();
  await engine.init(['int8', 'fp16', 'fp32']);

  const scanHistory = [];

  function pushHistory(entry) {
    scanHistory.unshift({
      id: `SCAN-${Date.now().toString(36).toUpperCase()}-${Math.floor(Math.random() * 100)}`,
      timestamp: new Date().toISOString(),
      ...entry
    });
    if (scanHistory.length > 50) scanHistory.pop();
  }

  // Serve Mobile/Web PWA, ONNX models, WASM runtime, sample eye images, and Android APK
  app.use('/models', express.static(MODELS_DIR));
  app.use('/samples', express.static(SAMPLES_DIR));
  if (fs.existsSync(ORT_WEB_DIST)) {
    app.use('/ort', express.static(ORT_WEB_DIST));
  }
  if (fs.existsSync(MOBILE_BUILD_DIR)) {
    app.use('/mobile', express.static(MOBILE_BUILD_DIR));
  }
  app.use('/', express.static(WEB_PUBLIC_DIR));

  app.get('/api/health', (req, res) => {
    const mem = process.memoryUsage();
    res.json({
      status: 'ok',
      service: 'OcuScan AI Multi-Platform Diagnostic Server',
      domain: 'Smart Healthcare & Medical Diagnostics',
      modelsLoaded: Object.keys(engine.sessions),
      classes: CLASSES.map((c) => ({ id: c.id, name: c.name, labelId: c.labelId, color: c.color })),
      uptimeSeconds: Number(process.uptime().toFixed(1)),
      memoryMb: {
        rss: Number((mem.rss / 1048576).toFixed(2)),
        heapUsed: Number((mem.heapUsed / 1048576).toFixed(2))
      },
      mobileApk: getMobileApkInfo(),
      lanUrls: getLanUrls(PORT)
    });
  });

  app.get('/api/schema', (req, res) => {
    res.json({
      inputShape: [1, 3, 64, 64],
      classes: CLASSES,
      mobileApk: getMobileApkInfo(),
      lanUrls: getLanUrls(PORT).map((u) => u.url)
    });
  });

  app.get('/api/samples', (req, res) => {
    const manifestPath = path.join(DATA_DIR, 'dataset_manifest.json');
    if (!fs.existsSync(manifestPath)) {
      return res.json({ samples: [] });
    }
    const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
    const samples = (manifest.sampleFiles || []).map((s) => ({
      ...s,
      url: `/samples/${s.filename}`
    }));
    res.json({ samples });
  });

  app.get('/api/metrics', (req, res) => {
    const trainPath = path.join(MODELS_DIR, 'training_history.json');
    const evalPath = path.join(REPORTS_DIR, 'evaluation_report.json');
    const training = fs.existsSync(trainPath) ? JSON.parse(fs.readFileSync(trainPath, 'utf-8')) : null;
    const evaluation = fs.existsSync(evalPath) ? JSON.parse(fs.readFileSync(evalPath, 'utf-8')) : null;
    res.json({ training, evaluation });
  });

  app.get('/api/history', (req, res) => {
    res.json({ history: scanHistory });
  });

  function extractTensorFromBody(body) {
    if (Array.isArray(body.tensor) && body.tensor.length === INPUT_LEN) {
      return Float32Array.from(body.tensor);
    }
    if (typeof body.imageBase64 === 'string' && body.imageBase64.length > 0) {
      const { tensor } = engine.preprocessFromBase64(body.imageBase64);
      return tensor;
    }
    throw new Error('Request harus menyertakan "imageBase64" (PNG) atau "tensor" (12288 float32).');
  }

  app.post('/api/predict', async (req, res) => {
    try {
      const variant = ['fp32', 'fp16', 'int8'].includes(req.body.variant) ? req.body.variant : 'int8';
      const source = req.body.source || 'Cloud API';
      const tensor = extractTensorFromBody(req.body);
      const result = await engine.predictTensor(tensor, variant);

      pushHistory({
        source,
        variant,
        className: result.prediction.className,
        labelId: result.prediction.labelId,
        confidencePct: result.prediction.confidencePct,
        latencyMs: result.telemetry.latencyMs
      });

      res.json({ ok: true, ...result });
    } catch (err) {
      res.status(400).json({ ok: false, error: err.message });
    }
  });

  app.post('/api/compare', async (req, res) => {
    try {
      const tensor = extractTensorFromBody(req.body);
      const comparison = await engine.compareVariants(tensor);
      res.json({ ok: true, ...comparison });
    } catch (err) {
      res.status(400).json({ ok: false, error: err.message });
    }
  });

  return { app, engine };
}

async function startServer(port = PORT, host = '0.0.0.0') {
  const { app } = await createApp();
  return new Promise((resolve) => {
    const server = app.listen(port, host, () => {
      const lanUrls = getLanUrls(port);
      const apk = getMobileApkInfo();
      console.log('======================================================================');
      console.log('  OcuScan AI — All-in-One Multi-Platform Diagnostic Server');
      console.log('======================================================================');
      console.log(`  Local (Laptop)   : http://localhost:${port}/`);
      lanUrls.forEach((item) => {
        console.log(`  LAN / HP (${item.iface}) : ${item.url}/`);
      });
      console.log(`  Health Check     : http://localhost:${port}/api/health`);
      if (apk.available) {
        console.log(`  Android APK      : http://localhost:${port}${apk.url} (${apk.sizeKb} KB)`);
      }
      console.log('======================================================================');
      resolve({ server, lanUrls, apk });
    });
  });
}

if (require.main === module) {
  startServer().catch((err) => {
    console.error('[OcuScan Server] Gagal memulai server:', err);
    process.exit(1);
  });
}

module.exports = { createApp, startServer, getLanUrls, getMobileApkInfo };
