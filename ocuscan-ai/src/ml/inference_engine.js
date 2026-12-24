/**
 * Shared ONNX Runtime Inference Engine for OcuScan AI (Cloud API & Desktop CLI).
 * Supports FP32, Pruned+FP16, and Pruned+INT8 ONNX models with identical preprocessing.
 */

const fs = require('fs');
const path = require('path');
const { PNG } = require('pngjs');
const ort = require('onnxruntime-node');
const {
  IMG_SIZE,
  INPUT_LEN,
  CLASSES,
  rgbaToNchwFloat32,
  computeOcularBiomarkers
} = require('./image_utils');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const MODELS_DIR = path.join(ROOT_DIR, 'models');

const MODEL_FILES = {
  fp32: path.join(MODELS_DIR, 'ocuscan_cnn_fp32.onnx'),
  fp16: path.join(MODELS_DIR, 'ocuscan_cnn_fp16.onnx'),
  int8: path.join(MODELS_DIR, 'ocuscan_cnn_int8.onnx')
};

class OcuScanInferenceEngine {
  constructor() {
    this.sessions = {};
  }

  async init(variants = ['int8', 'fp16', 'fp32']) {
    for (const v of variants) {
      if (this.sessions[v]) continue;
      const modelPath = MODEL_FILES[v];
      if (!fs.existsSync(modelPath)) {
        throw new Error(`Model ONNX (${v}) tidak ditemukan di ${modelPath}. Jalankan "npm run train" terlebih dahulu.`);
      }
      this.sessions[v] = await ort.InferenceSession.create(modelPath);
    }
  }

  async getSession(variant = 'int8') {
    const key = MODEL_FILES[variant] ? variant : 'int8';
    if (!this.sessions[key]) {
      await this.init([key]);
    }
    return { key, session: this.sessions[key] };
  }

  /**
   * Decode PNG buffer or base64 data URL into normalized NCHW Float32Array.
   */
  preprocessFromPngBuffer(pngBuffer) {
    const png = PNG.sync.read(pngBuffer);
    return {
      tensor: rgbaToNchwFloat32(png.data, png.width, png.height),
      originalWidth: png.width,
      originalHeight: png.height
    };
  }

  preprocessFromBase64(dataUrlOrB64) {
    const cleaned = dataUrlOrB64.replace(/^data:image\/\w+;base64,/, '');
    const buf = Buffer.from(cleaned, 'base64');
    return this.preprocessFromPngBuffer(buf);
  }

  /**
   * Run ONNX inference on a Float32Array [12288].
   */
  async predictTensor(nchwFloat32, variant = 'int8') {
    if (!nchwFloat32 || nchwFloat32.length !== INPUT_LEN) {
      throw new Error(`Input tensor harus berukuran ${INPUT_LEN} float32 (1x3x${IMG_SIZE}x${IMG_SIZE}).`);
    }
    const { key, session } = await this.getSession(variant);
    const inputTensor = new ort.Tensor('float32', nchwFloat32, [1, 3, IMG_SIZE, IMG_SIZE]);

    const t0 = performance.now();
    const outputs = await session.run({ input: inputTensor });
    const latencyMs = Number((performance.now() - t0).toFixed(3));

    const probs = Array.from(outputs.probabilities.data);
    let bestId = 0;
    for (let i = 1; i < probs.length; i++) {
      if (probs[i] > probs[bestId]) bestId = i;
    }

    const cls = CLASSES[bestId];
    const biomarkers = computeOcularBiomarkers(nchwFloat32);

    return {
      prediction: {
        classId: cls.id,
        className: cls.name,
        labelId: cls.labelId,
        confidence: Number(probs[bestId].toFixed(4)),
        confidencePct: Number((probs[bestId] * 100).toFixed(2)),
        severity: cls.severity,
        urgency: cls.urgency,
        description: cls.description,
        recommendation: cls.recommendation,
        color: cls.color
      },
      probabilities: CLASSES.map((c, idx) => ({
        classId: c.id,
        className: c.name,
        labelId: c.labelId,
        probability: Number(probs[idx].toFixed(6)),
        probabilityPct: Number((probs[idx] * 100).toFixed(2)),
        color: c.color
      })),
      biomarkers,
      telemetry: {
        modelVariant: key,
        engine: 'onnxruntime-node',
        inputShape: [1, 3, IMG_SIZE, IMG_SIZE],
        latencyMs
      }
    };
  }

  async predictPngFile(filePath, variant = 'int8') {
    const buf = fs.readFileSync(filePath);
    const { tensor, originalWidth, originalHeight } = this.preprocessFromPngBuffer(buf);
    const result = await this.predictTensor(tensor, variant);
    result.telemetry.sourceImage = {
      file: path.basename(filePath),
      originalWidth,
      originalHeight
    };
    return result;
  }

  async compareVariants(nchwFloat32) {
    await this.init(['fp32', 'fp16', 'int8']);
    const fp32 = await this.predictTensor(nchwFloat32, 'fp32');
    const fp16 = await this.predictTensor(nchwFloat32, 'fp16');
    const int8 = await this.predictTensor(nchwFloat32, 'int8');

    const maxDiffFp16 = Math.max(
      ...fp32.probabilities.map((p, i) => Math.abs(p.probability - fp16.probabilities[i].probability))
    );
    const maxDiffInt8 = Math.max(
      ...fp32.probabilities.map((p, i) => Math.abs(p.probability - int8.probabilities[i].probability))
    );

    return {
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
  }
}

module.exports = { OcuScanInferenceEngine, MODEL_FILES };
