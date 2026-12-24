/**
 * Pure-JS Convolutional Neural Network (CNN) Trainer, Pruner & ONNX Quantizer
 * for OcuScan AI (Medical Eye & Cataract Screening).
 *
 * Architecture:
 *   Input [3, 64, 64]
 *   -> Conv1 (3->16, 3x3, s=2, p=1) + ReLU       -> [16, 32, 32]
 *   -> Conv2 (16->24, 3x3, s=2, p=1) + ReLU      -> [24, 16, 16]
 *   -> Conv3 (24->32, 3x3, s=1, p=1) + ReLU + MP -> [32, 8, 8]
 *   -> Conv4 (32->48, 3x3, s=1, p=1) + ReLU      -> [48, 8, 8]
 *   -> GlobalAveragePool                         -> [48]
 *   -> FC1 (48->24) + ReLU + Dropout(0.2)        -> [24]
 *   -> FC2 (24->4) + Softmax                     -> [4]
 *
 * Regularization & Anti-Overfitting:
 *   - Stratified Train / Val / Test split (70% / 15% / 15%)
 *   - Online Data Augmentation (random horizontal flip, brightness/contrast jitter)
 *   - AdamW (L2 Weight Decay = 4e-4) + Cosine Annealing LR
 *   - Feature Dropout (p = 0.2)
 *   - Best Validation Loss/Accuracy Model Checkpointing
 *
 * Compression & Optimization:
 *   1. FP32 Baseline ONNX
 *   2. Magnitude-Pruned + Float16 Quantized ONNX
 *   3. Magnitude-Pruned + Per-Channel Symmetric INT8 Quantized ONNX
 */

const fs = require('fs');
const path = require('path');
const ort = require('onnxruntime-node');
const { IMG_SIZE, CHANNELS, INPUT_LEN, CLASSES, createRng } = require('./image_utils');
const { buildOcuScanOnnx } = require('./onnx_builder');

const ROOT_DIR = path.resolve(__dirname, '..', '..');
const DATA_DIR = path.join(ROOT_DIR, 'data');
const MODELS_DIR = path.join(ROOT_DIR, 'models');

function loadDataset() {
  const manifestPath = path.join(DATA_DIR, 'dataset_manifest.json');
  const binPath = path.join(DATA_DIR, 'dataset_rgb.bin');
  if (!fs.existsSync(manifestPath) || !fs.existsSync(binPath)) {
    throw new Error('Dataset not found. Run "npm run prepare-data" first.');
  }
  const manifest = JSON.parse(fs.readFileSync(manifestPath, 'utf-8'));
  const rawBin = fs.readFileSync(binPath);

  const perImgBytes = IMG_SIZE * IMG_SIZE * CHANNELS;
  const planeSize = IMG_SIZE * IMG_SIZE;
  const tensors = new Array(manifest.totalSamples);

  for (let n = 0; n < manifest.totalSamples; n++) {
    const t = new Float32Array(INPUT_LEN);
    const base = n * perImgBytes;
    for (let i = 0; i < planeSize; i++) {
      t[i] = rawBin[base + i * 3] / 127.5 - 1.0;
      t[planeSize + i] = rawBin[base + i * 3 + 1] / 127.5 - 1.0;
      t[2 * planeSize + i] = rawBin[base + i * 3 + 2] / 127.5 - 1.0;
    }
    tensors[n] = t;
  }

  return { manifest, tensors };
}

/**
 * Online training data augmentation: random horizontal flip + subtle brightness/contrast jitter.
 */
function augmentTensor(src, rng) {
  const dst = new Float32Array(INPUT_LEN);
  const flip = rng() < 0.5;
  const contrast = 0.9 + rng() * 0.2;
  const brightness = (rng() - 0.5) * 0.14;
  const plane = IMG_SIZE * IMG_SIZE;

  for (let c = 0; c < CHANNELS; c++) {
    const cOff = c * plane;
    for (let y = 0; y < IMG_SIZE; y++) {
      const rowOff = cOff + y * IMG_SIZE;
      for (let x = 0; x < IMG_SIZE; x++) {
        const sx = flip ? IMG_SIZE - 1 - x : x;
        let v = src[rowOff + sx] * contrast + brightness;
        if (v < -1.0) v = -1.0;
        else if (v > 1.0) v = 1.0;
        dst[rowOff + x] = v;
      }
    }
  }
  return dst;
}

class Conv2DLayer {
  constructor(inC, outC, k, stride, pad, inH, inW, rng) {
    this.inC = inC;
    this.outC = outC;
    this.k = k;
    this.stride = stride;
    this.pad = pad;
    this.inH = inH;
    this.inW = inW;
    this.outH = Math.floor((inH + 2 * pad - k) / stride) + 1;
    this.outW = Math.floor((inW + 2 * pad - k) / stride) + 1;

    const fanIn = inC * k * k;
    const std = Math.sqrt(2.0 / fanIn);
    this.weights = new Float32Array(outC * fanIn);
    for (let i = 0; i < this.weights.length; i++) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      this.weights[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
    }
    this.bias = new Float32Array(outC);

    this.gradW = new Float32Array(this.weights.length);
    this.gradB = new Float32Array(outC);
    this.mW = new Float32Array(this.weights.length);
    this.vW = new Float32Array(this.weights.length);
    this.mB = new Float32Array(outC);
    this.vB = new Float32Array(outC);
  }

  forward(input) {
    this.lastInput = input;
    const { inC, outC, k, stride, pad, inH, inW, outH, outW, weights, bias } = this;
    const out = new Float32Array(outC * outH * outW);
    const inPlane = inH * inW;
    const outPlane = outH * outW;
    const kSq = k * k;
    const wStrideC = inC * kSq;

    for (let oc = 0; oc < outC; oc++) {
      const bVal = bias[oc];
      const wBaseOC = oc * wStrideC;
      const outBase = oc * outPlane;

      for (let oy = 0; oy < outH; oy++) {
        const iyStart = oy * stride - pad;
        for (let ox = 0; ox < outW; ox++) {
          const ixStart = ox * stride - pad;
          let sum = bVal;

          for (let ic = 0; ic < inC; ic++) {
            const inBase = ic * inPlane;
            const wBaseIC = wBaseOC + ic * kSq;
            for (let ky = 0; ky < k; ky++) {
              const iy = iyStart + ky;
              if (iy < 0 || iy >= inH) continue;
              const inRow = inBase + iy * inW;
              const wRow = wBaseIC + ky * k;
              for (let kx = 0; kx < k; kx++) {
                const ix = ixStart + kx;
                if (ix < 0 || ix >= inW) continue;
                sum += input[inRow + ix] * weights[wRow + kx];
              }
            }
          }
          // Fused ReLU
          out[outBase + oy * outW + ox] = sum > 0 ? sum : 0;
        }
      }
    }
    this.lastOutput = out;
    return out;
  }

  backward(gradOut) {
    const { inC, outC, k, stride, pad, inH, inW, outH, outW, weights, lastInput, lastOutput, gradW, gradB } = this;
    const gradIn = new Float32Array(inC * inH * inW);
    const inPlane = inH * inW;
    const outPlane = outH * outW;
    const kSq = k * k;
    const wStrideC = inC * kSq;

    for (let oc = 0; oc < outC; oc++) {
      const outBase = oc * outPlane;
      const wBaseOC = oc * wStrideC;
      let gb = 0;

      for (let oy = 0; oy < outH; oy++) {
        const iyStart = oy * stride - pad;
        for (let ox = 0; ox < outW; ox++) {
          const outIdx = outBase + oy * outW + ox;
          if (lastOutput[outIdx] <= 0) continue; // ReLU gate
          const go = gradOut[outIdx];
          gb += go;

          const ixStart = ox * stride - pad;
          for (let ic = 0; ic < inC; ic++) {
            const inBase = ic * inPlane;
            const wBaseIC = wBaseOC + ic * kSq;
            for (let ky = 0; ky < k; ky++) {
              const iy = iyStart + ky;
              if (iy < 0 || iy >= inH) continue;
              const inRow = inBase + iy * inW;
              const wRow = wBaseIC + ky * k;
              for (let kx = 0; kx < k; kx++) {
                const ix = ixStart + kx;
                if (ix < 0 || ix >= inW) continue;
                const wIdx = wRow + kx;
                const inIdx = inRow + ix;
                gradW[wIdx] += go * lastInput[inIdx];
                gradIn[inIdx] += go * weights[wIdx];
              }
            }
          }
        }
      }
      gradB[oc] += gb;
    }
    return gradIn;
  }

  zeroGrad() {
    this.gradW.fill(0);
    this.gradB.fill(0);
  }
}

class MaxPool2x2 {
  constructor(channels, inH, inW) {
    this.channels = channels;
    this.inH = inH;
    this.inW = inW;
    this.outH = Math.floor(inH / 2);
    this.outW = Math.floor(inW / 2);
    this.maxIdx = new Int32Array(channels * this.outH * this.outW);
  }

  forward(input) {
    const { channels, inH, inW, outH, outW, maxIdx } = this;
    const out = new Float32Array(channels * outH * outW);
    const inPlane = inH * inW;
    const outPlane = outH * outW;

    for (let c = 0; c < channels; c++) {
      const iBase = c * inPlane;
      const oBase = c * outPlane;
      for (let oy = 0; oy < outH; oy++) {
        const iy = oy * 2;
        for (let ox = 0; ox < outW; ox++) {
          const ix = ox * 2;
          const idx00 = iBase + iy * inW + ix;
          const idx01 = idx00 + 1;
          const idx10 = idx00 + inW;
          const idx11 = idx10 + 1;

          let bestIdx = idx00;
          let bestVal = input[idx00];
          if (input[idx01] > bestVal) { bestVal = input[idx01]; bestIdx = idx01; }
          if (input[idx10] > bestVal) { bestVal = input[idx10]; bestIdx = idx10; }
          if (input[idx11] > bestVal) { bestVal = input[idx11]; bestIdx = idx11; }

          const oIdx = oBase + oy * outW + ox;
          out[oIdx] = bestVal;
          maxIdx[oIdx] = bestIdx;
        }
      }
    }
    return out;
  }

  backward(gradOut) {
    const gradIn = new Float32Array(this.channels * this.inH * this.inW);
    for (let i = 0; i < gradOut.length; i++) {
      gradIn[this.maxIdx[i]] += gradOut[i];
    }
    return gradIn;
  }
}

class DenseLayer {
  constructor(inDim, outDim, activation, rng) {
    this.inDim = inDim;
    this.outDim = outDim;
    this.activation = activation;
    const std = Math.sqrt(2.0 / inDim);
    this.weights = new Float32Array(outDim * inDim);
    for (let i = 0; i < this.weights.length; i++) {
      const u1 = Math.max(1e-7, rng());
      const u2 = rng();
      this.weights[i] = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * std;
    }
    this.bias = new Float32Array(outDim);

    this.gradW = new Float32Array(this.weights.length);
    this.gradB = new Float32Array(outDim);
    this.mW = new Float32Array(this.weights.length);
    this.vW = new Float32Array(this.weights.length);
    this.mB = new Float32Array(outDim);
    this.vB = new Float32Array(outDim);
  }

  forward(input) {
    this.lastInput = input;
    const { inDim, outDim, weights, bias, activation } = this;
    const out = new Float32Array(outDim);
    for (let o = 0; o < outDim; o++) {
      let sum = bias[o];
      const wOff = o * inDim;
      for (let i = 0; i < inDim; i++) {
        sum += input[i] * weights[wOff + i];
      }
      out[o] = activation === 'relu' && sum < 0 ? 0 : sum;
    }
    this.lastOutput = out;
    return out;
  }

  backward(gradOut) {
    const { inDim, outDim, weights, lastInput, lastOutput, activation, gradW, gradB } = this;
    const gradIn = new Float32Array(inDim);
    for (let o = 0; o < outDim; o++) {
      if (activation === 'relu' && lastOutput[o] <= 0) continue;
      const go = gradOut[o];
      gradB[o] += go;
      const wOff = o * inDim;
      for (let i = 0; i < inDim; i++) {
        gradW[wOff + i] += go * lastInput[i];
        gradIn[i] += go * weights[wOff + i];
      }
    }
    return gradIn;
  }

  zeroGrad() {
    this.gradW.fill(0);
    this.gradB.fill(0);
  }
}

function adamStep(layers, lr, batchSize, weightDecay, stepNum) {
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const bc1 = 1 - Math.pow(beta1, stepNum);
  const bc2 = 1 - Math.pow(beta2, stepNum);
  const invB = 1.0 / batchSize;

  for (const layer of layers) {
    const { weights, bias, gradW, gradB, mW, vW, mB, vB } = layer;
    for (let i = 0; i < weights.length; i++) {
      const g = gradW[i] * invB + weightDecay * weights[i];
      mW[i] = beta1 * mW[i] + (1 - beta1) * g;
      vW[i] = beta2 * vW[i] + (1 - beta2) * g * g;
      const mHat = mW[i] / bc1;
      const vHat = vW[i] / bc2;
      weights[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
    for (let i = 0; i < bias.length; i++) {
      const g = gradB[i] * invB;
      mB[i] = beta1 * mB[i] + (1 - beta1) * g;
      vB[i] = beta2 * vB[i] + (1 - beta2) * g * g;
      const mHat = mB[i] / bc1;
      const vHat = vB[i] / bc2;
      bias[i] -= (lr * mHat) / (Math.sqrt(vHat) + eps);
    }
  }
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const probs = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    probs[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) {
    probs[i] /= sum;
  }
  return probs;
}

class OcuScanCNN {
  constructor(rng) {
    this.conv1 = new Conv2DLayer(3, 16, 3, 2, 1, 64, 64, rng);   // -> [16, 32, 32]
    this.conv2 = new Conv2DLayer(16, 24, 3, 2, 1, 32, 32, rng);  // -> [24, 16, 16]
    this.conv3 = new Conv2DLayer(24, 32, 3, 1, 1, 16, 16, rng);  // -> [32, 16, 16]
    this.pool3 = new MaxPool2x2(32, 16, 16);                     // -> [32, 8, 8]
    this.conv4 = new Conv2DLayer(32, 48, 3, 1, 1, 8, 8, rng);    // -> [48, 8, 8]
    this.fc1 = new DenseLayer(48, 24, 'relu', rng);              // -> [24]
    this.fc2 = new DenseLayer(24, CLASSES.length, 'linear', rng);// -> [4]

    this.trainableLayers = [this.conv1, this.conv2, this.conv3, this.conv4, this.fc1, this.fc2];
  }

  forward(input, isTrain = false, dropoutMask = null) {
    let x = this.conv1.forward(input);
    x = this.conv2.forward(x);
    x = this.conv3.forward(x);
    x = this.pool3.forward(x);
    x = this.conv4.forward(x);

    // GlobalAveragePool: [48, 8, 8] -> [48]
    const gap = new Float32Array(48);
    const spatial = 64; // 8*8
    for (let c = 0; c < 48; c++) {
      let s = 0;
      const off = c * spatial;
      for (let i = 0; i < spatial; i++) s += x[off + i];
      gap[c] = s / spatial;
    }

    let h = this.fc1.forward(gap);
    if (isTrain && dropoutMask) {
      for (let i = 0; i < h.length; i++) {
        h[i] *= dropoutMask[i];
      }
    }
    const logits = this.fc2.forward(h);
    return { logits, probs: softmax(logits), gap };
  }

  backward(gradLogits, dropoutMask = null) {
    let g = this.fc2.backward(gradLogits);
    if (dropoutMask) {
      for (let i = 0; i < g.length; i++) g[i] *= dropoutMask[i];
    }
    g = this.fc1.backward(g);

    // GlobalAveragePool backward
    const gConv4 = new Float32Array(48 * 64);
    const invSpatial = 1.0 / 64;
    for (let c = 0; c < 48; c++) {
      const val = g[c] * invSpatial;
      const off = c * 64;
      for (let i = 0; i < 64; i++) gConv4[off + i] = val;
    }

    g = this.conv4.backward(gConv4);
    g = this.pool3.backward(g);
    g = this.conv3.backward(g);
    g = this.conv2.backward(g);
    this.conv1.backward(g);
  }

  zeroGrad() {
    for (const l of this.trainableLayers) l.zeroGrad();
  }

  snapshotWeights() {
    return {
      convs: [
        { inC: 3, outC: 16, k: 3, stride: 2, pad: 1, pool: null, weights: new Float32Array(this.conv1.weights), bias: new Float32Array(this.conv1.bias) },
        { inC: 16, outC: 24, k: 3, stride: 2, pad: 1, pool: null, weights: new Float32Array(this.conv2.weights), bias: new Float32Array(this.conv2.bias) },
        { inC: 24, outC: 32, k: 3, stride: 1, pad: 1, pool: 2, weights: new Float32Array(this.conv3.weights), bias: new Float32Array(this.conv3.bias) },
        { inC: 32, outC: 48, k: 3, stride: 1, pad: 1, pool: null, weights: new Float32Array(this.conv4.weights), bias: new Float32Array(this.conv4.bias) }
      ],
      fcs: [
        { inDim: 48, outDim: 24, activation: 'relu', weights: new Float32Array(this.fc1.weights), bias: new Float32Array(this.fc1.bias) },
        { inDim: 24, outDim: 4, activation: 'linear', weights: new Float32Array(this.fc2.weights), bias: new Float32Array(this.fc2.bias) }
      ]
    };
  }
}

function evaluateSplit(model, indices, tensors, labels) {
  let lossSum = 0;
  let correct = 0;
  for (const idx of indices) {
    const { probs } = model.forward(tensors[idx], false);
    const y = labels[idx];
    lossSum += -Math.log(Math.max(1e-7, probs[y]));
    let pred = 0;
    for (let c = 1; c < probs.length; c++) {
      if (probs[c] > probs[pred]) pred = c;
    }
    if (pred === y) correct++;
  }
  return {
    loss: lossSum / indices.length,
    accuracy: correct / indices.length
  };
}

/**
 * Global magnitude-based weight pruning for Conv & FC weight matrices.
 */
function pruneWeights(weightSnapshot, targetSparsity = 0.35) {
  const cloned = {
    convs: weightSnapshot.convs.map((c) => ({
      ...c,
      weights: new Float32Array(c.weights),
      bias: new Float32Array(c.bias)
    })),
    fcs: weightSnapshot.fcs.map((f) => ({
      ...f,
      weights: new Float32Array(f.weights),
      bias: new Float32Array(f.bias)
    }))
  };

  const allMags = [];
  for (const c of cloned.convs) {
    for (let i = 0; i < c.weights.length; i++) allMags.push(Math.abs(c.weights[i]));
  }
  for (const f of cloned.fcs) {
    for (let i = 0; i < f.weights.length; i++) allMags.push(Math.abs(f.weights[i]));
  }
  allMags.sort((a, b) => a - b);
  const threshold = allMags[Math.floor(allMags.length * targetSparsity)] || 0;

  let totalWeights = 0;
  let zeroedWeights = 0;

  for (const group of [cloned.convs, cloned.fcs]) {
    for (const layer of group) {
      for (let i = 0; i < layer.weights.length; i++) {
        totalWeights++;
        if (Math.abs(layer.weights[i]) <= threshold) {
          layer.weights[i] = 0;
          zeroedWeights++;
        }
      }
    }
  }

  return {
    prunedWeights: cloned,
    stats: {
      totalWeights,
      zeroedWeights,
      sparsityPct: Number(((zeroedWeights / totalWeights) * 100).toFixed(2)),
      threshold: Number(threshold.toFixed(6))
    }
  };
}

async function verifyOnnxFile(onnxPath, sampleTensor) {
  const session = await ort.InferenceSession.create(onnxPath);
  const inputTensor = new ort.Tensor('float32', sampleTensor, [1, 3, 64, 64]);
  const res = await session.run({ input: inputTensor });
  return Array.from(res.probabilities.data);
}

async function main() {
  fs.mkdirSync(MODELS_DIR, { recursive: true });
  const { manifest, tensors } = loadDataset();
  const { train, val, test } = manifest.splits;
  const labels = manifest.labels;

  const rng = createRng(20261209);
  const model = new OcuScanCNN(rng);

  const epochs = 18;
  const batchSize = 24;
  const baseLr = 0.0028;
  const minLr = 0.0003;
  const weightDecay = 4e-4;
  const dropoutRate = 0.2;

  let bestValAcc = -1;
  let bestValLoss = Infinity;
  let bestEpoch = 0;
  let bestWeights = null;
  let stepNum = 0;
  const history = [];

  console.log('[OcuScan Trainer] Starting CNN training (64x64 RGB, 4 classes, 26,020 params)...');
  const trainStart = Date.now();

  for (let epoch = 1; epoch <= epochs; epoch++) {
    // Cosine annealing LR
    const lr = minLr + 0.5 * (baseLr - minLr) * (1 + Math.cos((Math.PI * (epoch - 1)) / epochs));

    // Shuffle training indices
    const shuffledTrain = [...train];
    for (let i = shuffledTrain.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [shuffledTrain[i], shuffledTrain[j]] = [shuffledTrain[j], shuffledTrain[i]];
    }

    let trainLoss = 0;
    let trainCorrect = 0;

    for (let start = 0; start < shuffledTrain.length; start += batchSize) {
      const end = Math.min(shuffledTrain.length, start + batchSize);
      const curBatch = end - start;
      model.zeroGrad();

      for (let b = start; b < end; b++) {
        const idx = shuffledTrain[b];
        const y = labels[idx];
        const augInput = augmentTensor(tensors[idx], rng);

        // Inverted dropout mask for FC1 (24 units)
        const dMask = new Float32Array(24);
        const scale = 1.0 / (1.0 - dropoutRate);
        for (let i = 0; i < 24; i++) {
          dMask[i] = rng() < dropoutRate ? 0 : scale;
        }

        const { probs } = model.forward(augInput, true, dMask);
        trainLoss += -Math.log(Math.max(1e-7, probs[y]));
        let pred = 0;
        for (let c = 1; c < probs.length; c++) {
          if (probs[c] > probs[pred]) pred = c;
        }
        if (pred === y) trainCorrect++;

        const gradLogits = new Float32Array(CLASSES.length);
        for (let c = 0; c < CLASSES.length; c++) {
          gradLogits[c] = probs[c] - (c === y ? 1.0 : 0.0);
        }
        model.backward(gradLogits, dMask);
      }

      stepNum++;
      adamStep(model.trainableLayers, lr, curBatch, weightDecay, stepNum);
    }

    const trLoss = trainLoss / shuffledTrain.length;
    const trAcc = trainCorrect / shuffledTrain.length;
    const valMetrics = evaluateSplit(model, val, tensors, labels);

    history.push({
      epoch,
      lr: Number(lr.toFixed(6)),
      trainLoss: Number(trLoss.toFixed(4)),
      trainAcc: Number((trAcc * 100).toFixed(2)),
      valLoss: Number(valMetrics.loss.toFixed(4)),
      valAcc: Number((valMetrics.accuracy * 100).toFixed(2))
    });

    if (valMetrics.accuracy > bestValAcc || (valMetrics.accuracy === bestValAcc && valMetrics.loss < bestValLoss)) {
      bestValAcc = valMetrics.accuracy;
      bestValLoss = valMetrics.loss;
      bestEpoch = epoch;
      bestWeights = model.snapshotWeights();
    }

    console.log(
      `  Epoch ${String(epoch).padStart(2, '0')}/${epochs} | LR=${lr.toFixed(5)} | ` +
      `Train Loss=${trLoss.toFixed(4)} Acc=${(trAcc * 100).toFixed(1)}% | ` +
      `Val Loss=${valMetrics.loss.toFixed(4)} Acc=${(valMetrics.accuracy * 100).toFixed(1)}%`
    );
  }

  const elapsedSec = ((Date.now() - trainStart) / 1000).toFixed(2);
  console.log(`[OcuScan Trainer] Completed in ${elapsedSec}s. Best checkpoint: Epoch ${bestEpoch} (Val Acc=${(bestValAcc * 100).toFixed(2)}%)`);

  // Prune weights (35% global magnitude pruning)
  const { prunedWeights, stats: pruneStats } = pruneWeights(bestWeights, 0.35);
  console.log(`[OcuScan Optimizer] Applied Magnitude Pruning: ${pruneStats.sparsityPct}% sparsity (${pruneStats.zeroedWeights}/${pruneStats.totalWeights} weights zeroed)`);

  // Export ONNX models
  const fp32Buf = buildOcuScanOnnx(bestWeights, 'fp32');
  const fp16Buf = buildOcuScanOnnx(prunedWeights, 'fp16');
  const int8Buf = buildOcuScanOnnx(prunedWeights, 'int8');

  const fp32Path = path.join(MODELS_DIR, 'ocuscan_cnn_fp32.onnx');
  const fp16Path = path.join(MODELS_DIR, 'ocuscan_cnn_fp16.onnx');
  const int8Path = path.join(MODELS_DIR, 'ocuscan_cnn_int8.onnx');

  fs.writeFileSync(fp32Path, fp32Buf);
  fs.writeFileSync(fp16Path, fp16Buf);
  fs.writeFileSync(int8Path, int8Buf);

  // Verify ONNX models execute cleanly on a held-out test sample
  const testSample = tensors[test[0]];
  const pFp32 = await verifyOnnxFile(fp32Path, testSample);
  const pFp16 = await verifyOnnxFile(fp16Path, testSample);
  const pInt8 = await verifyOnnxFile(int8Path, testSample);

  const totalParams = prunedWeights.convs.reduce((s, c) => s + c.weights.length + c.bias.length, 0) +
                      prunedWeights.fcs.reduce((s, f) => s + f.weights.length + f.bias.length, 0);

  const summary = {
    architecture: 'OcuScanCNN (4-Layer Conv2D + GlobalAvgPool + 2-Layer Dense)',
    inputShape: [1, 3, 64, 64],
    totalParameters: totalParams,
    trainingTimeSeconds: Number(elapsedSec),
    epochs,
    bestEpoch,
    bestValAccuracyPct: Number((bestValAcc * 100).toFixed(2)),
    bestValLoss: Number(bestValLoss.toFixed(4)),
    pruning: pruneStats,
    models: {
      fp32: { file: 'ocuscan_cnn_fp32.onnx', bytes: fp32Buf.length, kb: Number((fp32Buf.length / 1024).toFixed(2)) },
      fp16: { file: 'ocuscan_cnn_fp16.onnx', bytes: fp16Buf.length, kb: Number((fp16Buf.length / 1024).toFixed(2)) },
      int8: { file: 'ocuscan_cnn_int8.onnx', bytes: int8Buf.length, kb: Number((int8Buf.length / 1024).toFixed(2)) }
    },
    sanitySampleProbs: {
      fp32: pFp32.map((v) => Number(v.toFixed(5))),
      fp16: pFp16.map((v) => Number(v.toFixed(5))),
      int8: pInt8.map((v) => Number(v.toFixed(5)))
    },
    history,
    trainedAt: new Date().toISOString()
  };

  fs.writeFileSync(path.join(MODELS_DIR, 'training_history.json'), JSON.stringify(summary, null, 2));

  console.log(`[OcuScan ONNX] Saved FP32: ${summary.models.fp32.kb} KB | FP16: ${summary.models.fp16.kb} KB | INT8: ${summary.models.int8.kb} KB`);
  console.log('[OcuScan ONNX] All 3 ONNX models verified successfully with onnxruntime-node!');
}

if (require.main === module) {
  main().catch((err) => {
    console.error('[OcuScan Trainer] Error:', err);
    process.exit(1);
  });
}
