/**
 * Pure-JS ONNX Model Serializer using protobufjs (IR v8, Opset 19).
 * Exports 3 standards-compliant ONNX models for OcuScan CNN:
 *   1. ocuscan_cnn_fp32.onnx : Baseline FP32 CNN
 *   2. ocuscan_cnn_fp16.onnx : Pruned + IEEE 754 Float16 Quantized CNN (~50% compression)
 *   3. ocuscan_cnn_int8.onnx : Pruned + Per-Channel INT8 Quantized CNN (~75% compression)
 *
 * Graph architecture:
 *   input [N, 3, 64, 64]
 *   -> Conv1 (3->16, 3x3, s=2, p=1) -> Relu
 *   -> Conv2 (16->24, 3x3, s=2, p=1) -> Relu
 *   -> Conv3 (24->32, 3x3, s=1, p=1) -> Relu -> MaxPool (2x2, s=2)
 *   -> Conv4 (32->48, 3x3, s=1, p=1) -> Relu -> GlobalAveragePool -> Flatten
 *   -> Gemm1 (48->24, transB=1) -> Relu
 *   -> Gemm2 (24->4, transB=1) -> Softmax(axis=1)
 *   -> probabilities [N, 4]
 */

const protobuf = require('protobufjs');

const ONNX_PROTO_SCHEMA = `
syntax = "proto3";
package onnx;

message AttributeProto {
  string name = 1;
  float f = 2;
  int64 i = 3;
  bytes s = 4;
  TensorProto t = 5;
  repeated float floats = 7;
  repeated int64 ints = 8;
  int32 type = 20;
}

message ValueInfoProto {
  string name = 1;
  TypeProto type = 2;
}

message TypeProto {
  message Tensor {
    int32 elem_type = 1;
    TensorShapeProto shape = 2;
  }
  Tensor tensor_type = 1;
}

message TensorShapeProto {
  message Dimension {
    oneof value {
      int64 dim_value = 1;
      string dim_param = 2;
    }
  }
  repeated Dimension dim = 1;
}

message NodeProto {
  repeated string input = 1;
  repeated string output = 2;
  string name = 3;
  string op_type = 4;
  repeated AttributeProto attribute = 5;
}

message TensorProto {
  repeated int64 dims = 1;
  int32 data_type = 2;
  repeated float float_data = 4;
  repeated int32 int32_data = 5;
  string name = 8;
  bytes raw_data = 9;
}

message GraphProto {
  repeated NodeProto node = 1;
  string name = 2;
  repeated TensorProto initializer = 5;
  repeated ValueInfoProto input = 11;
  repeated ValueInfoProto output = 12;
}

message OperatorSetIdProto {
  string domain = 1;
  int64 version = 2;
}

message ModelProto {
  int64 ir_version = 1;
  repeated OperatorSetIdProto opset_import = 8;
  string producer_name = 2;
  string producer_version = 3;
  string domain = 4;
  int64 model_version = 5;
  string doc_string = 6;
  GraphProto graph = 7;
}
`;

const DATA_TYPE = {
  FLOAT: 1,
  INT8: 3,
  INT64: 7,
  FLOAT16: 10
};

const ATTR_TYPE = {
  INT: 2,
  INTS: 7
};

let cachedRoot = null;
function getOnnxRoot() {
  if (!cachedRoot) {
    cachedRoot = protobuf.parse(ONNX_PROTO_SCHEMA).root;
  }
  return cachedRoot;
}

/**
 * Convert JS float32 number to IEEE 754 binary16 (uint16).
 */
function floatToFloat16Bits(val) {
  const f32 = new Float32Array(1);
  const u32 = new Uint32Array(f32.buffer);
  f32[0] = val;
  const x = u32[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  let mant = (x >> 13) & 0x3ff;

  if (exp <= 0) {
    if (exp < -10) return sign;
    mant = (mant | 0x400) >> (1 - exp);
    return sign | mant;
  }
  if (exp >= 31) {
    return sign | 0x7bff; // clamp to max finite FP16
  }
  return sign | (exp << 10) | mant;
}

function makeFloatTensor(name, dims, floatArray) {
  const buf = Buffer.from(floatArray.buffer, floatArray.byteOffset, floatArray.byteLength);
  return { name, dims, dataType: DATA_TYPE.FLOAT, rawData: Buffer.from(buf) };
}

function makeFloat16Tensor(name, dims, floatArray) {
  const u16 = new Uint16Array(floatArray.length);
  for (let i = 0; i < floatArray.length; i++) {
    u16[i] = floatToFloat16Bits(floatArray[i]);
  }
  const buf = Buffer.from(u16.buffer, u16.byteOffset, u16.byteLength);
  return { name, dims, dataType: DATA_TYPE.FLOAT16, rawData: Buffer.from(buf) };
}

function makeInt8Tensor(name, dims, int8Array) {
  const buf = Buffer.from(int8Array.buffer, int8Array.byteOffset, int8Array.byteLength);
  return { name, dims, dataType: DATA_TYPE.INT8, rawData: Buffer.from(buf) };
}

function makeTensorValueInfo(name, elemType, dims) {
  return {
    name,
    type: {
      tensorType: {
        elemType,
        shape: {
          dim: dims.map((d) => (typeof d === 'string' ? { dimParam: d } : { dimValue: d }))
        }
      }
    }
  };
}

function attrInt(name, value) {
  return { name, i: value, type: ATTR_TYPE.INT };
}

function attrInts(name, values) {
  return { name, ints: values, type: ATTR_TYPE.INTS };
}

/**
 * Per-channel symmetric INT8 quantization along axis 0 (outChannels).
 */
function quantizePerChannelInt8(weightsFloat, outChannels) {
  const stride = Math.floor(weightsFloat.length / outChannels);
  const scales = new Float32Array(outChannels);
  const zeroPoints = new Int8Array(outChannels);
  const qWeights = new Int8Array(weightsFloat.length);

  for (let c = 0; c < outChannels; c++) {
    const start = c * stride;
    let maxAbs = 0;
    for (let i = 0; i < stride; i++) {
      const a = Math.abs(weightsFloat[start + i]);
      if (a > maxAbs) maxAbs = a;
    }
    const scale = maxAbs > 1e-8 ? maxAbs / 127.0 : 1e-8;
    scales[c] = scale;
    zeroPoints[c] = 0;
    for (let i = 0; i < stride; i++) {
      const q = Math.round(weightsFloat[start + i] / scale);
      qWeights[start + i] = Math.max(-127, Math.min(127, q));
    }
  }
  return { qWeights, scales, zeroPoints };
}

/**
 * Build an ONNX ModelProto buffer for the trained OcuScan CNN.
 * @param {Object} modelWeights - { convs: [...], fcs: [...] }
 * @param {'fp32'|'fp16'|'int8'} precision
 */
function buildOcuScanOnnx(modelWeights, precision = 'fp32') {
  const root = getOnnxRoot();
  const ModelProto = root.lookupType('onnx.ModelProto');

  const nodes = [];
  const initializers = [];

  function addWeightInput(baseName, dims, floatWeights, outChannels) {
    if (precision === 'fp32') {
      initializers.push(makeFloatTensor(baseName, dims, floatWeights));
      return baseName;
    }
    if (precision === 'fp16') {
      const fp16Name = `${baseName}_fp16`;
      const castOut = `${baseName}_fp32`;
      initializers.push(makeFloat16Tensor(fp16Name, dims, floatWeights));
      nodes.push({
        opType: 'Cast',
        name: `cast_${baseName}`,
        input: [fp16Name],
        output: [castOut],
        attribute: [attrInt('to', DATA_TYPE.FLOAT)]
      });
      return castOut;
    }
    if (precision === 'int8') {
      const { qWeights, scales, zeroPoints } = quantizePerChannelInt8(floatWeights, outChannels);
      const qName = `${baseName}_int8`;
      const sName = `${baseName}_scale`;
      const zName = `${baseName}_zp`;
      const dqOut = `${baseName}_dequant`;
      initializers.push(makeInt8Tensor(qName, dims, qWeights));
      initializers.push(makeFloatTensor(sName, [outChannels], scales));
      initializers.push(makeInt8Tensor(zName, [outChannels], zeroPoints));
      nodes.push({
        opType: 'DequantizeLinear',
        name: `dequant_${baseName}`,
        input: [qName, sName, zName],
        output: [dqOut],
        attribute: [attrInt('axis', 0)]
      });
      return dqOut;
    }
    throw new Error(`Unsupported precision: ${precision}`);
  }

  let currentTensor = 'input';

  modelWeights.convs.forEach((conv, idx) => {
    const layerTag = `conv${idx + 1}`;
    const wDims = [conv.outC, conv.inC, conv.k, conv.k];
    const wInput = addWeightInput(`${layerTag}_W`, wDims, conv.weights, conv.outC);
    const bName = `${layerTag}_b`;
    initializers.push(makeFloatTensor(bName, [conv.outC], conv.bias));

    const convOut = `${layerTag}_out`;
    nodes.push({
      opType: 'Conv',
      name: layerTag,
      input: [currentTensor, wInput, bName],
      output: [convOut],
      attribute: [
        attrInts('kernel_shape', [conv.k, conv.k]),
        attrInts('strides', [conv.stride, conv.stride]),
        attrInts('pads', [conv.pad, conv.pad, conv.pad, conv.pad])
      ]
    });

    const reluOut = `${layerTag}_relu`;
    nodes.push({
      opType: 'Relu',
      name: `${layerTag}_act`,
      input: [convOut],
      output: [reluOut]
    });
    currentTensor = reluOut;

    if (conv.pool) {
      const poolOut = `${layerTag}_pool`;
      nodes.push({
        opType: 'MaxPool',
        name: `${layerTag}_maxpool`,
        input: [currentTensor],
        output: [poolOut],
        attribute: [
          attrInts('kernel_shape', [conv.pool, conv.pool]),
          attrInts('strides', [conv.pool, conv.pool])
        ]
      });
      currentTensor = poolOut;
    }
  });

  // GlobalAveragePool -> Flatten
  nodes.push({
    opType: 'GlobalAveragePool',
    name: 'global_avg_pool',
    input: [currentTensor],
    output: ['gap_out']
  });
  nodes.push({
    opType: 'Flatten',
    name: 'flatten',
    input: ['gap_out'],
    output: ['flat_out'],
    attribute: [attrInt('axis', 1)]
  });
  currentTensor = 'flat_out';

  // Fully Connected layers (Gemm with transB = 1 so weight shape is [outDim, inDim])
  modelWeights.fcs.forEach((fc, idx) => {
    const tag = `fc${idx + 1}`;
    const wDims = [fc.outDim, fc.inDim];
    const wInput = addWeightInput(`${tag}_W`, wDims, fc.weights, fc.outDim);
    const bName = `${tag}_b`;
    initializers.push(makeFloatTensor(bName, [fc.outDim], fc.bias));

    const gemmOut = `${tag}_out`;
    nodes.push({
      opType: 'Gemm',
      name: tag,
      input: [currentTensor, wInput, bName],
      output: [gemmOut],
      attribute: [attrInt('transB', 1)]
    });
    currentTensor = gemmOut;

    if (fc.activation === 'relu') {
      const actOut = `${tag}_relu`;
      nodes.push({
        opType: 'Relu',
        name: `${tag}_act`,
        input: [currentTensor],
        output: [actOut]
      });
      currentTensor = actOut;
    }
  });

  // Softmax output probabilities
  nodes.push({
    opType: 'Softmax',
    name: 'softmax',
    input: [currentTensor],
    output: ['probabilities'],
    attribute: [attrInt('axis', 1)]
  });

  const modelPayload = {
    irVersion: 8,
    opsetImport: [{ domain: '', version: 19 }],
    producerName: 'OcuScan-AI-Trainer',
    producerVersion: '1.0.0',
    domain: 'ai.ocuscan.medical',
    modelVersion: 1,
    docString: `OcuScan AI Medical Eye Screening CNN (${precision.toUpperCase()})`,
    graph: {
      name: `OcuScanCNN_${precision.toUpperCase()}`,
      node: nodes,
      initializer: initializers,
      input: [makeTensorValueInfo('input', DATA_TYPE.FLOAT, ['batch', 3, 64, 64])],
      output: [makeTensorValueInfo('probabilities', DATA_TYPE.FLOAT, ['batch', 4])]
    }
  };

  const errMsg = ModelProto.verify(modelPayload);
  if (errMsg) {
    throw new Error(`ONNX ModelProto verification failed: ${errMsg}`);
  }
  const message = ModelProto.create(modelPayload);
  return Buffer.from(ModelProto.encode(message).finish());
}

module.exports = { buildOcuScanOnnx };
