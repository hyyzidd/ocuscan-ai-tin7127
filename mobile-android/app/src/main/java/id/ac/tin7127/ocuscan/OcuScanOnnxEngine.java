package id.ac.tin7127.ocuscan;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;

/**
 * Pure-Java ONNX CNN Inference Engine for OcuScan AI (zero external runtime deps).
 * Parses real ONNX IR v8 / Opset 19 protobuf models in all 3 precisions:
 *   - FP32 baseline (`ocuscan_cnn_fp32.onnx`)
 *   - Pruned + IEEE-754 Float16 (`ocuscan_cnn_fp16.onnx`)
 *   - Pruned + Per-Channel INT8 DequantizeLinear (`ocuscan_cnn_int8.onnx`)
 *
 * Executes: Conv -> Relu -> (MaxPool) -> GlobalAveragePool -> Flatten -> Gemm -> Relu -> Gemm -> Softmax.
 */
public final class OcuScanOnnxEngine {

    public static final class PredictionResult {
        public final OcuScanMeta.ClassInfo predictedClass;
        public final float[] probabilities; // length 4
        public final double confidencePct;
        public final OcuScanMeta.Biomarkers biomarkers;
        public final String variant;
        public final String engineName;
        public final double latencyMs;

        public PredictionResult(OcuScanMeta.ClassInfo predictedClass, float[] probabilities,
                                double confidencePct, OcuScanMeta.Biomarkers biomarkers,
                                String variant, String engineName, double latencyMs) {
            this.predictedClass = predictedClass;
            this.probabilities = probabilities;
            this.confidencePct = confidencePct;
            this.biomarkers = biomarkers;
            this.variant = variant;
            this.engineName = engineName;
            this.latencyMs = latencyMs;
        }
    }

    public static final class CompareResult {
        public final PredictionResult fp32;
        public final PredictionResult fp16;
        public final PredictionResult int8;
        public final boolean sameLabelFp16;
        public final boolean sameLabelInt8;
        public final double maxProbDiffFp16;
        public final double maxProbDiffInt8;

        public CompareResult(PredictionResult fp32, PredictionResult fp16, PredictionResult int8) {
            this.fp32 = fp32;
            this.fp16 = fp16;
            this.int8 = int8;
            this.sameLabelFp16 = fp32.predictedClass.id == fp16.predictedClass.id;
            this.sameLabelInt8 = fp32.predictedClass.id == int8.predictedClass.id;
            double d16 = 0, d8 = 0;
            for (int i = 0; i < 4; i++) {
                d16 = Math.max(d16, Math.abs(fp32.probabilities[i] - fp16.probabilities[i]));
                d8 = Math.max(d8, Math.abs(fp32.probabilities[i] - int8.probabilities[i]));
            }
            this.maxProbDiffFp16 = Math.round(d16 * 1_000_000.0) / 1_000_000.0;
            this.maxProbDiffInt8 = Math.round(d8 * 1_000_000.0) / 1_000_000.0;
        }
    }

    private static final class TensorData {
        String name = "";
        int dataType = 0; // 1=FLOAT, 3=INT8, 10=FLOAT16
        List<Integer> dims = new ArrayList<>();
        byte[] rawData = new byte[0];
    }

    private static final class NodeData {
        String opType = "";
        String name = "";
        List<String> inputs = new ArrayList<>();
        List<String> outputs = new ArrayList<>();
        Map<String, List<Long>> intListAttrs = new HashMap<>();
        Map<String, Long> intAttrs = new HashMap<>();
    }

    private static final class ConvLayer {
        final int inC, outC, k, stride, pad, pool;
        final float[] weights; // [outC, inC, k, k]
        final float[] bias;    // [outC]

        ConvLayer(int inC, int outC, int k, int stride, int pad, int pool, float[] weights, float[] bias) {
            this.inC = inC;
            this.outC = outC;
            this.k = k;
            this.stride = stride;
            this.pad = pad;
            this.pool = pool;
            this.weights = weights;
            this.bias = bias;
        }
    }

    private static final class GemmLayer {
        final int inDim, outDim;
        final float[] weights; // [outDim, inDim] (transB=1)
        final float[] bias;    // [outDim]
        final boolean hasRelu;

        GemmLayer(int inDim, int outDim, float[] weights, float[] bias, boolean hasRelu) {
            this.inDim = inDim;
            this.outDim = outDim;
            this.weights = weights;
            this.bias = bias;
            this.hasRelu = hasRelu;
        }
    }

    private final String variant;
    private final List<ConvLayer> convLayers = new ArrayList<>();
    private final List<GemmLayer> gemmLayers = new ArrayList<>();
    private final int fileBytes;
    private final double loadTimeMs;

    public OcuScanOnnxEngine(InputStream onnxStream, String variant) throws IOException {
        long t0 = System.nanoTime();
        this.variant = variant;
        byte[] bytes = readAllBytes(onnxStream);
        this.fileBytes = bytes.length;
        parseOnnx(bytes);
        this.loadTimeMs = (System.nanoTime() - t0) / 1_000_000.0;
    }

    public int getFileBytes() {
        return fileBytes;
    }

    public double getLoadTimeMs() {
        return loadTimeMs;
    }

    public String getVariant() {
        return variant;
    }

    public PredictionResult predict(float[] nchwInput) {
        long t0 = System.nanoTime();
        float[] cur = nchwInput;
        int curC = OcuScanMeta.CHANNELS;
        int curH = OcuScanMeta.IMG_SIZE;
        int curW = OcuScanMeta.IMG_SIZE;

        for (ConvLayer conv : convLayers) {
            int outH = (curH + 2 * conv.pad - conv.k) / conv.stride + 1;
            int outW = (curW + 2 * conv.pad - conv.k) / conv.stride + 1;
            float[] out = new float[conv.outC * outH * outW];

            for (int oc = 0; oc < conv.outC; oc++) {
                float b = conv.bias[oc];
                int ocBase = oc * outH * outW;
                int wOcBase = oc * conv.inC * conv.k * conv.k;
                for (int oh = 0; oh < outH; oh++) {
                    int ihBase = oh * conv.stride - conv.pad;
                    for (int ow = 0; ow < outW; ow++) {
                        int iwBase = ow * conv.stride - conv.pad;
                        float sum = b;
                        for (int ic = 0; ic < conv.inC; ic++) {
                            int inIcBase = ic * curH * curW;
                            int wIcBase = wOcBase + ic * conv.k * conv.k;
                            for (int kh = 0; kh < conv.k; kh++) {
                                int ih = ihBase + kh;
                                if (ih < 0 || ih >= curH) continue;
                                int inRow = inIcBase + ih * curW;
                                int wRow = wIcBase + kh * conv.k;
                                for (int kw = 0; kw < conv.k; kw++) {
                                    int iw = iwBase + kw;
                                    if (iw < 0 || iw >= curW) continue;
                                    sum += cur[inRow + iw] * conv.weights[wRow + kw];
                                }
                            }
                        }
                        out[ocBase + oh * outW + ow] = sum > 0f ? sum : 0f; // ReLU
                    }
                }
            }

            cur = out;
            curC = conv.outC;
            curH = outH;
            curW = outW;

            if (conv.pool > 1) {
                int p = conv.pool;
                int pH = curH / p;
                int pW = curW / p;
                float[] pooled = new float[curC * pH * pW];
                for (int c = 0; c < curC; c++) {
                    int cInBase = c * curH * curW;
                    int cOutBase = c * pH * pW;
                    for (int oh = 0; oh < pH; oh++) {
                        for (int ow = 0; ow < pW; ow++) {
                            float maxV = -Float.MAX_VALUE;
                            for (int kh = 0; kh < p; kh++) {
                                int row = cInBase + (oh * p + kh) * curW;
                                for (int kw = 0; kw < p; kw++) {
                                    float v = cur[row + ow * p + kw];
                                    if (v > maxV) maxV = v;
                                }
                            }
                            pooled[cOutBase + oh * pW + ow] = maxV;
                        }
                    }
                }
                cur = pooled;
                curH = pH;
                curW = pW;
            }
        }

        // GlobalAveragePool -> Flatten
        float[] vec = new float[curC];
        int spatial = curH * curW;
        for (int c = 0; c < curC; c++) {
            float sum = 0f;
            int base = c * spatial;
            for (int i = 0; i < spatial; i++) sum += cur[base + i];
            vec[c] = sum / spatial;
        }

        // Fully Connected (Gemm transB=1)
        for (GemmLayer fc : gemmLayers) {
            float[] next = new float[fc.outDim];
            for (int o = 0; o < fc.outDim; o++) {
                float sum = fc.bias[o];
                int wBase = o * fc.inDim;
                for (int i = 0; i < fc.inDim; i++) {
                    sum += vec[i] * fc.weights[wBase + i];
                }
                if (fc.hasRelu && sum < 0f) sum = 0f;
                next[o] = sum;
            }
            vec = next;
        }

        // Softmax
        float maxLogit = vec[0];
        for (int i = 1; i < vec.length; i++) {
            if (vec[i] > maxLogit) maxLogit = vec[i];
        }
        float[] probs = new float[vec.length];
        double expSum = 0.0;
        for (int i = 0; i < vec.length; i++) {
            double e = Math.exp(vec[i] - maxLogit);
            probs[i] = (float) e;
            expSum += e;
        }
        for (int i = 0; i < probs.length; i++) {
            probs[i] = (float) (probs[i] / expSum);
        }

        double latencyMs = (System.nanoTime() - t0) / 1_000_000.0;
        latencyMs = Math.round(latencyMs * 100.0) / 100.0;

        int bestId = 0;
        for (int i = 1; i < probs.length; i++) {
            if (probs[i] > probs[bestId]) bestId = i;
        }

        double confPct = Math.round(probs[bestId] * 10000.0) / 100.0;
        OcuScanMeta.Biomarkers bio = OcuScanMeta.computeBiomarkers(nchwInput);

        return new PredictionResult(
                OcuScanMeta.CLASSES[bestId],
                probs,
                confPct,
                bio,
                variant,
                "Mobile Offline ONNX (Java)",
                latencyMs
        );
    }

    // ---- ONNX Graph Reconstruction ----

    private void parseOnnx(byte[] modelBytes) throws IOException {
        Map<String, TensorData> initializers = new HashMap<>();
        List<NodeData> nodes = new ArrayList<>();

        int pos = 0;
        while (pos < modelBytes.length) {
            long[] tagRes = readVarint(modelBytes, pos);
            int fieldNumber = (int) (tagRes[0] >>> 3);
            int wireType = (int) (tagRes[0] & 7);
            pos = (int) tagRes[1];

            if (fieldNumber == 7 && wireType == 2) { // ModelProto.graph
                long[] lenRes = readVarint(modelBytes, pos);
                int len = (int) lenRes[0];
                int start = (int) lenRes[1];
                parseGraph(modelBytes, start, start + len, initializers, nodes);
                pos = start + len;
            } else {
                pos = skipField(modelBytes, pos, wireType);
            }
        }

        // Resolve weight tensors (direct FP32, Cast FP16->FP32, or DequantizeLinear INT8->FP32)
        Map<String, float[]> floatWeights = new HashMap<>();
        for (TensorData td : initializers.values()) {
            if (td.dataType == 1) {
                floatWeights.put(td.name, bytesToFloatArray(td.rawData));
            }
        }

        for (NodeData n : nodes) {
            if ("Cast".equals(n.opType) && !n.inputs.isEmpty() && !n.outputs.isEmpty()) {
                TensorData src = initializers.get(n.inputs.get(0));
                if (src != null && src.dataType == 10) {
                    floatWeights.put(n.outputs.get(0), fp16BytesToFloatArray(src.rawData));
                }
            } else if ("DequantizeLinear".equals(n.opType) && n.inputs.size() >= 3 && !n.outputs.isEmpty()) {
                TensorData qTd = initializers.get(n.inputs.get(0));
                TensorData sTd = initializers.get(n.inputs.get(1));
                TensorData zTd = initializers.get(n.inputs.get(2));
                if (qTd != null && sTd != null && zTd != null) {
                    int outC = qTd.dims.get(0);
                    float[] scales = bytesToFloatArray(sTd.rawData);
                    byte[] zps = zTd.rawData;
                    byte[] qs = qTd.rawData;
                    int stride = qs.length / outC;
                    float[] dq = new float[qs.length];
                    for (int c = 0; c < outC; c++) {
                        float sc = scales[c];
                        int zp = zps[c];
                        int base = c * stride;
                        for (int i = 0; i < stride; i++) {
                            dq[base + i] = (qs[base + i] - zp) * sc;
                        }
                    }
                    floatWeights.put(n.outputs.get(0), dq);
                }
            }
        }

        // Build Conv and Gemm layers in topological order
        for (int i = 0; i < nodes.size(); i++) {
            NodeData n = nodes.get(i);
            if ("Conv".equals(n.opType)) {
                String wName = n.inputs.get(1);
                String bName = n.inputs.get(2);
                TensorData wMeta = findTensorMetaForWeight(wName, initializers, nodes);
                int outC = wMeta.dims.get(0);
                int inC = wMeta.dims.get(1);
                int k = wMeta.dims.get(2);
                int stride = n.intListAttrs.containsKey("strides") ? n.intListAttrs.get("strides").get(0).intValue() : 1;
                int pad = n.intListAttrs.containsKey("pads") ? n.intListAttrs.get("pads").get(0).intValue() : 0;
                int pool = 1;
                // Check if Relu -> MaxPool follows
                if (i + 2 < nodes.size() && "MaxPool".equals(nodes.get(i + 2).opType)) {
                    NodeData mp = nodes.get(i + 2);
                    if (mp.intListAttrs.containsKey("kernel_shape")) {
                        pool = mp.intListAttrs.get("kernel_shape").get(0).intValue();
                    }
                }
                convLayers.add(new ConvLayer(inC, outC, k, stride, pad, pool,
                        floatWeights.get(wName), floatWeights.get(bName)));
            } else if ("Gemm".equals(n.opType)) {
                String wName = n.inputs.get(1);
                String bName = n.inputs.get(2);
                TensorData wMeta = findTensorMetaForWeight(wName, initializers, nodes);
                int outDim = wMeta.dims.get(0);
                int inDim = wMeta.dims.get(1);
                boolean hasRelu = (i + 1 < nodes.size() && "Relu".equals(nodes.get(i + 1).opType));
                gemmLayers.add(new GemmLayer(inDim, outDim,
                        floatWeights.get(wName), floatWeights.get(bName), hasRelu));
            }
        }
        if (convLayers.isEmpty() || gemmLayers.isEmpty()) {
            throw new IOException("ONNX CNN layers could not be parsed for variant: " + variant);
        }
    }

    private static TensorData findTensorMetaForWeight(String wName, Map<String, TensorData> inits, List<NodeData> nodes) {
        if (inits.containsKey(wName)) return inits.get(wName);
        for (NodeData n : nodes) {
            if (!n.outputs.isEmpty() && wName.equals(n.outputs.get(0)) && !n.inputs.isEmpty()) {
                TensorData td = inits.get(n.inputs.get(0));
                if (td != null) return td;
            }
        }
        return null;
    }

    // ---- Low-Level Protobuf Wire Parser ----

    private static void parseGraph(byte[] buf, int start, int end,
                                   Map<String, TensorData> initializers, List<NodeData> nodes) throws IOException {
        int pos = start;
        while (pos < end) {
            long[] tagRes = readVarint(buf, pos);
            int field = (int) (tagRes[0] >>> 3);
            int wire = (int) (tagRes[0] & 7);
            pos = (int) tagRes[1];

            if ((field == 1 || field == 5) && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                if (field == 1) {
                    nodes.add(parseNode(buf, s, s + len));
                } else {
                    TensorData td = parseTensor(buf, s, s + len);
                    initializers.put(td.name, td);
                }
                pos = s + len;
            } else {
                pos = skipField(buf, pos, wire);
            }
        }
    }

    private static NodeData parseNode(byte[] buf, int start, int end) throws IOException {
        NodeData n = new NodeData();
        int pos = start;
        while (pos < end) {
            long[] tagRes = readVarint(buf, pos);
            int field = (int) (tagRes[0] >>> 3);
            int wire = (int) (tagRes[0] & 7);
            pos = (int) tagRes[1];

            if (wire == 2 && (field == 1 || field == 2 || field == 3 || field == 4 || field == 5)) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                if (field == 1) n.inputs.add(new String(buf, s, len, StandardCharsets.UTF_8));
                else if (field == 2) n.outputs.add(new String(buf, s, len, StandardCharsets.UTF_8));
                else if (field == 3) n.name = new String(buf, s, len, StandardCharsets.UTF_8);
                else if (field == 4) n.opType = new String(buf, s, len, StandardCharsets.UTF_8);
                else parseAttribute(buf, s, s + len, n);
                pos = s + len;
            } else {
                pos = skipField(buf, pos, wire);
            }
        }
        return n;
    }

    private static void parseAttribute(byte[] buf, int start, int end, NodeData node) throws IOException {
        String name = "";
        Long intVal = null;
        List<Long> ints = new ArrayList<>();
        int pos = start;
        while (pos < end) {
            long[] tagRes = readVarint(buf, pos);
            int field = (int) (tagRes[0] >>> 3);
            int wire = (int) (tagRes[0] & 7);
            pos = (int) tagRes[1];

            if (field == 1 && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                name = new String(buf, s, len, StandardCharsets.UTF_8);
                pos = s + len;
            } else if (field == 3 && wire == 0) {
                long[] v = readVarint(buf, pos);
                intVal = v[0];
                pos = (int) v[1];
            } else if (field == 8 && wire == 0) {
                long[] v = readVarint(buf, pos);
                ints.add(v[0]);
                pos = (int) v[1];
            } else if (field == 8 && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                int p = s;
                while (p < s + len) {
                    long[] v = readVarint(buf, p);
                    ints.add(v[0]);
                    p = (int) v[1];
                }
                pos = s + len;
            } else {
                pos = skipField(buf, pos, wire);
            }
        }
        if (intVal != null) node.intAttrs.put(name, intVal);
        if (!ints.isEmpty()) node.intListAttrs.put(name, ints);
    }

    private static TensorData parseTensor(byte[] buf, int start, int end) throws IOException {
        TensorData td = new TensorData();
        int pos = start;
        while (pos < end) {
            long[] tagRes = readVarint(buf, pos);
            int field = (int) (tagRes[0] >>> 3);
            int wire = (int) (tagRes[0] & 7);
            pos = (int) tagRes[1];

            if (field == 1 && wire == 0) {
                long[] v = readVarint(buf, pos);
                td.dims.add((int) v[0]);
                pos = (int) v[1];
            } else if (field == 1 && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                int p = s;
                while (p < s + len) {
                    long[] v = readVarint(buf, p);
                    td.dims.add((int) v[0]);
                    p = (int) v[1];
                }
                pos = s + len;
            } else if (field == 2 && wire == 0) {
                long[] v = readVarint(buf, pos);
                td.dataType = (int) v[0];
                pos = (int) v[1];
            } else if (field == 8 && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                td.name = new String(buf, s, len, StandardCharsets.UTF_8);
                pos = s + len;
            } else if (field == 9 && wire == 2) {
                long[] lenRes = readVarint(buf, pos);
                int len = (int) lenRes[0];
                int s = (int) lenRes[1];
                td.rawData = new byte[len];
                System.arraycopy(buf, s, td.rawData, 0, len);
                pos = s + len;
            } else {
                pos = skipField(buf, pos, wire);
            }
        }
        return td;
    }

    private static long[] readVarint(byte[] buf, int pos) {
        long result = 0;
        int shift = 0;
        while (pos < buf.length) {
            int b = buf[pos++] & 0xFF;
            result |= ((long) (b & 0x7F)) << shift;
            if ((b & 0x80) == 0) break;
            shift += 7;
        }
        return new long[]{result, pos};
    }

    private static int skipField(byte[] buf, int pos, int wireType) throws IOException {
        if (wireType == 0) return (int) readVarint(buf, pos)[1];
        if (wireType == 1) return pos + 8;
        if (wireType == 2) {
            long[] lenRes = readVarint(buf, pos);
            return (int) (lenRes[1] + lenRes[0]);
        }
        if (wireType == 5) return pos + 4;
        throw new IOException("Unsupported protobuf wire type: " + wireType);
    }

    private static float[] bytesToFloatArray(byte[] raw) {
        int n = raw.length / 4;
        float[] out = new float[n];
        ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer().get(out);
        return out;
    }

    private static float[] fp16BytesToFloatArray(byte[] raw) {
        int n = raw.length / 2;
        float[] out = new float[n];
        ByteBuffer bb = ByteBuffer.wrap(raw).order(ByteOrder.LITTLE_ENDIAN);
        for (int i = 0; i < n; i++) {
            out[i] = float16ToFloat(bb.getShort() & 0xFFFF);
        }
        return out;
    }

    /**
     * Exact IEEE-754 binary16 -> binary32 conversion.
     */
    private static float float16ToFloat(int hBits) {
        int sign = (hBits & 0x8000) << 16;
        int exp = (hBits >>> 10) & 0x1F;
        int mant = hBits & 0x03FF;

        if (exp == 0) {
            if (mant == 0) return Float.intBitsToFloat(sign);
            // Subnormal number
            while ((mant & 0x0400) == 0) {
                mant <<= 1;
                exp -= 1;
            }
            exp += 1;
            mant &= ~0x0400;
            return Float.intBitsToFloat(sign | ((exp + 127 - 15) << 23) | (mant << 13));
        }
        if (exp == 31) {
            return Float.intBitsToFloat(sign | 0x7F800000 | (mant << 13));
        }
        return Float.intBitsToFloat(sign | ((exp + 127 - 15) << 23) | (mant << 13));
    }

    private static byte[] readAllBytes(InputStream is) throws IOException {
        ByteArrayOutputStream bos = new ByteArrayOutputStream();
        byte[] tmp = new byte[8192];
        int r;
        while ((r = is.read(tmp)) != -1) bos.write(tmp, 0, r);
        return bos.toByteArray();
    }
}
