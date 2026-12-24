package id.ac.tin7127.ocuscan;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.BufferedReader;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;

/**
 * HTTP REST client connecting OcuScan AI Android App with the Laptop Cloud REST API.
 */
public final class CloudApiClient {

    public static final class HistoryEntry {
        public final String timestamp;
        public final String source;
        public final String variant;
        public final String className;
        public final double confidencePct;
        public final double latencyMs;

        public HistoryEntry(String timestamp, String source, String variant,
                            String className, double confidencePct, double latencyMs) {
            this.timestamp = timestamp;
            this.source = source;
            this.variant = variant;
            this.className = className;
            this.confidencePct = confidencePct;
            this.latencyMs = latencyMs;
        }
    }

    private CloudApiClient() {}

    public static String normalizeBaseUrl(String raw) {
        if (raw == null) return "http://192.168.1.8:3000";
        String u = raw.trim();
        if (u.isEmpty()) return "http://192.168.1.8:3000";
        if (!u.startsWith("http://") && !u.startsWith("https://")) {
            u = "http://" + u;
        }
        while (u.endsWith("/")) {
            u = u.substring(0, u.length() - 1);
        }
        return u;
    }

    public static JSONObject getHealth(String baseUrl) throws Exception {
        return new JSONObject(request("GET", normalizeBaseUrl(baseUrl) + "/api/health", null, 3500));
    }

    public static OcuScanOnnxEngine.PredictionResult predict(String baseUrl, float[] tensor, String variant) throws Exception {
        JSONObject payload = new JSONObject();
        JSONArray arr = new JSONArray();
        for (float v : tensor) arr.put(v);
        payload.put("tensor", arr);
        payload.put("variant", variant);
        payload.put("source", "Android Mobile App");

        String body = request("POST", normalizeBaseUrl(baseUrl) + "/api/predict", payload.toString(), 8000);
        JSONObject json = new JSONObject(body);
        if (!json.optBoolean("ok", false)) {
            throw new Exception(json.optString("error", "Cloud API error"));
        }
        return parsePrediction(json);
    }

    public static OcuScanOnnxEngine.CompareResult compare(String baseUrl, float[] tensor) throws Exception {
        JSONObject payload = new JSONObject();
        JSONArray arr = new JSONArray();
        for (float v : tensor) arr.put(v);
        payload.put("tensor", arr);

        String body = request("POST", normalizeBaseUrl(baseUrl) + "/api/compare", payload.toString(), 10000);
        JSONObject json = new JSONObject(body);
        if (!json.optBoolean("ok", false)) {
            throw new Exception(json.optString("error", "Cloud API compare error"));
        }
        return new OcuScanOnnxEngine.CompareResult(
                parsePrediction(json.getJSONObject("fp32")),
                parsePrediction(json.getJSONObject("fp16")),
                parsePrediction(json.getJSONObject("int8"))
        );
    }

    public static List<HistoryEntry> fetchHistory(String baseUrl) throws Exception {
        String body = request("GET", normalizeBaseUrl(baseUrl) + "/api/history", null, 4000);
        JSONObject json = new JSONObject(body);
        JSONArray arr = json.optJSONArray("history");
        List<HistoryEntry> list = new ArrayList<>();
        if (arr == null) return list;
        for (int i = 0; i < arr.length(); i++) {
            JSONObject h = arr.getJSONObject(i);
            list.add(new HistoryEntry(
                    h.optString("timestamp", ""),
                    h.optString("source", "Cloud API"),
                    h.optString("variant", "int8"),
                    h.optString("className", "-"),
                    h.optDouble("confidencePct", 0.0),
                    h.optDouble("latencyMs", 0.0)
            ));
        }
        return list;
    }

    private static OcuScanOnnxEngine.PredictionResult parsePrediction(JSONObject json) throws Exception {
        JSONObject pred = json.getJSONObject("prediction");
        int classId = pred.getInt("classId");
        double confPct = pred.getDouble("confidencePct");

        JSONArray probArr = json.getJSONArray("probabilities");
        float[] probs = new float[4];
        for (int i = 0; i < Math.min(4, probArr.length()); i++) {
            probs[i] = (float) probArr.getJSONObject(i).getDouble("probability");
        }

        JSONObject bioObj = json.getJSONObject("biomarkers");
        OcuScanMeta.Biomarkers bio = new OcuScanMeta.Biomarkers(
                bioObj.optDouble("centralOpacityIndex", 0),
                bioObj.optDouble("pupilClarityScore", 0),
                bioObj.optDouble("scleralHyperemiaIndex", 0),
                bioObj.optDouble("limbalAsymmetry", 0),
                bioObj.optDouble("pupilSaturationPct", 0)
        );

        JSONObject tel = json.getJSONObject("telemetry");
        String variant = tel.optString("modelVariant", "int8");
        double latencyMs = tel.optDouble("latencyMs", 0.0);

        return new OcuScanOnnxEngine.PredictionResult(
                OcuScanMeta.CLASSES[classId],
                probs,
                confPct,
                bio,
                variant,
                "Cloud REST API (ONNX-Node)",
                latencyMs
        );
    }

    private static String request(String method, String urlStr, String jsonBody, int timeoutMs) throws Exception {
        HttpURLConnection conn = (HttpURLConnection) new URL(urlStr).openConnection();
        conn.setRequestMethod(method);
        conn.setConnectTimeout(timeoutMs);
        conn.setReadTimeout(timeoutMs);
        conn.setRequestProperty("Accept", "application/json");
        if (jsonBody != null) {
            conn.setDoOutput(true);
            conn.setRequestProperty("Content-Type", "application/json; charset=UTF-8");
            byte[] outBytes = jsonBody.getBytes(StandardCharsets.UTF_8);
            try (OutputStream os = conn.getOutputStream()) {
                os.write(outBytes);
            }
        }

        int code = conn.getResponseCode();
        InputStream is = code >= 200 && code < 400 ? conn.getInputStream() : conn.getErrorStream();
        StringBuilder sb = new StringBuilder();
        if (is != null) {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(is, StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) sb.append(line);
            }
        }
        conn.disconnect();
        if (code < 200 || code >= 300) {
            throw new Exception("HTTP " + code);
        }
        return sb.toString();
    }
}
