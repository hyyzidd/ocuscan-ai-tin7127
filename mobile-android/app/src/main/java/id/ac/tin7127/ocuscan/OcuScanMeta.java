package id.ac.tin7127.ocuscan;

import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.Paint;
import android.graphics.Rect;

/**
 * Shared image preprocessing, tensor contract, clinical metadata, and biomarker calculation.
 * Exact numerical match with `src/ml/image_utils.js` and `src/web/public/app.js`.
 */
public final class OcuScanMeta {

    public static final int IMG_SIZE = 64;
    public static final int CHANNELS = 3;
    public static final int INPUT_LEN = CHANNELS * IMG_SIZE * IMG_SIZE; // 12288

    public static final class ClassInfo {
        public final int id;
        public final String name;
        public final String labelId;
        public final String severity;
        public final String urgency;
        public final String colorHex;
        public final int color;
        public final String description;
        public final String recommendation;

        ClassInfo(int id, String name, String labelId, String severity, String urgency,
                  String colorHex, String description, String recommendation) {
            this.id = id;
            this.name = name;
            this.labelId = labelId;
            this.severity = severity;
            this.urgency = urgency;
            this.colorHex = colorHex;
            this.color = Color.parseColor(colorHex);
            this.description = description;
            this.recommendation = recommendation;
        }
    }

    public static final ClassInfo[] CLASSES = new ClassInfo[]{
        new ClassInfo(
            0,
            "Normal",
            "Mata Normal (Lensa Jernih)",
            "Normal / Sehat",
            "Rutin (Pemeriksaan tahunan)",
            "#10B981",
            "Struktur kornea, iris, dan pupil tampak jernih tanpa tanda kekeruhan lensa atau hiperemia vaskular signifikan.",
            "Pertahankan kesehatan mata dengan pencahayaan cukup, istirahat layar berkala (aturan 20-20-20), dan kontrol rutin 1 kali per tahun."
        ),
        new ClassInfo(
            1,
            "Cataract",
            "Indikasi Katarak (Kekeruhan Lensa)",
            "Perlu Evaluasi Dokter Mata",
            "Prioritas Sedang–Tinggi (Rujuk Poli Mata)",
            "#F59E0B",
            "Terdeteksi pola kekeruhan/opasitas pada area pupil-lensa sentral yang menurunkan kontras optik pupil.",
            "Segera konsultasikan ke dokter spesialis mata (Sp.M) untuk pemeriksaan slit-lamp guna menilai derajat kekeruhan lensa dan kebutuhan terapi."
        ),
        new ClassInfo(
            2,
            "Conjunctivitis",
            "Indikasi Konjungtivitis (Mata Merah)",
            "Inflamasi Akut / Infeksi Permukaan",
            "Prioritas Sedang (1–2 hari)",
            "#EF4444",
            "Terdeteksi peningkatan vaskularisasi kemerahan (hiperemia) difus pada area konjungtiva/sklera mata.",
            "Hindari mengucek mata, jaga kebersihan tangan, hentikan pemakaian lensa kontak sementara, dan periksakan ke fasilitas kesehatan."
        ),
        new ClassInfo(
            3,
            "Pterygium",
            "Indikasi Pterigium (Jaringan Fibrovaskular)",
            "Lesi Pertumbuhan Konjungtiva",
            "Prioritas Terjadwal (Konsultasi Sp.M)",
            "#8B5CF6",
            "Terdeteksi pola jaringan fibrovaskular berbentuk baji/segitiga yang menjalar dari tepi sklera menuju limbus kornea.",
            "Gunakan kacamata pelindung anti-UV di luar ruangan dan konsultasikan ke dokter mata untuk memantau progresivitas invasi ke kornea."
        )
    };

    public static final class Biomarkers {
        public final double centralOpacityIndex;
        public final double pupilClarityScore;
        public final double scleralHyperemiaIndex;
        public final double limbalAsymmetry;
        public final double pupilSaturationPct;

        public Biomarkers(double centralOpacityIndex, double pupilClarityScore,
                          double scleralHyperemiaIndex, double limbalAsymmetry, double pupilSaturationPct) {
            this.centralOpacityIndex = centralOpacityIndex;
            this.pupilClarityScore = pupilClarityScore;
            this.scleralHyperemiaIndex = scleralHyperemiaIndex;
            this.limbalAsymmetry = limbalAsymmetry;
            this.pupilSaturationPct = pupilSaturationPct;
        }
    }

    public static final class SampleItem {
        public final String filename;
        public final String className;
        public final String displayLabel;
        public final int expectedClassId;

        public SampleItem(String filename, String className, String displayLabel, int expectedClassId) {
            this.filename = filename;
            this.className = className;
            this.displayLabel = displayLabel;
            this.expectedClassId = expectedClassId;
        }
    }

    public static final SampleItem[] SAMPLES = new SampleItem[]{
        new SampleItem("normal_test_1.png", "Normal", "Normal #1", 0),
        new SampleItem("normal_test_2.png", "Normal", "Normal #2", 0),
        new SampleItem("normal_test_3.png", "Normal", "Normal #3", 0),
        new SampleItem("cataract_test_1.png", "Cataract", "Cataract #1", 1),
        new SampleItem("cataract_test_2.png", "Cataract", "Cataract #2", 1),
        new SampleItem("cataract_test_3.png", "Cataract", "Cataract #3", 1),
        new SampleItem("conjunctivitis_test_1.png", "Conjunctivitis", "Conjunct. #1", 2),
        new SampleItem("conjunctivitis_test_2.png", "Conjunctivitis", "Conjunct. #2", 2),
        new SampleItem("conjunctivitis_test_3.png", "Conjunctivitis", "Conjunct. #3", 2),
        new SampleItem("pterygium_test_1.png", "Pterygium", "Pterygium #1", 3),
        new SampleItem("pterygium_test_2.png", "Pterygium", "Pterygium #2", 3),
        new SampleItem("pterygium_test_3.png", "Pterygium", "Pterygium #3", 3)
    };

    private OcuScanMeta() {}

    /**
     * Center-crop source bitmap into a square of targetSize x targetSize.
     */
    public static Bitmap centerCropSquare(Bitmap src, int targetSize) {
        int sw = src.getWidth();
        int sh = src.getHeight();
        int side = Math.min(sw, sh);
        int sx = (sw - side) / 2;
        int sy = (sh - side) / 2;

        Bitmap out = Bitmap.createBitmap(targetSize, targetSize, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        Paint p = new Paint(Paint.FILTER_BITMAP_FLAG);
        canvas.drawBitmap(src, new Rect(sx, sy, sx + side, sy + side),
                new Rect(0, 0, targetSize, targetSize), p);
        return out;
    }

    /**
     * Create crisp pixelated preview of 64x64 tensor bitmap scaled up for display.
     */
    public static Bitmap createPixelatedPreview(Bitmap tensor64, int displaySize) {
        Bitmap out = Bitmap.createBitmap(displaySize, displaySize, Bitmap.Config.ARGB_8888);
        Canvas canvas = new Canvas(out);
        Paint p = new Paint();
        p.setFilterBitmap(false);
        p.setAntiAlias(false);
        canvas.drawBitmap(tensor64, new Rect(0, 0, tensor64.getWidth(), tensor64.getHeight()),
                new Rect(0, 0, displaySize, displaySize), p);
        return out;
    }

    /**
     * Bilinear resize RGBA pixel array to 64x64 and normalize to NCHW float32 in [-1, 1].
     * Matches `rgbaToNchwFloat32` in `src/ml/image_utils.js`.
     */
    public static float[] bitmapToNchwFloat32(Bitmap src) {
        int sw = src.getWidth();
        int sh = src.getHeight();
        int side = Math.min(sw, sh);
        int cropX = (sw - side) / 2;
        int cropY = (sh - side) / 2;

        int[] pixels = new int[side * side];
        src.getPixels(pixels, 0, side, cropX, cropY, side, side);

        float[] out = new float[INPUT_LEN];
        int plane = IMG_SIZE * IMG_SIZE;

        for (int y = 0; y < IMG_SIZE; y++) {
            float sy = ((y + 0.5f) * side) / IMG_SIZE - 0.5f;
            int y0 = Math.max(0, (int) Math.floor(sy));
            int y1 = Math.min(side - 1, y0 + 1);
            float fy = Math.max(0f, sy - y0);

            for (int x = 0; x < IMG_SIZE; x++) {
                float sx = ((x + 0.5f) * side) / IMG_SIZE - 0.5f;
                int x0 = Math.max(0, (int) Math.floor(sx));
                int x1 = Math.min(side - 1, x0 + 1);
                float fx = Math.max(0f, sx - x0);

                int c00 = pixels[y0 * side + x0];
                int c10 = pixels[y0 * side + x1];
                int c01 = pixels[y1 * side + x0];
                int c11 = pixels[y1 * side + x1];

                float w00 = (1f - fx) * (1f - fy);
                float w10 = fx * (1f - fy);
                float w01 = (1f - fx) * fy;
                float w11 = fx * fy;

                float r = Color.red(c00) * w00 + Color.red(c10) * w10 + Color.red(c01) * w01 + Color.red(c11) * w11;
                float g = Color.green(c00) * w00 + Color.green(c10) * w10 + Color.green(c01) * w01 + Color.green(c11) * w11;
                float b = Color.blue(c00) * w00 + Color.blue(c10) * w10 + Color.blue(c01) * w01 + Color.blue(c11) * w11;

                int pIdx = y * IMG_SIZE + x;
                out[pIdx] = r / 127.5f - 1.0f;
                out[plane + pIdx] = g / 127.5f - 1.0f;
                out[2 * plane + pIdx] = b / 127.5f - 1.0f;
            }
        }
        return out;
    }

    /**
     * Exact match with `computeOcularBiomarkers` in `src/ml/image_utils.js`.
     */
    public static Biomarkers computeBiomarkers(float[] nchw) {
        int plane = IMG_SIZE * IMG_SIZE;
        double centerLumSum = 0, centerSatSum = 0;
        int centerCount = 0;
        double scleraRedSum = 0;
        int scleraCount = 0;
        double nasalSum = 0, tempSum = 0;
        int nasalCount = 0, tempCount = 0;

        double cx = IMG_SIZE / 2.0;
        double cy = IMG_SIZE / 2.0;

        for (int y = 0; y < IMG_SIZE; y++) {
            for (int x = 0; x < IMG_SIZE; x++) {
                int idx = y * IMG_SIZE + x;
                double r = (nchw[idx] + 1.0) * 0.5;
                double g = (nchw[plane + idx] + 1.0) * 0.5;
                double b = (nchw[2 * plane + idx] + 1.0) * 0.5;
                double dist = Math.hypot(x - cx, y - cy);

                if (dist <= 9.5) {
                    double lum = 0.299 * r + 0.587 * g + 0.114 * b;
                    double maxC = Math.max(r, Math.max(g, b));
                    double minC = Math.min(r, Math.min(g, b));
                    double sat = maxC > 1e-4 ? (maxC - minC) / maxC : 0.0;
                    centerLumSum += lum;
                    centerSatSum += sat;
                    centerCount++;
                }

                if (dist >= 16.0 && dist <= 28.0 && Math.abs(y - cy) <= 13.0) {
                    double rednessExcess = Math.max(0.0, r - 0.5 * (g + b));
                    scleraRedSum += rednessExcess;
                    scleraCount++;

                    double fleshScore = Math.max(0.0, r - b * 0.9) * (1.0 - Math.abs(g - 0.55));
                    if (x < cx - 8.0) {
                        nasalSum += fleshScore;
                        nasalCount++;
                    } else if (x > cx + 8.0) {
                        tempSum += fleshScore;
                        tempCount++;
                    }
                }
            }
        }

        double centralOpacityIndex = round1((centerLumSum / Math.max(1, centerCount)) * 100.0);
        double pupilClarityScore = round1(Math.max(0.0, 100.0 - centralOpacityIndex * 1.15));
        double scleralHyperemiaIndex = round1((scleraRedSum / Math.max(1, scleraCount)) * 250.0);
        double limbalAsymmetry = round1(
                Math.abs((nasalSum / Math.max(1, nasalCount)) - (tempSum / Math.max(1, tempCount))) * 200.0);
        double pupilSaturationPct = round1((centerSatSum / Math.max(1, centerCount)) * 100.0);

        return new Biomarkers(centralOpacityIndex, pupilClarityScore, scleralHyperemiaIndex,
                limbalAsymmetry, pupilSaturationPct);
    }

    private static double round1(double v) {
        return Math.round(v * 10.0) / 10.0;
    }
}
