package id.ac.tin7127.ocuscan;

import android.app.Activity;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Bundle;
import android.provider.MediaStore;
import android.text.InputType;
import android.text.TextUtils;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * OcuScan AI Native Android Mobile App.
 * Designed for 100% visual & functional parity with the Web Dashboard:
 *   - Tab 1: Skrining Mata (Live Camera w/ reticle, Gallery, System Camera, Previews, 12 Samples,
 *            Diagnosis Banner, 4-Class Probability Bar Chart, Biomarkers, Clinical Advice,
 *            FP32 vs FP16 vs INT8 Comparison)
 *   - Tab 2: Evaluasi & Benchmark (4 KPI Cards, Model Size Bar Chart, Metrics Table,
 *            4x4 Color-Coded Confusion Matrix, Dual-Line Accuracy Curve, Dual-Line Loss Curve,
 *            Cross-Platform Validation + Live Mobile vs Cloud API Parity Test)
 *   - Tab 3: Riwayat & Arsitektur (Cloud Wi-Fi Connection Settings, Combined Scan History Table,
 *            4-Platform Architecture Cards)
 */
public final class MainActivity extends Activity {

    private static final String PREFS_NAME = "ocuscan_prefs";
    private static final String KEY_CLOUD_URL = "cloud_url";
    private static final String DEFAULT_CLOUD_URL = "http://192.168.1.8:3000";

    private static final int REQ_LIVE_CAMERA = 101;
    private static final int REQ_PICK_IMAGE = 102;
    private static final int REQ_SYS_CAMERA = 103;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final Map<String, OcuScanOnnxEngine> engines = new HashMap<>();
    private final List<CloudApiClient.HistoryEntry> localHistory = new ArrayList<>();

    private boolean useCloudMode = false;
    private String selectedVariant = "int8";
    private float[] currentTensor = null;
    private int activeSampleIdx = -1;

    // Header & Nav
    private View statusDot;
    private TextView statusText;
    private Button navScanBtn, navEvalBtn, navHistoryBtn;
    private ScrollView mainScroll;
    private View panelScan, panelEval, panelHistory;

    // Tab 1 controls
    private Button btnModeOffline, btnModeCloud;
    private Button btnVarInt8, btnVarFp16, btnVarFp32;
    private Button btnCompareVariants;
    private ImageView imgPreviewOriginal, imgPreviewTensor;
    private final List<LinearLayout> sampleCards = new ArrayList<>();

    // Tab 1 result views
    private TextView latencyBadge;
    private View emptyResultView, resultContentView;
    private LinearLayout diagBanner;
    private TextView diagEngineTag, diagTitle, diagSeverity, diagConfidence;
    private TextView diagDescription, diagRecommendation;
    private ProbBarChartView probBarChart;
    private TextView bioOpacityVal, bioClarityVal, bioHyperemiaVal, bioLimbalVal;
    private LinearLayout compareBox, compareTableContainer;

    // Tab 2 benchmark views
    private TextView kpiAccVal, kpiAccSub, kpiCompVal, kpiCompSub;
    private TextView kpiLatVal, kpiLatSub, kpiParityVal, kpiParitySub;
    private CompressionBarChartView compressionChart;
    private LinearLayout modelTableContainer;
    private ConfusionMatrixView confusionMatrixView;
    private TrainingCurveChartView accuracyChartView, lossChartView;
    private LinearLayout crossPlatformSummary, parityLiveResultContainer;
    private TextView txtParityLiveStatus;

    // Tab 3 history & cloud sync views
    private EditText editCloudUrl;
    private TextView txtCloudConnStatus;
    private LinearLayout historyTableContainer;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        loadEvalAndTrainingCharts();
        initOfflineEngines();
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        executor.shutdownNow();
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#07111C"));

        // ---- STICKY TOP HEADER ----
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setBackgroundColor(Color.parseColor("#0A1626"));
        header.setPadding(dp(14), dp(12), dp(14), dp(12));

        BrandLogoView logo = new BrandLogoView(this);
        LinearLayout.LayoutParams logoLp = new LinearLayout.LayoutParams(dp(38), dp(38));
        logoLp.rightMargin = dp(10);
        header.addView(logo, logoLp);

        LinearLayout brandText = new LinearLayout(this);
        brandText.setOrientation(LinearLayout.VERTICAL);
        brandText.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        TextView appTitle = new TextView(this);
        appTitle.setText("OcuScan AI");
        appTitle.setTextColor(Color.WHITE);
        appTitle.setTextSize(16.5f);
        appTitle.setTypeface(Typeface.DEFAULT_BOLD);
        brandText.addView(appTitle);

        TextView appSub = new TextView(this);
        appSub.setText("Smart Healthcare • ONNX Multi-Platform");
        appSub.setTextColor(Color.parseColor("#94A3B8"));
        appSub.setTextSize(10.5f);
        appSub.setSingleLine(true);
        appSub.setEllipsize(TextUtils.TruncateAt.END);
        brandText.addView(appSub);
        header.addView(brandText);

        // Status pill
        LinearLayout statusPill = new LinearLayout(this);
        statusPill.setOrientation(LinearLayout.HORIZONTAL);
        statusPill.setGravity(Gravity.CENTER_VERTICAL);
        statusPill.setBackgroundResource(R.drawable.bg_elevated);
        statusPill.setPadding(dp(10), dp(6), dp(10), dp(6));

        statusDot = new View(this);
        GradientDrawable dotBg = new GradientDrawable();
        dotBg.setShape(GradientDrawable.OVAL);
        dotBg.setColor(Color.parseColor("#F59E0B"));
        statusDot.setBackground(dotBg);
        LinearLayout.LayoutParams dotLp = new LinearLayout.LayoutParams(dp(8), dp(8));
        dotLp.rightMargin = dp(6);
        statusPill.addView(statusDot, dotLp);

        statusText = new TextView(this);
        statusText.setText("Memuat ONNX...");
        statusText.setTextColor(Color.parseColor("#E2E8F0"));
        statusText.setTextSize(10.5f);
        statusText.setTypeface(Typeface.DEFAULT_BOLD);
        statusPill.addView(statusText);
        header.addView(statusPill);
        root.addView(header);

        // Header bottom hairline
        View hLine = new View(this);
        hLine.setBackgroundColor(Color.parseColor("#2938BDF8"));
        root.addView(hLine, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        // ---- MAIN SCROLLABLE CONTENT ----
        mainScroll = new ScrollView(this);
        mainScroll.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));
        FrameLayout panelHost = new FrameLayout(this);
        panelHost.setPadding(dp(12), dp(12), dp(12), dp(20));
        mainScroll.addView(panelHost);

        panelScan = buildScanPanel();
        panelEval = buildEvalPanel();
        panelHistory = buildHistoryPanel();
        panelEval.setVisibility(View.GONE);
        panelHistory.setVisibility(View.GONE);

        panelHost.addView(panelScan);
        panelHost.addView(panelEval);
        panelHost.addView(panelHistory);
        root.addView(mainScroll);

        // ---- BOTTOM NAVIGATION BAR (matches Web mobile view) ----
        View navTopLine = new View(this);
        navTopLine.setBackgroundColor(Color.parseColor("#2938BDF8"));
        root.addView(navTopLine, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));

        LinearLayout bottomNav = new LinearLayout(this);
        bottomNav.setOrientation(LinearLayout.HORIZONTAL);
        bottomNav.setBackgroundColor(Color.parseColor("#0A1626"));
        bottomNav.setPadding(dp(8), dp(6), dp(8), dp(8));

        navScanBtn = createBottomNavBtn("Skrining");
        navEvalBtn = createBottomNavBtn("Evaluasi");
        navHistoryBtn = createBottomNavBtn("Riwayat");

        LinearLayout.LayoutParams np = new LinearLayout.LayoutParams(0, dp(42), 1f);
        np.setMargins(dp(3), 0, dp(3), 0);
        bottomNav.addView(navScanBtn, np);
        bottomNav.addView(navEvalBtn, np);
        bottomNav.addView(navHistoryBtn, np);

        navScanBtn.setOnClickListener(v -> switchTab(0));
        navEvalBtn.setOnClickListener(v -> switchTab(1));
        navHistoryBtn.setOnClickListener(v -> switchTab(2));

        root.addView(bottomNav);
        setContentView(root);
        switchTab(0);
    }

    // ==================== TAB 1: SKRINING MATA ====================

    private View buildScanPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        // Control Strip Card
        LinearLayout ctrl = makeCard();
        ctrl.addView(makeMiniLabel("MODE INFERENSI"));
        LinearLayout modeRow = new LinearLayout(this);
        modeRow.setOrientation(LinearLayout.HORIZONTAL);
        modeRow.setPadding(0, dp(4), 0, dp(10));
        btnModeOffline = makeSegmentBtn("Mobile Offline (ONNX)");
        btnModeCloud = makeSegmentBtn("Cloud REST API");
        LinearLayout.LayoutParams mp = new LinearLayout.LayoutParams(0, dp(38), 1f);
        mp.rightMargin = dp(6);
        modeRow.addView(btnModeOffline, mp);
        LinearLayout.LayoutParams mp2 = new LinearLayout.LayoutParams(0, dp(38), 1f);
        mp2.leftMargin = dp(6);
        modeRow.addView(btnModeCloud, mp2);
        btnModeOffline.setOnClickListener(v -> {
            useCloudMode = false;
            styleControls();
            if (currentTensor != null) runInference(true);
        });
        btnModeCloud.setOnClickListener(v -> {
            useCloudMode = true;
            styleControls();
            if (currentTensor != null) runInference(true);
        });
        ctrl.addView(modeRow);

        ctrl.addView(makeMiniLabel("VARIAN MODEL ONNX"));
        LinearLayout varRow = new LinearLayout(this);
        varRow.setOrientation(LinearLayout.HORIZONTAL);
        varRow.setPadding(0, dp(4), 0, dp(10));
        btnVarInt8 = makeSegmentBtn("INT8 (-72%)");
        btnVarFp16 = makeSegmentBtn("FP16 (-49%)");
        btnVarFp32 = makeSegmentBtn("FP32 (Base)");
        LinearLayout.LayoutParams vp = new LinearLayout.LayoutParams(0, dp(36), 1f);
        vp.setMargins(dp(2), 0, dp(2), 0);
        varRow.addView(btnVarInt8, vp);
        varRow.addView(btnVarFp16, vp);
        varRow.addView(btnVarFp32, vp);
        btnVarInt8.setOnClickListener(v -> selectVariant("int8"));
        btnVarFp16.setOnClickListener(v -> selectVariant("fp16"));
        btnVarFp32.setOnClickListener(v -> selectVariant("fp32"));
        ctrl.addView(varRow);

        btnCompareVariants = new Button(this);
        btnCompareVariants.setText("Bandingkan FP32 vs FP16 vs INT8");
        btnCompareVariants.setAllCaps(false);
        btnCompareVariants.setTextColor(Color.parseColor("#7DD3FC"));
        btnCompareVariants.setTextSize(13f);
        btnCompareVariants.setTypeface(Typeface.DEFAULT_BOLD);
        btnCompareVariants.setBackgroundResource(R.drawable.bg_btn_secondary);
        btnCompareVariants.setEnabled(false);
        btnCompareVariants.setOnClickListener(v -> runVariantComparison());
        ctrl.addView(btnCompareVariants, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(42)));
        col.addView(ctrl);

        styleControls();

        // Card 1: Akuisisi Citra
        LinearLayout inputCard = makeCard();
        inputCard.addView(makeCardHeader("1. Akuisisi Citra Anterior Mata", "64×64 RGB", false));

        // Dashed Upload Box
        LinearLayout uploadBox = new LinearLayout(this);
        uploadBox.setOrientation(LinearLayout.VERTICAL);
        uploadBox.setGravity(Gravity.CENTER_HORIZONTAL);
        uploadBox.setPadding(dp(12), dp(14), dp(12), dp(14));
        GradientDrawable dashed = new GradientDrawable();
        dashed.setColor(Color.parseColor("#0A0EA5E9"));
        dashed.setCornerRadius(dp(12));
        dashed.setStroke(dp(2), Color.parseColor("#5938BDF8"), dp(6), dp(5));
        uploadBox.setBackground(dashed);

        TextView upTitle = new TextView(this);
        upTitle.setText("Ambil Foto Mata atau Pilih dari Galeri");
        upTitle.setTextColor(Color.WHITE);
        upTitle.setTextSize(13.5f);
        upTitle.setTypeface(Typeface.DEFAULT_BOLD);
        upTitle.setGravity(Gravity.CENTER);
        uploadBox.addView(upTitle);

        TextView upSub = new TextView(this);
        upSub.setText("Gunakan Kamera Live dengan retikel pupil atau unggah gambar mata");
        upSub.setTextColor(Color.parseColor("#94A3B8"));
        upSub.setTextSize(11.5f);
        upSub.setGravity(Gravity.CENTER);
        upSub.setPadding(0, dp(3), 0, dp(10));
        uploadBox.addView(upSub);

        LinearLayout camBtnRow = new LinearLayout(this);
        camBtnRow.setOrientation(LinearLayout.HORIZONTAL);
        Button btnLiveCam = new Button(this);
        btnLiveCam.setText("Buka Kamera Live");
        btnLiveCam.setAllCaps(false);
        btnLiveCam.setTextColor(Color.parseColor("#031524"));
        btnLiveCam.setTextSize(12.5f);
        btnLiveCam.setTypeface(Typeface.DEFAULT_BOLD);
        btnLiveCam.setBackgroundResource(R.drawable.bg_btn_primary);
        btnLiveCam.setOnClickListener(v -> startActivityForResult(
                new Intent(this, LiveCameraActivity.class), REQ_LIVE_CAMERA));
        LinearLayout.LayoutParams cbp1 = new LinearLayout.LayoutParams(0, dp(42), 1f);
        cbp1.rightMargin = dp(5);
        camBtnRow.addView(btnLiveCam, cbp1);

        Button btnPick = new Button(this);
        btnPick.setText("Pilih Foto / Galeri");
        btnPick.setAllCaps(false);
        btnPick.setTextColor(Color.parseColor("#E2E8F0"));
        btnPick.setTextSize(12.5f);
        btnPick.setTypeface(Typeface.DEFAULT_BOLD);
        btnPick.setBackgroundResource(R.drawable.bg_btn_outline);
        btnPick.setOnClickListener(v -> {
            Intent intent = new Intent(Intent.ACTION_GET_CONTENT);
            intent.setType("image/*");
            startActivityForResult(Intent.createChooser(intent, "Pilih Foto Mata"), REQ_PICK_IMAGE);
        });
        LinearLayout.LayoutParams cbp2 = new LinearLayout.LayoutParams(0, dp(42), 1f);
        cbp2.leftMargin = dp(5);
        camBtnRow.addView(btnPick, cbp2);
        uploadBox.addView(camBtnRow, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT));

        Button btnSysCam = new Button(this);
        btnSysCam.setText("Kamera Bawaan HP (Alternatif)");
        btnSysCam.setAllCaps(false);
        btnSysCam.setTextColor(Color.parseColor("#94A3B8"));
        btnSysCam.setTextSize(11.5f);
        btnSysCam.setBackgroundColor(Color.TRANSPARENT);
        btnSysCam.setOnClickListener(v -> {
            try {
                startActivityForResult(new Intent(MediaStore.ACTION_IMAGE_CAPTURE), REQ_SYS_CAMERA);
            } catch (Exception e) {
                Toast.makeText(this, "Kamera bawaan tidak tersedia: " + e.getMessage(), Toast.LENGTH_SHORT).show();
            }
        });
        uploadBox.addView(btnSysCam, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.WRAP_CONTENT, dp(34)));

        inputCard.addView(uploadBox);

        // Preview Row (Citra Input Asli & Tensor CNN 64x64)
        LinearLayout previewRow = new LinearLayout(this);
        previewRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams prp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        prp.topMargin = dp(12);
        previewRow.setLayoutParams(prp);

        LinearLayout pBox1 = makePreviewBox("Citra Input Asli");
        imgPreviewOriginal = new ImageView(this);
        imgPreviewOriginal.setScaleType(ImageView.ScaleType.CENTER_CROP);
        imgPreviewOriginal.setBackgroundColor(Color.parseColor("#050A12"));
        pBox1.addView(imgPreviewOriginal, new LinearLayout.LayoutParams(dp(116), dp(116)));
        LinearLayout.LayoutParams p1lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        p1lp.rightMargin = dp(6);
        previewRow.addView(pBox1, p1lp);

        LinearLayout pBox2 = makePreviewBox("Tensor CNN (64×64)");
        imgPreviewTensor = new ImageView(this);
        imgPreviewTensor.setScaleType(ImageView.ScaleType.FIT_XY);
        imgPreviewTensor.setBackgroundColor(Color.parseColor("#050A12"));
        pBox2.addView(imgPreviewTensor, new LinearLayout.LayoutParams(dp(116), dp(116)));
        LinearLayout.LayoutParams p2lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        p2lp.leftMargin = dp(6);
        previewRow.addView(pBox2, p2lp);
        inputCard.addView(previewRow);

        // Sample Gallery (4x3 grid matching Web)
        LinearLayout sampleHeader = new LinearLayout(this);
        sampleHeader.setOrientation(LinearLayout.HORIZONTAL);
        sampleHeader.setGravity(Gravity.CENTER_VERTICAL);
        sampleHeader.setPadding(0, dp(14), 0, dp(6));
        TextView shTitle = new TextView(this);
        shTitle.setText("Galeri Sampel Uji Klinis (12 Citra)");
        shTitle.setTextColor(Color.WHITE);
        shTitle.setTextSize(13f);
        shTitle.setTypeface(Typeface.DEFAULT_BOLD);
        shTitle.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        sampleHeader.addView(shTitle);
        TextView shSub = new TextView(this);
        shSub.setText("Klik utk skrining");
        shSub.setTextColor(Color.parseColor("#94A3B8"));
        shSub.setTextSize(10.5f);
        sampleHeader.addView(shSub);
        inputCard.addView(sampleHeader);

        buildSampleGallery(inputCard);
        col.addView(inputCard);

        // Card 2: Hasil Analisis Diagnostik AI
        LinearLayout resultCard = makeCard();
        LinearLayout rHead = makeCardHeader("2. Hasil Analisis Diagnostik AI", "Menunggu Citra", true);
        latencyBadge = (TextView) rHead.getChildAt(1);
        resultCard.addView(rHead);

        TextView emptyTv = new TextView(this);
        emptyTv.setText("Pilih sampel citra mata di atas, unggah foto, atau gunakan Kamera Live untuk melihat hasil klasifikasi CNN terkompresi.");
        emptyTv.setTextColor(Color.parseColor("#94A3B8"));
        emptyTv.setTextSize(12.5f);
        emptyTv.setGravity(Gravity.CENTER);
        emptyTv.setPadding(dp(14), dp(22), dp(14), dp(22));
        GradientDrawable emptyBg = new GradientDrawable();
        emptyBg.setCornerRadius(dp(12));
        emptyBg.setStroke(dp(1), Color.parseColor("#3338BDF8"), dp(5), dp(4));
        emptyTv.setBackground(emptyBg);
        emptyResultView = emptyTv;
        resultCard.addView(emptyResultView);

        LinearLayout rc = new LinearLayout(this);
        rc.setOrientation(LinearLayout.VERTICAL);
        rc.setVisibility(View.GONE);
        resultContentView = rc;

        // Diagnosis Banner
        diagBanner = new LinearLayout(this);
        diagBanner.setOrientation(LinearLayout.HORIZONTAL);
        diagBanner.setGravity(Gravity.CENTER_VERTICAL);
        diagBanner.setPadding(dp(12), dp(12), dp(12), dp(12));
        LinearLayout.LayoutParams dbp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        dbp.bottomMargin = dp(10);
        diagBanner.setLayoutParams(dbp);

        LinearLayout diagLeft = new LinearLayout(this);
        diagLeft.setOrientation(LinearLayout.VERTICAL);
        diagLeft.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        diagEngineTag = new TextView(this);
        diagEngineTag.setTextColor(Color.parseColor("#2DD4BF"));
        diagEngineTag.setTextSize(10f);
        diagEngineTag.setTypeface(Typeface.DEFAULT_BOLD);
        diagLeft.addView(diagEngineTag);
        diagTitle = new TextView(this);
        diagTitle.setTextColor(Color.WHITE);
        diagTitle.setTextSize(15.5f);
        diagTitle.setTypeface(Typeface.DEFAULT_BOLD);
        diagTitle.setPadding(0, dp(2), dp(8), dp(2));
        diagLeft.addView(diagTitle);
        diagSeverity = new TextView(this);
        diagSeverity.setTextColor(Color.parseColor("#CBD5E1"));
        diagSeverity.setTextSize(11.5f);
        diagLeft.addView(diagSeverity);
        diagBanner.addView(diagLeft);

        LinearLayout confBox = new LinearLayout(this);
        confBox.setOrientation(LinearLayout.VERTICAL);
        confBox.setGravity(Gravity.CENTER);
        confBox.setPadding(dp(10), dp(8), dp(10), dp(8));
        GradientDrawable cbBg = new GradientDrawable();
        cbBg.setColor(Color.parseColor("#BF07111C"));
        cbBg.setCornerRadius(dp(12));
        cbBg.setStroke(dp(1), Color.parseColor("#3338BDF8"));
        confBox.setBackground(cbBg);
        diagConfidence = new TextView(this);
        diagConfidence.setTextColor(Color.parseColor("#2DD4BF"));
        diagConfidence.setTextSize(17.5f);
        diagConfidence.setTypeface(Typeface.DEFAULT_BOLD);
        confBox.addView(diagConfidence);
        TextView confLbl = new TextView(this);
        confLbl.setText("Confidence");
        confLbl.setTextColor(Color.parseColor("#94A3B8"));
        confLbl.setTextSize(9.5f);
        confBox.addView(confLbl);
        diagBanner.addView(confBox, new LinearLayout.LayoutParams(dp(86), ViewGroup.LayoutParams.WRAP_CONTENT));
        rc.addView(diagBanner);

        diagDescription = new TextView(this);
        diagDescription.setTextColor(Color.parseColor("#E2E8F0"));
        diagDescription.setTextSize(12.5f);
        diagDescription.setPadding(0, 0, 0, dp(12));
        rc.addView(diagDescription);

        // Probability Bar Chart
        rc.addView(makeSectionCaps("DISTRIBUSI PROBABILITAS 4 KELAS"));
        probBarChart = new ProbBarChartView(this);
        LinearLayout.LayoutParams pbLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        pbLp.bottomMargin = dp(10);
        rc.addView(probBarChart, pbLp);

        // Biomarkers 2x2 Grid
        rc.addView(makeSectionCaps("INDIKATOR BIOMARKER VISUAL CITRA"));
        LinearLayout bRow1 = new LinearLayout(this);
        bRow1.setOrientation(LinearLayout.HORIZONTAL);
        bioOpacityVal = addBiomarkerCard(bRow1, "Opasitas Sentral Pupil", true);
        bioClarityVal = addBiomarkerCard(bRow1, "Kejernihan Lensa", false);
        rc.addView(bRow1);

        LinearLayout bRow2 = new LinearLayout(this);
        bRow2.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams br2 = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        br2.topMargin = dp(6);
        br2.bottomMargin = dp(12);
        bRow2.setLayoutParams(br2);
        bioHyperemiaVal = addBiomarkerCard(bRow2, "Indeks Hiperemia Sklera", true);
        bioLimbalVal = addBiomarkerCard(bRow2, "Asimetri Limbus", false);
        rc.addView(bRow2);

        // Recommendation Box
        LinearLayout recBox = new LinearLayout(this);
        recBox.setOrientation(LinearLayout.VERTICAL);
        recBox.setPadding(dp(12), dp(10), dp(12), dp(10));
        GradientDrawable recBg = new GradientDrawable();
        recBg.setColor(Color.parseColor("#1410B981"));
        recBg.setCornerRadius(dp(10));
        recBg.setStroke(dp(1), Color.parseColor("#4010B981"));
        recBox.setBackground(recBg);
        recBox.addView(makeSectionCaps("REKOMENDASI TINDAK LANJUT KLINIS"));
        diagRecommendation = new TextView(this);
        diagRecommendation.setTextColor(Color.parseColor("#E2E8F0"));
        diagRecommendation.setTextSize(12.2f);
        diagRecommendation.setPadding(0, 0, 0, dp(6));
        recBox.addView(diagRecommendation);
        TextView disc = new TextView(this);
        disc.setText("Catatan: Hasil ini merupakan skrining awal berbasis AI (Decision Support) dan tidak menggantikan pemeriksaan dokter spesialis mata.");
        disc.setTextColor(Color.parseColor("#94A3B8"));
        disc.setTextSize(10.5f);
        recBox.addView(disc);
        rc.addView(recBox);

        // Compare Box
        compareBox = new LinearLayout(this);
        compareBox.setOrientation(LinearLayout.VERTICAL);
        compareBox.setBackgroundResource(R.drawable.bg_elevated);
        compareBox.setPadding(dp(11), dp(10), dp(11), dp(10));
        LinearLayout.LayoutParams cmpLp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cmpLp.topMargin = dp(12);
        compareBox.setLayoutParams(cmpLp);
        compareBox.setVisibility(View.GONE);
        compareBox.addView(makeSectionCaps("KOMPARASI FP32 vs FP16 vs INT8"));
        compareTableContainer = new LinearLayout(this);
        compareTableContainer.setOrientation(LinearLayout.VERTICAL);
        compareBox.addView(compareTableContainer);
        rc.addView(compareBox);

        resultCard.addView(resultContentView);
        col.addView(resultCard);

        return col;
    }

    private void buildSampleGallery(LinearLayout parent) {
        sampleCards.clear();
        int cols = 3;
        int total = OcuScanMeta.SAMPLES.length;
        for (int r = 0; r < (total + cols - 1) / cols; r++) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams rlp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rlp.bottomMargin = dp(6);
            row.setLayoutParams(rlp);

            for (int c = 0; c < cols; c++) {
                int idx = r * cols + c;
                if (idx >= total) {
                    View spacer = new View(this);
                    row.addView(spacer, new LinearLayout.LayoutParams(0, 1, 1f));
                    continue;
                }
                OcuScanMeta.SampleItem item = OcuScanMeta.SAMPLES[idx];
                LinearLayout card = new LinearLayout(this);
                card.setOrientation(LinearLayout.VERTICAL);
                card.setGravity(Gravity.CENTER_HORIZONTAL);
                card.setPadding(dp(5), dp(5), dp(5), dp(5));
                styleSampleCard(card, false);

                ImageView iv = new ImageView(this);
                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                try (InputStream is = getAssets().open("samples/" + item.filename)) {
                    Bitmap bmp = BitmapFactory.decodeStream(is);
                    iv.setImageBitmap(bmp);
                } catch (Exception ignored) {}
                card.addView(iv, new LinearLayout.LayoutParams(
                        ViewGroup.LayoutParams.MATCH_PARENT, dp(74)));

                TextView lbl = new TextView(this);
                lbl.setText(item.displayLabel);
                lbl.setTextColor(Color.parseColor("#E2E8F0"));
                lbl.setTextSize(10.5f);
                lbl.setTypeface(Typeface.DEFAULT_BOLD);
                lbl.setSingleLine(true);
                lbl.setEllipsize(TextUtils.TruncateAt.END);
                lbl.setPadding(0, dp(3), 0, 0);
                card.addView(lbl);

                final int picked = idx;
                card.setOnClickListener(v -> loadSampleAndAnalyze(picked));

                LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                clp.setMargins(dp(2), 0, dp(2), 0);
                row.addView(card, clp);
                sampleCards.add(card);
            }
            parent.addView(row);
        }
    }

    private void styleSampleCard(LinearLayout card, boolean active) {
        GradientDrawable bg = new GradientDrawable();
        bg.setColor(Color.parseColor("#14263E"));
        bg.setCornerRadius(dp(9));
        if (active) {
            bg.setStroke(dp(2), Color.parseColor("#2DD4BF"));
        } else {
            bg.setStroke(dp(1), Color.parseColor("#2938BDF8"));
        }
        card.setBackground(bg);
    }

    // ==================== TAB 2: EVALUASI & BENCHMARK ====================

    private View buildEvalPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        // 2x2 KPI Cards
        LinearLayout kRow1 = new LinearLayout(this);
        kRow1.setOrientation(LinearLayout.HORIZONTAL);
        TextView[] k1 = addKpiCard(kRow1, "Akurasi Test Set (INT8)", true);
        TextView[] k2 = addKpiCard(kRow1, "Rasio Kompresi INT8", false);
        kpiAccVal = k1[0]; kpiAccSub = k1[1];
        kpiCompVal = k2[0]; kpiCompSub = k2[1];
        col.addView(kRow1);

        LinearLayout kRow2 = new LinearLayout(this);
        kRow2.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams kr2 = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        kr2.topMargin = dp(8);
        kr2.bottomMargin = dp(12);
        kRow2.setLayoutParams(kr2);
        TextView[] k3 = addKpiCard(kRow2, "Latensi Mean INT8", true);
        TextView[] k4 = addKpiCard(kRow2, "Konsistensi FP32 ↔ INT8", false);
        kpiLatVal = k3[0]; kpiLatSub = k3[1];
        kpiParityVal = k4[0]; kpiParitySub = k4[1];
        col.addView(kRow2);

        // Model Compression Bar Chart + Table
        LinearLayout modelCard = makeCard();
        modelCard.addView(makeCardHeader("Performa & Kompresi Model ONNX", "180 Citra", false));
        compressionChart = new CompressionBarChartView(this);
        LinearLayout compWrap = new LinearLayout(this);
        compWrap.setOrientation(LinearLayout.VERTICAL);
        compWrap.setBackgroundResource(R.drawable.bg_elevated);
        compWrap.setPadding(dp(10), dp(10), dp(10), dp(10));
        LinearLayout.LayoutParams cwl = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        cwl.bottomMargin = dp(10);
        compWrap.addView(compressionChart);
        modelCard.addView(compWrap, cwl);

        modelTableContainer = new LinearLayout(this);
        modelTableContainer.setOrientation(LinearLayout.VERTICAL);
        modelCard.addView(modelTableContainer);
        col.addView(modelCard);

        // Confusion Matrix 4x4
        LinearLayout cmCard = makeCard();
        cmCard.addView(makeCardHeader("Confusion Matrix (Model INT8)", "4 Kelas", true));
        confusionMatrixView = new ConfusionMatrixView(this);
        cmCard.addView(confusionMatrixView);
        col.addView(cmCard);

        // Accuracy Curve Chart
        LinearLayout accCard = makeCard();
        accCard.addView(makeCardHeader("Kurva Accuracy (Train vs Validation)", "18 Epoch", false));
        accuracyChartView = new TrainingCurveChartView(this);
        accCard.addView(accuracyChartView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(210)));
        col.addView(accCard);

        // Loss Curve Chart
        LinearLayout lossCard = makeCard();
        lossCard.addView(makeCardHeader("Kurva Loss (Train vs Validation)", "Cross-Entropy", false));
        lossChartView = new TrainingCurveChartView(this);
        lossCard.addView(lossChartView, new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(210)));
        col.addView(lossCard);

        // Cross-Platform Validation + Live Mobile vs Cloud Test
        LinearLayout cpCard = makeCard();
        cpCard.addView(makeCardHeader("Validasi Konsistensi Lintas Platform", "Live Test", true));
        crossPlatformSummary = new LinearLayout(this);
        crossPlatformSummary.setOrientation(LinearLayout.VERTICAL);
        cpCard.addView(crossPlatformSummary);

        Button btnRunParity = new Button(this);
        btnRunParity.setText("Uji Konsistensi Mobile vs Cloud API (4 Kelas)");
        btnRunParity.setAllCaps(false);
        btnRunParity.setTextColor(Color.parseColor("#031524"));
        btnRunParity.setTextSize(12.5f);
        btnRunParity.setTypeface(Typeface.DEFAULT_BOLD);
        btnRunParity.setBackgroundResource(R.drawable.bg_btn_primary);
        LinearLayout.LayoutParams rpl = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(42));
        rpl.topMargin = dp(10);
        btnRunParity.setOnClickListener(v -> runLiveParityCheck());
        cpCard.addView(btnRunParity, rpl);

        txtParityLiveStatus = new TextView(this);
        txtParityLiveStatus.setTextColor(Color.parseColor("#94A3B8"));
        txtParityLiveStatus.setTextSize(11.5f);
        txtParityLiveStatus.setPadding(0, dp(8), 0, dp(4));
        cpCard.addView(txtParityLiveStatus);

        parityLiveResultContainer = new LinearLayout(this);
        parityLiveResultContainer.setOrientation(LinearLayout.VERTICAL);
        cpCard.addView(parityLiveResultContainer);

        col.addView(cpCard);
        return col;
    }

    // ==================== TAB 3: RIWAYAT & ARSITEKTUR ====================

    private View buildHistoryPanel() {
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);

        // Cloud Sync Connection Card
        LinearLayout connCard = makeCard();
        connCard.addView(makeCardHeader("Koneksi Cloud API Laptop (Wi-Fi)", "LAN Sync", true));
        TextView cDesc = new TextView(this);
        cDesc.setText("Masukkan alamat IP Wi-Fi laptop dari terminal server OcuScan AI (pastikan HP & laptop terhubung ke Wi-Fi yang sama).");
        cDesc.setTextColor(Color.parseColor("#94A3B8"));
        cDesc.setTextSize(11.8f);
        cDesc.setPadding(0, 0, 0, dp(8));
        connCard.addView(cDesc);

        SharedPreferences prefs = getSharedPreferences(PREFS_NAME, MODE_PRIVATE);
        String savedUrl = prefs.getString(KEY_CLOUD_URL, DEFAULT_CLOUD_URL);
        editCloudUrl = new EditText(this);
        editCloudUrl.setText(savedUrl);
        editCloudUrl.setInputType(InputType.TYPE_TEXT_VARIATION_URI);
        editCloudUrl.setTextColor(Color.WHITE);
        editCloudUrl.setTextSize(13.5f);
        editCloudUrl.setBackgroundResource(R.drawable.bg_field);
        editCloudUrl.setPadding(dp(12), dp(10), dp(12), dp(10));
        connCard.addView(editCloudUrl);

        Button btnCheckConn = new Button(this);
        btnCheckConn.setText("Simpan & Cek Koneksi Server");
        btnCheckConn.setAllCaps(false);
        btnCheckConn.setTextColor(Color.parseColor("#031524"));
        btnCheckConn.setTextSize(12.5f);
        btnCheckConn.setTypeface(Typeface.DEFAULT_BOLD);
        btnCheckConn.setBackgroundResource(R.drawable.bg_btn_primary);
        LinearLayout.LayoutParams cbl = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(42));
        cbl.topMargin = dp(8);
        btnCheckConn.setOnClickListener(v -> {
            String clean = CloudApiClient.normalizeBaseUrl(editCloudUrl.getText().toString());
            editCloudUrl.setText(clean);
            getSharedPreferences(PREFS_NAME, MODE_PRIVATE).edit().putString(KEY_CLOUD_URL, clean).apply();
            checkCloudConnection(clean);
        });
        connCard.addView(btnCheckConn, cbl);

        txtCloudConnStatus = new TextView(this);
        txtCloudConnStatus.setText("Status: Belum diuji (Mode Offline tetap siap)");
        txtCloudConnStatus.setTextColor(Color.parseColor("#94A3B8"));
        txtCloudConnStatus.setTextSize(11.5f);
        txtCloudConnStatus.setPadding(0, dp(8), 0, 0);
        connCard.addView(txtCloudConnStatus);
        col.addView(connCard);

        // History Card
        LinearLayout histCard = makeCard();
        LinearLayout hHead = makeCardHeader("Riwayat Pemindaian Terkini", "Sinkron", false);
        histCard.addView(hHead);
        LinearLayout hActions = new LinearLayout(this);
        hActions.setOrientation(LinearLayout.HORIZONTAL);
        hActions.setPadding(0, 0, 0, dp(8));
        Button btnRefresh = new Button(this);
        btnRefresh.setText("Muat Ulang Riwayat");
        btnRefresh.setAllCaps(false);
        btnRefresh.setTextColor(Color.parseColor("#7DD3FC"));
        btnRefresh.setTextSize(12f);
        btnRefresh.setBackgroundResource(R.drawable.bg_btn_secondary);
        btnRefresh.setOnClickListener(v -> refreshHistory());
        LinearLayout.LayoutParams rbl = new LinearLayout.LayoutParams(0, dp(36), 1f);
        rbl.rightMargin = dp(5);
        hActions.addView(btnRefresh, rbl);

        Button btnClear = new Button(this);
        btnClear.setText("Hapus Lokal");
        btnClear.setAllCaps(false);
        btnClear.setTextColor(Color.parseColor("#E2E8F0"));
        btnClear.setTextSize(12f);
        btnClear.setBackgroundResource(R.drawable.bg_btn_outline);
        btnClear.setOnClickListener(v -> {
            localHistory.clear();
            refreshHistory();
        });
        LinearLayout.LayoutParams cbl2 = new LinearLayout.LayoutParams(0, dp(36), 1f);
        cbl2.leftMargin = dp(5);
        hActions.addView(btnClear, cbl2);
        histCard.addView(hActions);

        historyTableContainer = new LinearLayout(this);
        historyTableContainer.setOrientation(LinearLayout.VERTICAL);
        histCard.addView(historyTableContainer);
        col.addView(histCard);

        // Architecture Card (exact match to Web Tab 3)
        LinearLayout archCard = makeCard();
        archCard.addView(makeCardHeader("Arsitektur Multi-Platform OcuScan AI", "4 Platform", false));
        addArchItem(archCard, "1. Model CNN & Optimasi ONNX",
                "4-Layer Conv2D (3→16→24→32→48) + GlobalAveragePool + Dense (26.020 parameter). Dilatih dengan augmentasi, L2, dropout & cosine annealing, dikompresi via Pruning 35% + kuantisasi FP16 dan Per-Channel INT8 (DequantizeLinear).");
        addArchItem(archCard, "2. Native Android Mobile App (OcuScanAI.apk)",
                "Tampilan, grafik & alur diagnostik selaras 100% dengan Web: Kamera Live dengan retikel pupil, galeri 12 sampel uji, engine ONNX Java murni (FP32/FP16/INT8), Confusion Matrix 4×4, kurva Accuracy & Loss, dan Cloud API Sync.");
        addArchItem(archCard, "3. Web Dashboard & PWA (Edge WASM)",
                "Antarmuka web responsif yang mengeksekusi model ocuscan_cnn_int8.onnx langsung di browser melalui onnxruntime-web secara lokal & privacy-preserving.");
        addArchItem(archCard, "4. Cloud REST API & Desktop Clinical CLI",
                "Server Express (onnxruntime-node) pada /api/predict & /api/compare, serta aplikasi terminal CLI untuk pemindaian batch & audit paritas lintas platform.");
        col.addView(archCard);

        return col;
    }

    // ==================== LOGIC & INFERENCE ====================

    private void initOfflineEngines() {
        executor.execute(() -> {
            try {
                String[] vars = {"int8", "fp16", "fp32"};
                for (String v : vars) {
                    try (InputStream is = getAssets().open("ocuscan_cnn_" + v + ".onnx")) {
                        engines.put(v, new OcuScanOnnxEngine(is, v));
                    }
                }
                runOnUiThread(() -> {
                    setStatusBadge("Mobile ONNX Siap", "#10B981");
                    // Auto-run first Cataract sample just like the Web Dashboard
                    loadSampleAndAnalyze(3);
                });
            } catch (Exception e) {
                runOnUiThread(() -> setStatusBadge("Gagal Muat Model", "#EF4444"));
            }
        });
    }

    private void setStatusBadge(String text, String dotColorHex) {
        statusText.setText(text);
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(Color.parseColor(dotColorHex));
        statusDot.setBackground(d);
    }

    private void switchTab(int idx) {
        panelScan.setVisibility(idx == 0 ? View.VISIBLE : View.GONE);
        panelEval.setVisibility(idx == 1 ? View.VISIBLE : View.GONE);
        panelHistory.setVisibility(idx == 2 ? View.VISIBLE : View.GONE);

        styleBottomNavBtn(navScanBtn, idx == 0);
        styleBottomNavBtn(navEvalBtn, idx == 1);
        styleBottomNavBtn(navHistoryBtn, idx == 2);

        mainScroll.scrollTo(0, 0);
        if (idx == 2) refreshHistory();
    }

    private void selectVariant(String v) {
        selectedVariant = v;
        styleControls();
        if (currentTensor != null) runInference(true);
    }

    private void styleControls() {
        styleSegmentBtn(btnModeOffline, !useCloudMode);
        styleSegmentBtn(btnModeCloud, useCloudMode);
        styleSegmentBtn(btnVarInt8, "int8".equals(selectedVariant));
        styleSegmentBtn(btnVarFp16, "fp16".equals(selectedVariant));
        styleSegmentBtn(btnVarFp32, "fp32".equals(selectedVariant));
    }

    private void loadSampleAndAnalyze(int idx) {
        if (idx < 0 || idx >= OcuScanMeta.SAMPLES.length) return;
        activeSampleIdx = idx;
        for (int i = 0; i < sampleCards.size(); i++) {
            styleSampleCard(sampleCards.get(i), i == idx);
        }
        OcuScanMeta.SampleItem item = OcuScanMeta.SAMPLES[idx];
        try (InputStream is = getAssets().open("samples/" + item.filename)) {
            Bitmap bmp = BitmapFactory.decodeStream(is);
            if (bmp != null) analyzeBitmap(bmp);
        } catch (Exception e) {
            Toast.makeText(this, "Gagal memuat sampel: " + e.getMessage(), Toast.LENGTH_SHORT).show();
        }
    }

    private void analyzeBitmap(Bitmap src) {
        compareBox.setVisibility(View.GONE);
        Bitmap cropOrig = OcuScanMeta.centerCropSquare(src, 192);
        Bitmap crop64 = OcuScanMeta.centerCropSquare(src, OcuScanMeta.IMG_SIZE);
        Bitmap pixelPreview = OcuScanMeta.createPixelatedPreview(crop64, 192);

        imgPreviewOriginal.setImageBitmap(cropOrig);
        imgPreviewTensor.setImageBitmap(pixelPreview);

        currentTensor = OcuScanMeta.bitmapToNchwFloat32(src);
        runInference(true);
    }

    private void runInference(boolean recordHistory) {
        if (currentTensor == null) return;
        final float[] tensorCopy = currentTensor.clone();
        final String variant = selectedVariant;
        final boolean cloud = useCloudMode;

        executor.execute(() -> {
            try {
                OcuScanOnnxEngine.PredictionResult res;
                if (cloud) {
                    String baseUrl = getSavedCloudUrl();
                    try {
                        res = CloudApiClient.predict(baseUrl, tensorCopy, variant);
                    } catch (Exception apiErr) {
                        // Graceful fallback to offline engine
                        OcuScanOnnxEngine eng = engines.get(variant);
                        if (eng == null) throw apiErr;
                        res = eng.predict(tensorCopy);
                        final String msg = "Cloud API offline, beralih ke Mobile Offline ONNX";
                        runOnUiThread(() -> Toast.makeText(MainActivity.this, msg, Toast.LENGTH_SHORT).show());
                    }
                } else {
                    OcuScanOnnxEngine eng = engines.get(variant);
                    if (eng == null) throw new Exception("Model offline belum siap.");
                    res = eng.predict(tensorCopy);
                }

                final OcuScanOnnxEngine.PredictionResult finalRes = res;
                if (recordHistory) {
                    String nowIso = new SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(new Date());
                    localHistory.add(0, new CloudApiClient.HistoryEntry(
                            nowIso,
                            cloud ? "Mobile Cloud" : "Mobile Offline",
                            finalRes.variant,
                            finalRes.predictedClass.name,
                            finalRes.confidencePct,
                            finalRes.latencyMs
                    ));
                    if (localHistory.size() > 30) localHistory.remove(localHistory.size() - 1);
                }
                runOnUiThread(() -> renderDiagnosis(finalRes));
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this, "Error inferensi: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void renderDiagnosis(OcuScanOnnxEngine.PredictionResult res) {
        emptyResultView.setVisibility(View.GONE);
        resultContentView.setVisibility(View.VISIBLE);
        btnCompareVariants.setEnabled(true);

        OcuScanMeta.ClassInfo cls = res.predictedClass;
        latencyBadge.setText(String.format(Locale.US, "%.2f ms", res.latencyMs));
        diagEngineTag.setText(res.engineName.toUpperCase(Locale.US) + " • " + res.variant.toUpperCase(Locale.US));
        diagTitle.setText(cls.labelId);
        diagSeverity.setText(cls.severity + " • " + cls.urgency);
        diagConfidence.setText(String.format(Locale.US, "%.2f%%", res.confidencePct));
        diagDescription.setText(cls.description);
        diagRecommendation.setText(cls.recommendation);

        GradientDrawable bannerBg = new GradientDrawable();
        bannerBg.setCornerRadius(dp(12));
        bannerBg.setColor(applyAlpha(cls.color, 0x22));
        bannerBg.setStroke(dp(1), applyAlpha(cls.color, 0x99));
        diagBanner.setBackground(bannerBg);

        probBarChart.setProbabilities(res.probabilities);

        bioOpacityVal.setText(String.format(Locale.US, "%.1f%%", res.biomarkers.centralOpacityIndex));
        bioClarityVal.setText(String.format(Locale.US, "%.1f%%", res.biomarkers.pupilClarityScore));
        bioHyperemiaVal.setText(String.format(Locale.US, "%.1f", res.biomarkers.scleralHyperemiaIndex));
        bioLimbalVal.setText(String.format(Locale.US, "%.1f", res.biomarkers.limbalAsymmetry));
    }

    private void runVariantComparison() {
        if (currentTensor == null) return;
        final float[] tensorCopy = currentTensor.clone();
        final boolean cloud = useCloudMode;

        executor.execute(() -> {
            try {
                OcuScanOnnxEngine.CompareResult cmp;
                String srcLabel;
                if (cloud) {
                    cmp = CloudApiClient.compare(getSavedCloudUrl(), tensorCopy);
                    srcLabel = "Cloud API Server";
                } else {
                    OcuScanOnnxEngine e32 = engines.get("fp32");
                    OcuScanOnnxEngine e16 = engines.get("fp16");
                    OcuScanOnnxEngine e8 = engines.get("int8");
                    if (e32 == null || e16 == null || e8 == null) throw new Exception("Model belum siap.");
                    cmp = new OcuScanOnnxEngine.CompareResult(
                            e32.predict(tensorCopy), e16.predict(tensorCopy), e8.predict(tensorCopy));
                    srcLabel = "Mobile Offline ONNX";
                }
                final OcuScanOnnxEngine.CompareResult finalCmp = cmp;
                final String finalSrc = srcLabel;
                runOnUiThread(() -> renderCompareTable(finalCmp, finalSrc));
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this, "Gagal membandingkan: " + e.getMessage(), Toast.LENGTH_SHORT).show());
            }
        });
    }

    private void renderCompareTable(OcuScanOnnxEngine.CompareResult cmp, String srcLabel) {
        compareBox.setVisibility(View.VISIBLE);
        compareTableContainer.removeAllViews();
        compareTableContainer.addView(makeTableRow(new String[]{"Varian", "Prediksi", "Conf.", "Latensi"}, true, 0));
        OcuScanOnnxEngine.PredictionResult[] arr = {cmp.fp32, cmp.fp16, cmp.int8};
        for (OcuScanOnnxEngine.PredictionResult r : arr) {
            compareTableContainer.addView(makeTableRow(new String[]{
                    r.variant.toUpperCase(Locale.US),
                    r.predictedClass.name,
                    String.format(Locale.US, "%.1f%%", r.confidencePct),
                    String.format(Locale.US, "%.2f ms", r.latencyMs)
            }, false, r.predictedClass.color));
        }
        TextView note = new TextView(this);
        note.setText(String.format(Locale.US,
                "Sumber: %s\nKonsistensi: FP16=%s (Δ=%.5f) | INT8=%s (Δ=%.5f)",
                srcLabel,
                cmp.sameLabelFp16 ? "Identik" : "Berbeda", cmp.maxProbDiffFp16,
                cmp.sameLabelInt8 ? "Identik" : "Berbeda", cmp.maxProbDiffInt8));
        note.setTextColor(Color.parseColor("#94A3B8"));
        note.setTextSize(10.8f);
        note.setPadding(0, dp(6), 0, 0);
        compareTableContainer.addView(note);
    }

    private void loadEvalAndTrainingCharts() {
        try {
            JSONObject eval = new JSONObject(readAssetString("evaluation_report.json"));
            JSONObject train = new JSONObject(readAssetString("training_history.json"));

            JSONObject vars = eval.getJSONObject("variants");
            JSONObject fp32 = vars.getJSONObject("fp32");
            JSONObject fp16 = vars.getJSONObject("fp16");
            JSONObject int8 = vars.getJSONObject("int8");
            JSONObject parity = eval.getJSONObject("crossVariantParity");

            kpiAccVal.setText(int8.getJSONObject("metrics").getDouble("accuracyPct") + "%");
            kpiAccSub.setText("FP32 Base: " + fp32.getJSONObject("metrics").getDouble("accuracyPct") + "%");
            kpiCompVal.setText(int8.getJSONObject("compression").getDouble("sizeReductionPct") + "%");
            kpiCompSub.setText(fp32.getDouble("sizeKb") + " KB → " + int8.getDouble("sizeKb") + " KB");
            kpiLatVal.setText(int8.getJSONObject("latency").getDouble("meanMs") + " ms");
            kpiLatSub.setText("P95: " + int8.getJSONObject("latency").getDouble("p95Ms") + " ms / citra");
            kpiParityVal.setText(parity.getDouble("int8LabelAgreementPct") + "%");
            kpiParitySub.setText("Max Δp: " + parity.getDouble("int8MaxProbDiff"));

            compressionChart.setSizes(
                    fp32.getDouble("sizeKb"),
                    fp16.getDouble("sizeKb"), fp16.getJSONObject("compression").getDouble("sizeReductionPct"),
                    int8.getDouble("sizeKb"), int8.getJSONObject("compression").getDouble("sizeReductionPct")
            );

            modelTableContainer.removeAllViews();
            modelTableContainer.addView(makeTableRow(
                    new String[]{"Model", "Ukuran", "Komp.", "Acc", "F1", "RAM"}, true, 0));
            String[] keys = {"fp32", "fp16", "int8"};
            for (String k : keys) {
                JSONObject m = vars.getJSONObject(k);
                modelTableContainer.addView(makeTableRow(new String[]{
                        k.toUpperCase(Locale.US),
                        m.getDouble("sizeKb") + " KB",
                        m.getJSONObject("compression").getDouble("sizeReductionPct") + "%",
                        m.getJSONObject("metrics").getDouble("accuracyPct") + "%",
                        m.getJSONObject("metrics").getDouble("macroF1Pct") + "%",
                        m.getJSONObject("memory").getDouble("rssDeltaMb") + " MB"
                }, false, "int8".equals(k) ? Color.parseColor("#2DD4BF") : Color.WHITE));
            }

            // Confusion Matrix 4x4
            JSONArray cmArr = int8.getJSONObject("metrics").getJSONArray("confusionMatrix");
            int[][] cm = new int[4][4];
            for (int r = 0; r < 4; r++) {
                JSONArray row = cmArr.getJSONArray(r);
                for (int c = 0; c < 4; c++) cm[r][c] = row.getInt(c);
            }
            confusionMatrixView.setMatrix(cm);

            // Training Curves (Accuracy & Loss)
            JSONArray hist = train.getJSONArray("history");
            int n = hist.length();
            float[] trainAcc = new float[n], valAcc = new float[n];
            float[] trainLoss = new float[n], valLoss = new float[n];
            float maxLoss = 0.5f;
            for (int i = 0; i < n; i++) {
                JSONObject e = hist.getJSONObject(i);
                trainAcc[i] = (float) e.getDouble("trainAcc");
                valAcc[i] = (float) e.getDouble("valAcc");
                trainLoss[i] = (float) e.getDouble("trainLoss");
                valLoss[i] = (float) e.getDouble("valLoss");
                maxLoss = Math.max(maxLoss, Math.max(trainLoss[i], valLoss[i]));
            }
            accuracyChartView.setData(trainAcc, valAcc, "Train Acc (%)", "Val Acc (%)",
                    Color.parseColor("#38BDF8"), Color.parseColor("#2DD4BF"), 0f, 100f, true);
            lossChartView.setData(trainLoss, valLoss, "Train Loss", "Val Loss",
                    Color.parseColor("#F59E0B"), Color.parseColor("#EF4444"), 0f, maxLoss * 1.1f, false);

            // Cross-platform summary
            JSONObject cp = eval.getJSONObject("crossPlatformValidation");
            JSONObject pr = train.getJSONObject("pruning");
            crossPlatformSummary.removeAllViews();
            crossPlatformSummary.addView(makeKeyValRow("Agreement (Desktop ↔ API)", cp.getDouble("apiVsNodeAgreementPct") + "%"));
            crossPlatformSummary.addView(makeKeyValRow("Max Δp (Desktop ↔ API)", String.valueOf(cp.getDouble("maxProbDiff"))));
            crossPlatformSummary.addView(makeKeyValRow("Global Pruning Sparsity", pr.getDouble("sparsityPct") + "% (" + pr.getInt("zeroedWeights") + " bobot)"));
            crossPlatformSummary.addView(makeKeyValRow("Total Parameter CNN", train.getInt("totalParameters") + " parameter"));
            crossPlatformSummary.addView(makeKeyValRow("Best Validation Epoch", "Epoch " + train.getInt("bestEpoch") + " (" + train.getDouble("bestValAccuracyPct") + "%)"));
        } catch (Exception e) {
            Toast.makeText(this, "Gagal memuat data evaluasi: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void runLiveParityCheck() {
        String baseUrl = getSavedCloudUrl();
        txtParityLiveStatus.setText("Menguji 4 sampel antara Mobile Offline INT8 vs " + baseUrl + "...");
        parityLiveResultContainer.removeAllViews();

        executor.execute(() -> {
            try {
                int[] sampleIndices = {0, 3, 6, 9}; // 1 per class
                List<String[]> rows = new ArrayList<>();
                double maxOverall = 0;
                boolean allSame = true;
                for (int idx : sampleIndices) {
                    OcuScanMeta.SampleItem item = OcuScanMeta.SAMPLES[idx];
                    Bitmap bmp;
                    try (InputStream is = getAssets().open("samples/" + item.filename)) {
                        bmp = BitmapFactory.decodeStream(is);
                    }
                    float[] tensor = OcuScanMeta.bitmapToNchwFloat32(bmp);
                    OcuScanOnnxEngine.PredictionResult mob = engines.get("int8").predict(tensor);
                    OcuScanOnnxEngine.PredictionResult cloud = CloudApiClient.predict(baseUrl, tensor, "int8");

                    double maxDiff = 0;
                    for (int c = 0; c < 4; c++) {
                        maxDiff = Math.max(maxDiff, Math.abs(mob.probabilities[c] - cloud.probabilities[c]));
                    }
                    maxOverall = Math.max(maxOverall, maxDiff);
                    boolean same = mob.predictedClass.id == cloud.predictedClass.id;
                    if (!same) allSame = false;
                    rows.add(new String[]{
                            item.className,
                            String.format(Locale.US, "%.1f%%", mob.confidencePct),
                            String.format(Locale.US, "%.1f%%", cloud.confidencePct),
                            String.format(Locale.US, "%.5f", maxDiff),
                            same ? "OK" : "BEDA"
                    });
                }
                final double fMax = maxOverall;
                final boolean fAll = allSame;
                runOnUiThread(() -> {
                    txtParityLiveStatus.setText(String.format(Locale.US,
                            "Hasil: %s | Max Δp = %.6f",
                            fAll ? "KONSISTEN IDENTIK (PASS)" : "ADA PERBEDAAN", fMax));
                    txtParityLiveStatus.setTextColor(Color.parseColor(fAll ? "#10B981" : "#F59E0B"));
                    parityLiveResultContainer.removeAllViews();
                    parityLiveResultContainer.addView(makeTableRow(
                            new String[]{"Kelas", "Mobile", "Cloud", "Δp", "Status"}, true, 0));
                    for (String[] r : rows) {
                        parityLiveResultContainer.addView(makeTableRow(
                                r, false, "OK".equals(r[4]) ? Color.parseColor("#6EE7B7") : Color.parseColor("#F59E0B")));
                    }
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    txtParityLiveStatus.setText("Gagal terhubung ke Cloud API: " + e.getMessage());
                    txtParityLiveStatus.setTextColor(Color.parseColor("#EF4444"));
                });
            }
        });
    }

    private void checkCloudConnection(String url) {
        txtCloudConnStatus.setText("Mengecek " + url + "/api/health ...");
        txtCloudConnStatus.setTextColor(Color.parseColor("#F59E0B"));
        executor.execute(() -> {
            try {
                JSONObject h = CloudApiClient.getHealth(url);
                String msg = "Terhubung! " + h.optString("service", "OcuScan API") +
                        " • RSS " + h.optJSONObject("memoryMb").optDouble("rss", 0) + " MB";
                runOnUiThread(() -> {
                    txtCloudConnStatus.setText(msg);
                    txtCloudConnStatus.setTextColor(Color.parseColor("#10B981"));
                    refreshHistory();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    txtCloudConnStatus.setText("Tidak terhubung ke " + url + " (" + e.getMessage() + ")");
                    txtCloudConnStatus.setTextColor(Color.parseColor("#EF4444"));
                });
            }
        });
    }

    private void refreshHistory() {
        historyTableContainer.removeAllViews();
        final String baseUrl = getSavedCloudUrl();
        executor.execute(() -> {
            List<CloudApiClient.HistoryEntry> combined = new ArrayList<>();
            try {
                combined.addAll(CloudApiClient.fetchHistory(baseUrl));
            } catch (Exception ignored) {}
            combined.addAll(localHistory);
            runOnUiThread(() -> {
                historyTableContainer.removeAllViews();
                if (combined.isEmpty()) {
                    TextView empty = new TextView(this);
                    empty.setText("Belum ada riwayat pemindaian. Lakukan skrining di tab Skrining.");
                    empty.setTextColor(Color.parseColor("#94A3B8"));
                    empty.setTextSize(12f);
                    historyTableContainer.addView(empty);
                    return;
                }
                historyTableContainer.addView(makeTableRow(
                        new String[]{"Waktu", "Sumber", "Model", "Hasil", "Conf."}, true, 0));
                int limit = Math.min(20, combined.size());
                for (int i = 0; i < limit; i++) {
                    CloudApiClient.HistoryEntry h = combined.get(i);
                    String t = h.timestamp.length() >= 19 ? h.timestamp.substring(11, 19) : h.timestamp;
                    String src = h.source.replace("Android Mobile App", "Android API").replace("Web Cloud Mode", "Web API");
                    historyTableContainer.addView(makeTableRow(new String[]{
                            t, src, h.variant.toUpperCase(Locale.US), h.className,
                            String.format(Locale.US, "%.1f%%", h.confidencePct)
                    }, false, Color.parseColor("#E2E8F0")));
                }
            });
        });
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        try {
            Bitmap bmp = null;
            if (requestCode == REQ_LIVE_CAMERA) {
                String path = data.getStringExtra(LiveCameraActivity.EXTRA_CAPTURED_PATH);
                if (path != null) bmp = BitmapFactory.decodeFile(path);
            } else if (requestCode == REQ_PICK_IMAGE && data.getData() != null) {
                Uri uri = data.getData();
                try (InputStream is = getContentResolver().openInputStream(uri)) {
                    bmp = BitmapFactory.decodeStream(is);
                }
            } else if (requestCode == REQ_SYS_CAMERA && data.getExtras() != null) {
                bmp = (Bitmap) data.getExtras().get("data");
            }
            if (bmp != null) {
                activeSampleIdx = -1;
                for (LinearLayout c : sampleCards) styleSampleCard(c, false);
                analyzeBitmap(bmp);
            }
        } catch (Exception e) {
            Toast.makeText(this, "Gagal memproses foto: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private String getSavedCloudUrl() {
        return getSharedPreferences(PREFS_NAME, MODE_PRIVATE).getString(KEY_CLOUD_URL, DEFAULT_CLOUD_URL);
    }

    private String readAssetString(String name) throws Exception {
        try (InputStream is = getAssets().open(name)) {
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[4096];
            int r;
            while ((r = is.read(buf)) != -1) bos.write(buf, 0, r);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    // ==================== UI HELPERS ====================

    private LinearLayout makeCard() {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackgroundResource(R.drawable.bg_card);
        card.setPadding(dp(13), dp(13), dp(13), dp(13));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(12);
        card.setLayoutParams(lp);
        return card;
    }

    private LinearLayout makeCardHeader(String title, String badgeText, boolean accentBadge) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(Gravity.CENTER_VERTICAL);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(10);
        row.setLayoutParams(lp);

        TextView t = new TextView(this);
        t.setText(title);
        t.setTextColor(Color.WHITE);
        t.setTextSize(14f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row.addView(t);

        TextView b = new TextView(this);
        b.setText(badgeText);
        b.setTextSize(10.5f);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setPadding(dp(8), dp(4), dp(8), dp(4));
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(99));
        if (accentBadge) {
            b.setTextColor(Color.parseColor("#2DD4BF"));
            bg.setColor(Color.parseColor("#262DD4BF"));
            bg.setStroke(dp(1), Color.parseColor("#592DD4BF"));
        } else {
            b.setTextColor(Color.parseColor("#94A3B8"));
            bg.setColor(Color.parseColor("#2494A3B8"));
            bg.setStroke(dp(1), Color.parseColor("#3394A3B8"));
        }
        b.setBackground(bg);
        row.addView(b);
        return row;
    }

    private LinearLayout makePreviewBox(String label) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setGravity(Gravity.CENTER_HORIZONTAL);
        box.setBackgroundResource(R.drawable.bg_elevated);
        box.setPadding(dp(8), dp(8), dp(8), dp(8));
        TextView lbl = new TextView(this);
        lbl.setText(label);
        lbl.setTextColor(Color.parseColor("#94A3B8"));
        lbl.setTextSize(10.5f);
        lbl.setPadding(0, 0, 0, dp(6));
        box.addView(lbl);
        return box;
    }

    private TextView addBiomarkerCard(LinearLayout row, String label, boolean isLeft) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackgroundResource(R.drawable.bg_elevated);
        card.setPadding(dp(10), dp(8), dp(10), dp(8));
        TextView l = new TextView(this);
        l.setText(label);
        l.setTextColor(Color.parseColor("#94A3B8"));
        l.setTextSize(10.5f);
        card.addView(l);
        TextView v = new TextView(this);
        v.setText("-");
        v.setTextColor(Color.WHITE);
        v.setTextSize(15f);
        v.setTypeface(Typeface.DEFAULT_BOLD);
        card.addView(v);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        if (isLeft) lp.rightMargin = dp(4);
        else lp.leftMargin = dp(4);
        row.addView(card, lp);
        return v;
    }

    private TextView[] addKpiCard(LinearLayout row, String label, boolean isLeft) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackgroundResource(R.drawable.bg_card);
        card.setPadding(dp(12), dp(10), dp(12), dp(10));
        TextView l = new TextView(this);
        l.setText(label);
        l.setTextColor(Color.parseColor("#94A3B8"));
        l.setTextSize(11f);
        card.addView(l);
        TextView v = new TextView(this);
        v.setText("-");
        v.setTextColor(Color.parseColor("#2DD4BF"));
        v.setTextSize(19f);
        v.setTypeface(Typeface.DEFAULT_BOLD);
        v.setPadding(0, dp(2), 0, dp(1));
        card.addView(v);
        TextView s = new TextView(this);
        s.setText("-");
        s.setTextColor(Color.parseColor("#94A3B8"));
        s.setTextSize(10.5f);
        card.addView(s);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
        if (isLeft) lp.rightMargin = dp(4);
        else lp.leftMargin = dp(4);
        row.addView(card, lp);
        return new TextView[]{v, s};
    }

    private void addArchItem(LinearLayout parent, String title, String desc) {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setBackgroundResource(R.drawable.bg_elevated);
        box.setPadding(dp(11), dp(9), dp(11), dp(9));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        box.setLayoutParams(lp);
        TextView t = new TextView(this);
        t.setText(title);
        t.setTextColor(Color.parseColor("#2DD4BF"));
        t.setTextSize(12.5f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        box.addView(t);
        TextView d = new TextView(this);
        d.setText(desc);
        d.setTextColor(Color.parseColor("#E2E8F0"));
        d.setTextSize(11.5f);
        d.setPadding(0, dp(3), 0, 0);
        box.addView(d);
        parent.addView(box);
    }

    private LinearLayout makeTableRow(String[] cols, boolean isHeader, int highlightColor) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(dp(2), dp(6), dp(2), dp(6));
        for (int i = 0; i < cols.length; i++) {
            TextView tv = new TextView(this);
            tv.setText(cols[i]);
            tv.setTextSize(isHeader ? 10.2f : 11f);
            tv.setSingleLine(true);
            tv.setEllipsize(TextUtils.TruncateAt.END);
            if (isHeader) {
                tv.setTextColor(Color.parseColor("#94A3B8"));
                tv.setTypeface(Typeface.DEFAULT_BOLD);
            } else {
                tv.setTextColor(i == 0 && highlightColor != 0 ? highlightColor : Color.parseColor("#E2E8F0"));
                if (i == 0) tv.setTypeface(Typeface.DEFAULT_BOLD);
            }
            float w = (cols.length >= 5 && i == 1) ? 1.3f : 1f;
            row.addView(tv, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, w));
        }
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.addView(row);
        View line = new View(this);
        line.setBackgroundColor(Color.parseColor("#2494A3B8"));
        wrap.addView(line, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
        return wrap;
    }

    private View makeKeyValRow(String key, String val) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setPadding(dp(2), dp(6), dp(2), dp(6));
        TextView k = new TextView(this);
        k.setText(key);
        k.setTextColor(Color.parseColor("#CBD5E1"));
        k.setTextSize(12f);
        k.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.3f));
        row.addView(k);
        TextView v = new TextView(this);
        v.setText(val);
        v.setTextColor(Color.WHITE);
        v.setTextSize(12f);
        v.setTypeface(Typeface.DEFAULT_BOLD);
        v.setGravity(Gravity.END);
        v.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        row.addView(v);
        LinearLayout wrap = new LinearLayout(this);
        wrap.setOrientation(LinearLayout.VERTICAL);
        wrap.addView(row);
        View line = new View(this);
        line.setBackgroundColor(Color.parseColor("#2494A3B8"));
        wrap.addView(line, new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, dp(1)));
        return wrap;
    }

    private TextView makeMiniLabel(String txt) {
        TextView tv = new TextView(this);
        tv.setText(txt);
        tv.setTextColor(Color.parseColor("#94A3B8"));
        tv.setTextSize(10f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        return tv;
    }

    private TextView makeSectionCaps(String txt) {
        TextView tv = new TextView(this);
        tv.setText(txt);
        tv.setTextColor(Color.parseColor("#94A3B8"));
        tv.setTextSize(10.5f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setPadding(0, dp(2), 0, dp(6));
        return tv;
    }

    private Button makeSegmentBtn(String text) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(11.5f);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setPadding(dp(4), 0, dp(4), 0);
        return b;
    }

    private void styleSegmentBtn(Button b, boolean active) {
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(9));
        if (active) {
            bg.setColor(Color.parseColor("#330EA5E9"));
            bg.setStroke(dp(1), Color.parseColor("#8038BDF8"));
            b.setTextColor(Color.WHITE);
        } else {
            bg.setColor(Color.parseColor("#14263E"));
            bg.setStroke(dp(1), Color.parseColor("#2938BDF8"));
            b.setTextColor(Color.parseColor("#94A3B8"));
        }
        b.setBackground(bg);
    }

    private Button createBottomNavBtn(String text) {
        Button b = new Button(this);
        b.setText(text);
        b.setAllCaps(false);
        b.setTextSize(12.5f);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        return b;
    }

    private void styleBottomNavBtn(Button b, boolean active) {
        GradientDrawable bg = new GradientDrawable();
        bg.setCornerRadius(dp(9));
        if (active) {
            bg.setColor(Color.parseColor("#380EA5E9"));
            bg.setStroke(dp(1), Color.parseColor("#6638BDF8"));
            b.setTextColor(Color.WHITE);
        } else {
            bg.setColor(Color.TRANSPARENT);
            b.setTextColor(Color.parseColor("#94A3B8"));
        }
        b.setBackground(bg);
    }

    private static int applyAlpha(int color, int alpha) {
        return Color.argb(alpha, Color.red(color), Color.green(color), Color.blue(color));
    }
}
