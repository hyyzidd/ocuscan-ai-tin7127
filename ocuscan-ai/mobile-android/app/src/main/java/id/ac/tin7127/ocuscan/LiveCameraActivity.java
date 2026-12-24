package id.ac.tin7127.ocuscan;

import android.Manifest;
import android.app.Activity;
import android.content.Context;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Matrix;
import android.graphics.Paint;
import android.graphics.SurfaceTexture;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.os.Bundle;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Size;
import android.view.Gravity;
import android.view.Surface;
import android.view.TextureView;
import android.view.View;
import android.view.ViewGroup;
import android.widget.Button;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.util.Collections;

/**
 * Native Camera2 Live Preview Activity with circular teal pupil-centering reticle,
 * matching the Web Dashboard's Live Camera WebRTC feature.
 */
public final class LiveCameraActivity extends Activity {

    public static final String EXTRA_CAPTURED_PATH = "captured_path";
    private static final int REQ_CAMERA = 201;

    private TextureView textureView;
    private CameraDevice cameraDevice;
    private CameraCaptureSession captureSession;
    private CaptureRequest.Builder previewRequestBuilder;
    private HandlerThread bgThread;
    private Handler bgHandler;
    private boolean useFrontCamera = false;
    private String currentCameraId = null;
    private TextView txtHint;

    private static final class ReticleOverlayView extends View {
        private final Paint outerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint innerPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        private final Paint crossPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

        ReticleOverlayView(Context ctx) {
            super(ctx);
            float d = ctx.getResources().getDisplayMetrics().density;
            outerPaint.setStyle(Paint.Style.STROKE);
            outerPaint.setColor(Color.parseColor("#D92DD4BF"));
            outerPaint.setStrokeWidth(2.6f * d);
            outerPaint.setPathEffect(new DashPathEffect(new float[]{8 * d, 6 * d}, 0));

            innerPaint.setStyle(Paint.Style.STROKE);
            innerPaint.setColor(Color.parseColor("#8838BDF8"));
            innerPaint.setStrokeWidth(1.5f * d);

            crossPaint.setStyle(Paint.Style.STROKE);
            crossPaint.setColor(Color.parseColor("#AA2DD4BF"));
            crossPaint.setStrokeWidth(1.5f * d);
        }

        @Override
        protected void onDraw(Canvas canvas) {
            float cx = getWidth() / 2f;
            float cy = getHeight() / 2f;
            float r = Math.min(getWidth(), getHeight()) * 0.28f;
            canvas.drawCircle(cx, cy, r, outerPaint);
            canvas.drawCircle(cx, cy, r * 0.42f, innerPaint);
            float d = getResources().getDisplayMetrics().density;
            float t = 10f * d;
            canvas.drawLine(cx - t, cy, cx + t, cy, crossPaint);
            canvas.drawLine(cx, cy - t, cx, cy + t, crossPaint);
        }
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        buildUi();
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{Manifest.permission.CAMERA}, REQ_CAMERA);
        }
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Color.parseColor("#07111C"));
        root.setPadding(dp(16), dp(18), dp(16), dp(18));

        TextView title = new TextView(this);
        title.setText("Kamera Live Skrining Mata");
        title.setTextColor(Color.WHITE);
        title.setTextSize(18);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        title.setGravity(Gravity.CENTER);
        root.addView(title);

        txtHint = new TextView(this);
        txtHint.setText("Posisikan pupil mata tepat di tengah lingkaran putus-putus.");
        txtHint.setTextColor(Color.parseColor("#94A3B8"));
        txtHint.setTextSize(12.5f);
        txtHint.setGravity(Gravity.CENTER);
        txtHint.setPadding(0, dp(4), 0, dp(14));
        root.addView(txtHint);

        // Square camera frame container
        FrameLayout frameHost = new FrameLayout(this);
        frameHost.setLayoutParams(new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f));

        FrameLayout squareFrame = new FrameLayout(this);
        int screenW = getResources().getDisplayMetrics().widthPixels - dp(32);
        FrameLayout.LayoutParams sqLp = new FrameLayout.LayoutParams(screenW, screenW, Gravity.CENTER);
        squareFrame.setLayoutParams(sqLp);
        GradientDrawable frameBg = new GradientDrawable();
        frameBg.setColor(Color.BLACK);
        frameBg.setCornerRadius(dp(14));
        frameBg.setStroke(dp(1), Color.parseColor("#4438BDF8"));
        squareFrame.setBackground(frameBg);
        squareFrame.setClipToOutline(true);

        textureView = new TextureView(this);
        squareFrame.addView(textureView, new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        squareFrame.addView(new ReticleOverlayView(this), new FrameLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.MATCH_PARENT));

        frameHost.addView(squareFrame);
        root.addView(frameHost);

        // Controls
        Button btnCapture = new Button(this);
        btnCapture.setText("Ambil Foto & Analisis");
        btnCapture.setAllCaps(false);
        btnCapture.setTextColor(Color.parseColor("#031524"));
        btnCapture.setTextSize(14.5f);
        btnCapture.setTypeface(Typeface.DEFAULT_BOLD);
        btnCapture.setBackgroundResource(R.drawable.bg_btn_primary);
        LinearLayout.LayoutParams cp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, dp(48));
        cp.topMargin = dp(14);
        btnCapture.setOnClickListener(v -> captureAndReturn());
        root.addView(btnCapture, cp);

        LinearLayout subRow = new LinearLayout(this);
        subRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
        sp.topMargin = dp(10);
        root.addView(subRow, sp);

        Button btnFlip = new Button(this);
        btnFlip.setText("Balik Kamera");
        btnFlip.setAllCaps(false);
        btnFlip.setTextColor(Color.parseColor("#E2E8F0"));
        btnFlip.setBackgroundResource(R.drawable.bg_btn_outline);
        LinearLayout.LayoutParams fp = new LinearLayout.LayoutParams(0, dp(44), 1f);
        fp.rightMargin = dp(6);
        btnFlip.setOnClickListener(v -> {
            useFrontCamera = !useFrontCamera;
            closeCamera();
            openCamera();
        });
        subRow.addView(btnFlip, fp);

        Button btnClose = new Button(this);
        btnClose.setText("Tutup");
        btnClose.setAllCaps(false);
        btnClose.setTextColor(Color.parseColor("#E2E8F0"));
        btnClose.setBackgroundResource(R.drawable.bg_btn_outline);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(0, dp(44), 1f);
        clp.leftMargin = dp(6);
        btnClose.setOnClickListener(v -> {
            setResult(RESULT_CANCELED);
            finish();
        });
        subRow.addView(btnClose, clp);

        setContentView(root);
    }

    @Override
    protected void onResume() {
        super.onResume();
        startBgThread();
        if (textureView.isAvailable()) {
            openCamera();
        } else {
            textureView.setSurfaceTextureListener(surfaceListener);
        }
    }

    @Override
    protected void onPause() {
        closeCamera();
        stopBgThread();
        super.onPause();
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        if (requestCode == REQ_CAMERA) {
            if (grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED) {
                if (textureView.isAvailable()) openCamera();
            } else {
                Toast.makeText(this, "Izin kamera ditolak. Gunakan Pilih Foto atau Kamera Sistem.", Toast.LENGTH_LONG).show();
                setResult(RESULT_CANCELED);
                finish();
            }
        }
    }

    private final TextureView.SurfaceTextureListener surfaceListener = new TextureView.SurfaceTextureListener() {
        @Override
        public void onSurfaceTextureAvailable(SurfaceTexture surface, int width, int height) {
            openCamera();
        }
        @Override public void onSurfaceTextureSizeChanged(SurfaceTexture surface, int width, int height) {}
        @Override public boolean onSurfaceTextureDestroyed(SurfaceTexture surface) { return true; }
        @Override public void onSurfaceTextureUpdated(SurfaceTexture surface) {}
    };

    private void startBgThread() {
        bgThread = new HandlerThread("OcuScanCameraBg");
        bgThread.start();
        bgHandler = new Handler(bgThread.getLooper());
    }

    private void stopBgThread() {
        if (bgThread != null) {
            bgThread.quitSafely();
            try { bgThread.join(); } catch (InterruptedException ignored) {}
            bgThread = null;
            bgHandler = null;
        }
    }

    private void openCamera() {
        if (checkSelfPermission(Manifest.permission.CAMERA) != PackageManager.PERMISSION_GRANTED) return;
        try {
            CameraManager manager = (CameraManager) getSystemService(Context.CAMERA_SERVICE);
            int targetFacing = useFrontCamera
                    ? CameraCharacteristics.LENS_FACING_FRONT
                    : CameraCharacteristics.LENS_FACING_BACK;

            String pickedId = null;
            Size bestPreviewSize = new Size(640, 480);

            for (String id : manager.getCameraIdList()) {
                CameraCharacteristics chars = manager.getCameraCharacteristics(id);
                Integer facing = chars.get(CameraCharacteristics.LENS_FACING);
                if (pickedId == null) pickedId = id;
                if (facing != null && facing == targetFacing) {
                    pickedId = id;
                    break;
                }
            }
            if (pickedId == null) {
                txtHint.setText("Kamera tidak ditemukan pada perangkat ini.");
                return;
            }
            currentCameraId = pickedId;
            CameraCharacteristics chars = manager.getCameraCharacteristics(currentCameraId);
            StreamConfigurationMap map = chars.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map != null) {
                Size[] sizes = map.getOutputSizes(SurfaceTexture.class);
                if (sizes != null && sizes.length > 0) {
                    int bestScore = Integer.MAX_VALUE;
                    for (Size s : sizes) {
                        if (s.getWidth() >= 320 && s.getWidth() <= 1280) {
                            int score = Math.abs(s.getWidth() - s.getHeight()) + Math.abs(Math.min(s.getWidth(), s.getHeight()) - 640);
                            if (score < bestScore) {
                                bestScore = score;
                                bestPreviewSize = s;
                            }
                        }
                    }
                }
            }

            final Size chosen = bestPreviewSize;
            manager.openCamera(currentCameraId, new CameraDevice.StateCallback() {
                @Override
                public void onOpened(CameraDevice camera) {
                    cameraDevice = camera;
                    startPreview(chosen);
                }

                @Override
                public void onDisconnected(CameraDevice camera) {
                    camera.close();
                    cameraDevice = null;
                }

                @Override
                public void onError(CameraDevice camera, int error) {
                    camera.close();
                    cameraDevice = null;
                    runOnUiThread(() -> txtHint.setText("Gagal membuka kamera (kode " + error + ")."));
                }
            }, bgHandler);
        } catch (Exception e) {
            txtHint.setText("Error kamera: " + e.getMessage());
        }
    }

    private void startPreview(Size previewSize) {
        try {
            SurfaceTexture texture = textureView.getSurfaceTexture();
            if (texture == null || cameraDevice == null) return;
            texture.setDefaultBufferSize(previewSize.getWidth(), previewSize.getHeight());
            configureCenterCropTransform(textureView.getWidth(), textureView.getHeight(),
                    previewSize.getWidth(), previewSize.getHeight());

            Surface surface = new Surface(texture);
            previewRequestBuilder = cameraDevice.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW);
            previewRequestBuilder.addTarget(surface);
            previewRequestBuilder.set(CaptureRequest.CONTROL_AF_MODE,
                    CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE);

            cameraDevice.createCaptureSession(Collections.singletonList(surface),
                    new CameraCaptureSession.StateCallback() {
                        @Override
                        public void onConfigured(CameraCaptureSession session) {
                            if (cameraDevice == null) return;
                            captureSession = session;
                            try {
                                session.setRepeatingRequest(previewRequestBuilder.build(), null, bgHandler);
                            } catch (Exception ignored) {}
                        }

                        @Override
                        public void onConfigureFailed(CameraCaptureSession session) {
                            runOnUiThread(() -> txtHint.setText("Konfigurasi preview kamera gagal."));
                        }
                    }, bgHandler);
        } catch (Exception e) {
            runOnUiThread(() -> txtHint.setText("Preview gagal: " + e.getMessage()));
        }
    }

    private void configureCenterCropTransform(int viewW, int viewH, int previewW, int previewH) {
        if (viewW <= 0 || viewH <= 0) return;
        float bufW = previewH;
        float bufH = previewW;
        float scaleX = viewW / bufW;
        float scaleY = viewH / bufH;
        float maxScale = Math.max(scaleX, scaleY);

        Matrix matrix = new Matrix();
        matrix.setScale(maxScale / scaleX, maxScale / scaleY, viewW / 2f, viewH / 2f);
        runOnUiThread(() -> textureView.setTransform(matrix));
    }

    private void captureAndReturn() {
        try {
            Bitmap frame = textureView.getBitmap();
            if (frame == null) {
                Toast.makeText(this, "Frame kamera belum siap.", Toast.LENGTH_SHORT).show();
                return;
            }
            Bitmap cropped = OcuScanMeta.centerCropSquare(frame, 320);
            File outFile = new File(getCacheDir(), "ocuscan_capture.png");
            try (FileOutputStream fos = new FileOutputStream(outFile)) {
                cropped.compress(Bitmap.CompressFormat.PNG, 100, fos);
            }
            Intent data = new Intent();
            data.putExtra(EXTRA_CAPTURED_PATH, outFile.getAbsolutePath());
            setResult(RESULT_OK, data);
            finish();
        } catch (Exception e) {
            Toast.makeText(this, "Gagal mengambil foto: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void closeCamera() {
        try {
            if (captureSession != null) {
                captureSession.close();
                captureSession = null;
            }
            if (cameraDevice != null) {
                cameraDevice.close();
                cameraDevice = null;
            }
        } catch (Exception ignored) {}
    }
}
