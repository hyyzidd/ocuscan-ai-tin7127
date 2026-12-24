package id.ac.tin7127.ocuscan;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.DashPathEffect;
import android.graphics.Paint;
import android.graphics.Path;
import android.view.View;

import java.util.Locale;

/**
 * Native Canvas Dual-Line Training Curve Chart (Accuracy OR Loss: Train vs Validation).
 * Visually identical to the SVG charts in the Web Dashboard.
 */
public final class TrainingCurveChartView extends View {

    private float[] series1 = new float[0];
    private float[] series2 = new float[0];
    private String label1 = "Train";
    private String label2 = "Validation";
    private int color1 = Color.parseColor("#38BDF8");
    private int color2 = Color.parseColor("#2DD4BF");
    private float minVal = 0f;
    private float maxVal = 100f;
    private boolean isPercent = true;

    private final Paint gridPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint axisPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint textPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint legendTextPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint line1Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint line2Paint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint dotPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    public TrainingCurveChartView(Context context) {
        super(context);
        float d = context.getResources().getDisplayMetrics().density;

        gridPaint.setColor(Color.parseColor("#1E293B"));
        gridPaint.setStrokeWidth(1f * d);
        gridPaint.setPathEffect(new DashPathEffect(new float[]{4 * d, 4 * d}, 0));

        axisPaint.setColor(Color.parseColor("#475569"));
        axisPaint.setStrokeWidth(1.2f * d);

        textPaint.setColor(Color.parseColor("#94A3B8"));
        textPaint.setTextSize(10.5f * d);

        legendTextPaint.setTextSize(11f * d);
        legendTextPaint.setFakeBoldText(true);

        line1Paint.setStyle(Paint.Style.STROKE);
        line1Paint.setStrokeWidth(2.6f * d);
        line1Paint.setStrokeCap(Paint.Cap.ROUND);
        line1Paint.setStrokeJoin(Paint.Join.ROUND);

        line2Paint.setStyle(Paint.Style.STROKE);
        line2Paint.setStrokeWidth(2.6f * d);
        line2Paint.setStrokeCap(Paint.Cap.ROUND);
        line2Paint.setStrokeJoin(Paint.Join.ROUND);

        dotPaint.setStyle(Paint.Style.FILL);
    }

    public void setData(float[] s1, float[] s2, String lbl1, String lbl2,
                        int col1, int col2, float minV, float maxV, boolean isPct) {
        this.series1 = s1 != null ? s1 : new float[0];
        this.series2 = s2 != null ? s2 : new float[0];
        this.label1 = lbl1;
        this.label2 = lbl2;
        this.color1 = col1;
        this.color2 = col2;
        this.minVal = minV;
        this.maxVal = Math.max(minV + 0.01f, maxV);
        this.isPercent = isPct;
        invalidate();
    }

    @Override
    protected void onDraw(Canvas canvas) {
        super.onDraw(canvas);
        float d = getResources().getDisplayMetrics().density;
        float w = getWidth();
        float h = getHeight();
        if (w <= 0 || h <= 0) return;

        if (series1.length == 0 || series2.length == 0) {
            textPaint.setTextAlign(Paint.Align.CENTER);
            canvas.drawText("Data kurva training belum tersedia", w / 2f, h / 2f, textPaint);
            return;
        }

        float padL = 42f * d;
        float padR = 14f * d;
        float padT = 30f * d;
        float padB = 26f * d;
        float plotW = w - padL - padR;
        float plotH = h - padT - padB;
        float range = Math.max(1e-5f, maxVal - minVal);

        // Legend
        legendTextPaint.setColor(color1);
        dotPaint.setColor(color1);
        canvas.drawRoundRect(padL, 8f * d, padL + 13f * d, 12f * d, 2f * d, 2f * d, dotPaint);
        canvas.drawText(label1, padL + 18f * d, 14f * d, legendTextPaint);

        float l2x = padL + 122f * d;
        legendTextPaint.setColor(color2);
        dotPaint.setColor(color2);
        canvas.drawRoundRect(l2x, 8f * d, l2x + 13f * d, 12f * d, 2f * d, 2f * d, dotPaint);
        canvas.drawText(label2, l2x + 18f * d, 14f * d, legendTextPaint);

        // Grid + Y ticks
        textPaint.setTextAlign(Paint.Align.RIGHT);
        for (int i = 0; i <= 4; i++) {
            float v = minVal + (range * i) / 4f;
            float y = padT + plotH - ((v - minVal) / range) * plotH;
            canvas.drawLine(padL, y, w - padR, y, gridPaint);
            String tick = isPercent ? String.format(Locale.US, "%d%%", Math.round(v))
                    : String.format(Locale.US, "%.2f", v);
            canvas.drawText(tick, padL - 6f * d, y + 3.5f * d, textPaint);
        }

        // Axes
        canvas.drawLine(padL, padT, padL, padT + plotH, axisPaint);
        canvas.drawLine(padL, padT + plotH, w - padR, padT + plotH, axisPaint);

        int n = Math.min(series1.length, series2.length);
        Path p1 = new Path();
        Path p2 = new Path();
        for (int i = 0; i < n; i++) {
            float x = padL + (i / (float) Math.max(1, n - 1)) * plotW;
            float y1 = padT + plotH - ((series1[i] - minVal) / range) * plotH;
            float y2 = padT + plotH - ((series2[i] - minVal) / range) * plotH;
            if (i == 0) {
                p1.moveTo(x, y1);
                p2.moveTo(x, y2);
            } else {
                p1.lineTo(x, y1);
                p2.lineTo(x, y2);
            }
        }

        line1Paint.setColor(color1);
        line2Paint.setColor(color2);
        canvas.drawPath(p1, line1Paint);
        canvas.drawPath(p2, line2Paint);

        // End dots
        float ex = padL + plotW;
        float ey1 = padT + plotH - ((series1[n - 1] - minVal) / range) * plotH;
        float ey2 = padT + plotH - ((series2[n - 1] - minVal) / range) * plotH;
        dotPaint.setColor(color1);
        canvas.drawCircle(ex, ey1, 4f * d, dotPaint);
        dotPaint.setColor(color2);
        canvas.drawCircle(ex, ey2, 4f * d, dotPaint);

        // X ticks
        textPaint.setTextAlign(Paint.Align.LEFT);
        canvas.drawText("Epoch 1", padL, h - 6f * d, textPaint);
        textPaint.setTextAlign(Paint.Align.CENTER);
        canvas.drawText("Epoch " + Math.round(n / 2f), padL + plotW / 2f, h - 6f * d, textPaint);
        textPaint.setTextAlign(Paint.Align.RIGHT);
        canvas.drawText("Epoch " + n, w - padR, h - 6f * d, textPaint);
    }
}
