package id.ac.tin7127.ocuscan;

import android.content.Context;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.LinearGradient;
import android.graphics.Paint;
import android.graphics.Path;
import android.graphics.RectF;
import android.graphics.Shader;
import android.view.View;

/**
 * Custom vector eye logo matching the exact SVG brand icon of the Web Dashboard.
 */
public final class BrandLogoView extends View {
    private final Paint bgPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint borderPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint eyePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint irisPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
    private final Paint pupilPaint = new Paint(Paint.ANTI_ALIAS_FLAG);

    public BrandLogoView(Context context) {
        super(context);
        borderPaint.setStyle(Paint.Style.STROKE);
        borderPaint.setColor(Color.parseColor("#5938BDF8"));

        eyePaint.setStyle(Paint.Style.STROKE);
        eyePaint.setColor(Color.parseColor("#38BDF8"));
        eyePaint.setStrokeCap(Paint.Cap.ROUND);
        eyePaint.setStrokeJoin(Paint.Join.ROUND);

        irisPaint.setStyle(Paint.Style.STROKE);
        irisPaint.setColor(Color.parseColor("#2DD4BF"));

        pupilPaint.setStyle(Paint.Style.FILL);
        pupilPaint.setColor(Color.parseColor("#38BDF8"));
    }

    @Override
    protected void onDraw(Canvas canvas) {
        float w = getWidth();
        float h = getHeight();
        float r = Math.min(w, h) * 0.28f;

        bgPaint.setShader(new LinearGradient(0, 0, w, h,
                Color.parseColor("#330EA5E9"), Color.parseColor("#332DD4BF"), Shader.TileMode.CLAMP));
        RectF rect = new RectF(1, 1, w - 1, h - 1);
        canvas.drawRoundRect(rect, r, r, bgPaint);

        borderPaint.setStrokeWidth(Math.max(2f, w * 0.03f));
        canvas.drawRoundRect(rect, r, r, borderPaint);

        float sx = w / 32f;
        float sy = h / 32f;
        float pad = w * 0.16f;
        float iw = (w - 2 * pad) / 28f;
        float ih = (h - 2 * pad) / 28f;

        float ox = pad - 2f * iw;
        float oy = pad - 2f * ih;

        Path eyePath = new Path();
        eyePath.moveTo(ox + 2f * iw, oy + 16f * ih);
        eyePath.cubicTo(ox + 5.5f * iw, oy + 9.5f * ih, ox + 10.5f * iw, oy + 6.5f * ih, ox + 16f * iw, oy + 6.5f * ih);
        eyePath.cubicTo(ox + 21.5f * iw, oy + 6.5f * ih, ox + 26.5f * iw, oy + 9.5f * ih, ox + 30f * iw, oy + 16f * ih);
        eyePath.cubicTo(ox + 26.5f * iw, oy + 22.5f * ih, ox + 21.5f * iw, oy + 25.5f * ih, ox + 16f * iw, oy + 25.5f * ih);
        eyePath.cubicTo(ox + 10.5f * iw, oy + 25.5f * ih, ox + 5.5f * iw, oy + 22.5f * ih, ox + 2f * iw, oy + 16f * ih);
        eyePath.close();

        eyePaint.setStrokeWidth(Math.max(2f, 2.2f * sx));
        canvas.drawPath(eyePath, eyePaint);

        irisPaint.setStrokeWidth(Math.max(2f, 2.0f * sx));
        canvas.drawCircle(w / 2f, h / 2f, 5.5f * iw, irisPaint);
        canvas.drawCircle(w / 2f, h / 2f, 2.3f * iw, pupilPaint);
    }
}
