package id.ac.tin7127.ocuscan;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.TextView;

import java.util.Locale;

/**
 * Visual model size compression bar chart comparing FP32, FP16, and INT8 ONNX artifacts.
 * Matches Web Dashboard's `#compressionChartWrap`.
 */
public final class CompressionBarChartView extends LinearLayout {

    public CompressionBarChartView(Context context) {
        super(context);
        setOrientation(VERTICAL);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    public void setSizes(double fp32Kb, double fp16Kb, double fp16RedPct, double int8Kb, double int8RedPct) {
        removeAllViews();
        Context ctx = getContext();

        String[] labels = {"FP32", "FP16", "INT8"};
        double[] sizes = {fp32Kb, fp16Kb, int8Kb};
        double[] reds = {0.0, fp16RedPct, int8RedPct};
        int[] colors = {
            Color.parseColor("#38BDF8"),
            Color.parseColor("#F59E0B"),
            Color.parseColor("#10B981")
        };

        double maxKb = Math.max(1.0, fp32Kb);
        for (int i = 0; i < 3; i++) {
            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            LinearLayout.LayoutParams rp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            if (i < 2) rp.bottomMargin = dp(8);
            row.setLayoutParams(rp);

            TextView lbl = new TextView(ctx);
            lbl.setText(labels[i]);
            lbl.setTextColor(Color.WHITE);
            lbl.setTextSize(12.5f);
            lbl.setTypeface(Typeface.DEFAULT_BOLD);
            row.addView(lbl, new LinearLayout.LayoutParams(dp(50), ViewGroup.LayoutParams.WRAP_CONTENT));

            FrameLayout track = new FrameLayout(ctx);
            GradientDrawable tb = new GradientDrawable();
            tb.setColor(Color.parseColor("#14FFFFFF"));
            tb.setCornerRadius(dp(99));
            track.setBackground(tb);
            LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(0, dp(12), 1f);
            tp.setMargins(dp(4), 0, dp(8), 0);
            row.addView(track, tp);

            View fill = new View(ctx);
            GradientDrawable fb = new GradientDrawable();
            fb.setColor(colors[i]);
            fb.setCornerRadius(dp(99));
            fill.setBackground(fb);
            track.addView(fill, new FrameLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT));

            final float frac = (float) Math.max(0.05, sizes[i] / maxKb);
            track.post(() -> {
                int w = track.getWidth();
                if (w > 0) {
                    ViewGroup.LayoutParams lp = fill.getLayoutParams();
                    lp.width = Math.round(w * frac);
                    fill.setLayoutParams(lp);
                }
            });

            TextView val = new TextView(ctx);
            String tag = reds[i] > 0 ? String.format(Locale.US, " (-%.1f%%)", reds[i]) : " (Base)";
            val.setText(String.format(Locale.US, "%.2f KB%s", sizes[i], tag));
            val.setTextColor(Color.parseColor("#CBD5E1"));
            val.setTextSize(11.5f);
            val.setGravity(Gravity.END);
            row.addView(val, new LinearLayout.LayoutParams(dp(116), ViewGroup.LayoutParams.WRAP_CONTENT));

            addView(row);
        }
    }
}
