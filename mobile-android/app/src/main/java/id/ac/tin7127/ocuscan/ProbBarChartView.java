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
 * Horizontal 4-class probability distribution bar chart matching Web Dashboard's `.prob-list`.
 */
public final class ProbBarChartView extends LinearLayout {

    private final TextView[] pctViews = new TextView[4];
    private final View[] fillViews = new View[4];

    public ProbBarChartView(Context context) {
        super(context);
        setOrientation(VERTICAL);
        buildRows(context);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    private void buildRows(Context ctx) {
        removeAllViews();
        for (int i = 0; i < 4; i++) {
            OcuScanMeta.ClassInfo cls = OcuScanMeta.CLASSES[i];

            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(HORIZONTAL);
            row.setGravity(Gravity.CENTER_VERTICAL);
            LinearLayout.LayoutParams rp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rp.bottomMargin = dp(8);
            row.setLayoutParams(rp);

            TextView nameTv = new TextView(ctx);
            nameTv.setText(cls.name);
            nameTv.setTextColor(Color.parseColor("#E2E8F0"));
            nameTv.setTextSize(12.5f);
            row.addView(nameTv, new LinearLayout.LayoutParams(dp(98), ViewGroup.LayoutParams.WRAP_CONTENT));

            FrameLayout track = new FrameLayout(ctx);
            GradientDrawable trackBg = new GradientDrawable();
            trackBg.setColor(Color.parseColor("#14FFFFFF"));
            trackBg.setCornerRadius(dp(99));
            track.setBackground(trackBg);
            LinearLayout.LayoutParams tp = new LinearLayout.LayoutParams(0, dp(10), 1f);
            tp.setMargins(dp(4), 0, dp(8), 0);
            row.addView(track, tp);

            View fill = new View(ctx);
            GradientDrawable fillBg = new GradientDrawable();
            fillBg.setColor(cls.color);
            fillBg.setCornerRadius(dp(99));
            fill.setBackground(fillBg);
            track.addView(fill, new FrameLayout.LayoutParams(0, ViewGroup.LayoutParams.MATCH_PARENT));
            fillViews[i] = fill;

            TextView pctTv = new TextView(ctx);
            pctTv.setText("0%");
            pctTv.setTextColor(Color.WHITE);
            pctTv.setTextSize(12.5f);
            pctTv.setTypeface(Typeface.DEFAULT_BOLD);
            pctTv.setGravity(Gravity.END);
            row.addView(pctTv, new LinearLayout.LayoutParams(dp(56), ViewGroup.LayoutParams.WRAP_CONTENT));
            pctViews[i] = pctTv;

            addView(row);
        }
    }

    public void setProbabilities(float[] probs) {
        if (probs == null || probs.length < 4) return;
        for (int i = 0; i < 4; i++) {
            float pct = Math.max(0f, Math.min(100f, probs[i] * 100f));
            pctViews[i].setText(String.format(Locale.US, "%.2f%%", pct));
            final View fill = fillViews[i];
            final float frac = pct / 100f;
            final View parent = (View) fill.getParent();
            parent.post(() -> {
                int pw = parent.getWidth();
                if (pw <= 0) return;
                ViewGroup.LayoutParams lp = fill.getLayoutParams();
                lp.width = Math.max(frac > 0.005f ? dp(4) : 0, Math.round(pw * frac));
                fill.setLayoutParams(lp);
            });
        }
    }
}
