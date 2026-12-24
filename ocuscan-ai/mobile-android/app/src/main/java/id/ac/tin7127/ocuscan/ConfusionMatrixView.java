package id.ac.tin7127.ocuscan;

import android.content.Context;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.view.Gravity;
import android.view.ViewGroup;
import android.widget.LinearLayout;
import android.widget.TextView;

/**
 * Color-coded 4x4 Confusion Matrix grid matching Web Dashboard's `.cm-grid`.
 */
public final class ConfusionMatrixView extends LinearLayout {

    public ConfusionMatrixView(Context context) {
        super(context);
        setOrientation(VERTICAL);
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    public void setMatrix(int[][] cm) {
        removeAllViews();
        if (cm == null || cm.length < 4) return;
        Context ctx = getContext();
        String[] names = {"Normal", "Cataract", "Conj.", "Pteryg."};

        // Header row
        LinearLayout header = new LinearLayout(ctx);
        header.setOrientation(HORIZONTAL);
        header.addView(makeHead(ctx, "Akt \\ Pred", 1.15f));
        for (String n : names) header.addView(makeHead(ctx, n, 1f));
        addView(header);

        for (int r = 0; r < 4; r++) {
            LinearLayout row = new LinearLayout(ctx);
            row.setOrientation(HORIZONTAL);
            LinearLayout.LayoutParams rp = new LinearLayout.LayoutParams(
                    ViewGroup.LayoutParams.MATCH_PARENT, ViewGroup.LayoutParams.WRAP_CONTENT);
            rp.topMargin = dp(5);
            row.setLayoutParams(rp);

            row.addView(makeHead(ctx, names[r], 1.15f));
            for (int c = 0; c < 4; c++) {
                boolean isDiag = (r == c);
                int val = cm[r][c];
                TextView cell = new TextView(ctx);
                cell.setText(String.valueOf(val));
                cell.setGravity(Gravity.CENTER);
                cell.setTextSize(13.5f);
                cell.setTypeface(Typeface.DEFAULT_BOLD);
                cell.setTextColor(isDiag ? Color.parseColor("#6EE7B7") : (val > 0 ? Color.parseColor("#FDE68A") : Color.parseColor("#94A3B8")));
                cell.setPadding(0, dp(10), 0, dp(10));

                GradientDrawable bg = new GradientDrawable();
                bg.setCornerRadius(dp(8));
                if (isDiag) {
                    bg.setColor(Color.parseColor("#3D10B981"));
                    bg.setStroke(dp(1), Color.parseColor("#8010B981"));
                } else {
                    bg.setColor(val > 0 ? Color.parseColor("#24F59E0B") : Color.parseColor("#140EA5E9"));
                    bg.setStroke(dp(1), Color.parseColor("#2094A3B8"));
                }
                cell.setBackground(bg);

                LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f);
                lp.setMargins(dp(2), 0, dp(2), 0);
                row.addView(cell, lp);
            }
            addView(row);
        }
    }

    private TextView makeHead(Context ctx, String text, float weight) {
        TextView tv = new TextView(ctx);
        tv.setText(text);
        tv.setTextColor(Color.parseColor("#94A3B8"));
        tv.setTextSize(11f);
        tv.setTypeface(Typeface.DEFAULT_BOLD);
        tv.setGravity(Gravity.CENTER);
        tv.setPadding(dp(2), dp(6), dp(2), dp(6));
        tv.setLayoutParams(new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, weight));
        return tv;
    }
}
