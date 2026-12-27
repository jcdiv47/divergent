package dev.divergent;

import android.app.Activity;
import android.content.res.Configuration;
import android.os.Bundle;
import android.view.WindowInsetsController;
import android.widget.ScrollView;
import android.widget.TextView;

/**
 * What the app does with health data, which Health Connect shows from its question: it asks for no app that can't say. It opens
 * without the rest of the app, so its words are here.
 */
public final class HealthUse extends Activity {
    private static final String ENGLISH = "Divergent reads the health data you allow here when you ask your assistant about it, and only after you approve that request in Divergent.\n\n"
            + "The daily values, such as steps per day, go to your own server and to the AI service you chose there, and can stay in your conversation. Divergent never changes your health data, and uses it for nothing else.\n\n"
            + "You can turn this off at any time, here or in Divergent under Settings → Tools.";
    private static final String CHINESE = "当你向助手询问健康数据，并在 Divergent 中批准该请求后，Divergent 才会读取你在此允许的数据。\n\n"
            + "每日数值（如每天的步数）会发送到你自己的服务器和你在那里选择的 AI 服务，并可能保留在对话中。Divergent 不会更改你的健康数据，也不会将其用于其他用途。\n\n"
            + "你可以随时在此处或 Divergent 的“设置”→“工具”中关闭。";

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        setTitle("Divergent");
        TextView text = new TextView(this);
        text.setText(getResources().getConfiguration().getLocales().get(0).getLanguage().equals("zh") ? CHINESE : ENGLISH);
        text.setTextSize(17);
        text.setLineSpacing(0, 1.25f);
        int edge = Math.round(24 * getResources().getDisplayMetrics().density);
        text.setPadding(edge, edge, edge, edge);
        ScrollView page = new ScrollView(this);
        // Clear of the system's bars.
        page.setFitsSystemWindows(true);
        page.addView(text);
        setContentView(page);
        // The status bar's own signs are white, which a light page swallows.
        boolean dark = (getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK) == Configuration.UI_MODE_NIGHT_YES;
        int light = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS;
        getWindow().getInsetsController().setSystemBarsAppearance(dark ? 0 : light, light);
    }
}
