package dev.divergent;

import android.content.ClipData;
import android.content.ClipDescription;
import android.content.ClipboardManager;
import android.content.Context;
import android.os.PersistableBundle;

/** Copies a secret: marked, so that keyboards and the system's own preview don't show it. */
public final class Private {
    /** ClipDescription.EXTRA_IS_SENSITIVE, which Android names from 13 on; some keyboards heed it before. */
    private static final String SENSITIVE = "android.content.extra.IS_SENSITIVE";

    private Private() {}

    public static void copy(Context context, String text) {
        ClipData clip = ClipData.newPlainText("", text);
        PersistableBundle extras = new PersistableBundle();
        extras.putBoolean(SENSITIVE, true);
        ClipDescription description = clip.getDescription();
        description.setExtras(extras);
        ((ClipboardManager) context.getSystemService(Context.CLIPBOARD_SERVICE)).setPrimaryClip(clip);
    }
}
