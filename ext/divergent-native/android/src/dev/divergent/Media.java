package dev.divergent;

import android.app.SearchManager;
import android.content.Context;
import android.content.Intent;
import android.media.AudioManager;
import android.net.Uri;
import android.provider.MediaStore;
import android.view.KeyEvent;

/** Has the phone's music and map apps do something (docs/architecture/capabilities.md "Device tools"). */
public final class Media {
    private Media() {}

    /** Asks the person's music app for something to play. The first time, Android may ask which app that is. */
    public static boolean play(Context context, String query, String kind) {
        Intent intent = new Intent(MediaStore.INTENT_ACTION_MEDIA_PLAY_FROM_SEARCH).putExtra(SearchManager.QUERY, query);
        switch (kind) {
            case "artist":
                intent.putExtra(MediaStore.EXTRA_MEDIA_FOCUS, MediaStore.Audio.Artists.ENTRY_CONTENT_TYPE).putExtra(MediaStore.EXTRA_MEDIA_ARTIST, query);
                break;
            case "album":
                intent.putExtra(MediaStore.EXTRA_MEDIA_FOCUS, MediaStore.Audio.Albums.ENTRY_CONTENT_TYPE).putExtra(MediaStore.EXTRA_MEDIA_ALBUM, query);
                break;
            case "playlist":
                intent.putExtra(MediaStore.EXTRA_MEDIA_FOCUS, "vnd.android.cursor.item/playlist").putExtra("android.intent.extra.playlist", query);
                break;
            default:
                intent.putExtra(MediaStore.EXTRA_MEDIA_FOCUS, "vnd.android.cursor.item/audio").putExtra(MediaStore.EXTRA_MEDIA_TITLE, query);
        }
        return start(context, intent);
    }

    /** As a headset's button: it reaches whatever plays or played last. */
    public static void press(Context context, int key) {
        AudioManager audio = context.getSystemService(AudioManager.class);
        audio.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_DOWN, key));
        audio.dispatchMediaKeyEvent(new KeyEvent(KeyEvent.ACTION_UP, key));
    }

    public static boolean sounds(Context context) {
        return context.getSystemService(AudioManager.class).isMusicActive();
    }

    /** Opens an address, in one app if {@code app} names its package. */
    public static boolean open(Context context, String url, String app) {
        Intent intent = new Intent(Intent.ACTION_VIEW, Uri.parse(url));
        if (!app.isEmpty()) intent.setPackage(app);
        return start(context, intent);
    }

    private static boolean start(Context context, Intent intent) {
        try {
            context.startActivity(intent.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
            return true;
        } catch (RuntimeException e) {
            return false;
        }
    }
}
