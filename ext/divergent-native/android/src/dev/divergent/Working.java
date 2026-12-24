package dev.divergent;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.pm.ServiceInfo;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.util.Log;

/**
 * Keeps the app running while a bot is still working after you left it (docs/architecture/app.md "In the background"):
 * Android freezes an app it can't see, and the answer would wait for you to come back. A short service, which the system
 * lets run for about three minutes; a run that takes longer goes on when the app opens again.
 */
public final class Working extends Service {
    private static final String TAG = "divergent";
    private static final String CHANNEL = "working";
    private static final int ID = 2;
    private static final long LIMIT = 3 * 60_000;

    /** What it is wanted for now, and the service once it runs. UI thread, or under the class's lock. */
    private static boolean wanted;
    private static Working running;

    private PowerManager.WakeLock awake;

    /** Starts it, as the app leaves the screen: later Android refuses. Says whether it could. */
    public static synchronized boolean start(Context context, String title, String text, String bot, String channelName) {
        NotificationManager manager = (NotificationManager) context.getSystemService(Context.NOTIFICATION_SERVICE);
        manager.createNotificationChannel(new NotificationChannel(CHANNEL, channelName, NotificationManager.IMPORTANCE_LOW));
        wanted = true;
        try {
            context.startForegroundService(new Intent(context, Working.class).putExtra("title", title).putExtra("text", text).putExtra(Alerts.BOT, bot));
            return true;
        } catch (RuntimeException e) {
            wanted = false;
            Log.w(TAG, "cannot keep working in the background", e);
            return false;
        }
    }

    /** Ends it: nothing is working any more, or the app is back. One that has yet to start ends once it has, since a
     * service the system was asked for must show itself first. */
    public static synchronized void stop() {
        wanted = false;
        if (running != null) running.end();
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        String bot = intent == null ? null : intent.getStringExtra(Alerts.BOT);
        Notification.Builder builder = Alerts.builder(this, CHANNEL, bot == null ? "" : bot, ID)
                .setContentTitle(intent == null ? "" : intent.getStringExtra("title"))
                .setContentText(intent == null ? "" : intent.getStringExtra("text"))
                .setOngoing(true)
                .setCategory(Notification.CATEGORY_PROGRESS)
                .setProgress(0, 0, true);
        if (Build.VERSION.SDK_INT >= 34) startForeground(ID, builder.build(), ServiceInfo.FOREGROUND_SERVICE_TYPE_SHORT_SERVICE);
        else startForeground(ID, builder.build());
        synchronized (Working.class) {
            running = this;
            if (!wanted) {
                end();
                return START_NOT_STICKY;
            }
        }
        if (awake == null) {
            // The screen may go off meanwhile.
            awake = ((PowerManager) getSystemService(Context.POWER_SERVICE)).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "divergent:working");
            awake.acquire(LIMIT);
        }
        return START_NOT_STICKY;
    }

    private void end() {
        stopForeground(STOP_FOREGROUND_REMOVE);
        stopSelf();
    }

    /** The time a short service has is up (Android 14). */
    @Override
    public void onTimeout(int startId) {
        end();
    }

    @Override
    public void onDestroy() {
        synchronized (Working.class) {
            if (running == this) running = null;
        }
        if (awake != null && awake.isHeld()) awake.release();
        super.onDestroy();
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
