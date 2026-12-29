package dev.divergent;

import android.Manifest;
import android.annotation.SuppressLint;
import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.ServiceInfo;
import android.net.ConnectivityManager;
import android.net.Network;
import android.net.Uri;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;
import android.os.SystemClock;
import android.provider.Settings;
import android.util.Log;

import org.json.JSONException;
import org.json.JSONObject;

/**
 * Stays connected to the relay, so that notifications come at once with the app closed too
 * (docs/architecture/devices.md "Notifications"): Android lets only a service that shows itself do that. What comes is
 * sealed; Rust holds the connection and opens it (src/space/collect.rs), and this shows it. The system may start this
 * without the app, after the phone restarted or when it had to end it, so nothing here needs a UI.
 */
public final class Connected extends Service {
    private static final String TAG = "divergent";
    private static final String CHANNEL = "connected";
    private static final String TICK = "dev.divergent.TICK";
    private static final int ID = 3;
    /** While the phone lies still nothing else would notice that a connection died. */
    private static final long EVERY = 10 * 60_000;
    /** Long enough to open and show one, for a phone that would go back to sleep at once. */
    private static final long AWAKE = 10_000;
    /** Long enough to connect and send what is shared ahead of time. */
    private static final long FRESHEN = 30_000;

    private static final String PREFERENCES = "dev.divergent.connected";
    private static final String FOLDER = "folder";
    private static final String NAME = "name";
    private static final String TITLE = "title";
    private static final String AWAY = "away";
    private static final String TEXT = "text";

    private Thread collecting;
    private ConnectivityManager.NetworkCallback network;

    /** Waits for the next thing to show; null once there is nothing to wait for any more. */
    private static native String next(String folder);

    /** A connection that went quiet is opened again; with {@code anew} any. */
    private static native void nudge(boolean anew);

    /** Has what this phone shares ahead of time sent anew if it is due; says whether that began. */
    private static native boolean freshen();

    /** The app was swiped away: from now on what is for this phone is collected here. */
    private static native void swiped();

    /** Ends the wait. */
    private static native void end();

    /**
     * Starts it, and has it start again after a restart of the phone. {@code folder} is where Rust keeps what it needs;
     * the texts are the app's, in its language. Says whether Android allowed it.
     */
    public static boolean start(Context context, String folder, String name, String title, String away, String text) {
        preferences(context).edit().putString(FOLDER, folder).putString(NAME, name).putString(TITLE, title).putString(AWAY, away).putString(TEXT, text).apply();
        return resume(context);
    }

    public static void stop(Context context) {
        preferences(context).edit().clear().apply();
        context.stopService(new Intent(context, Connected.class));
    }

    /** Starts it if it is wanted: Android lets a service start as the phone does, or as the app was updated. */
    static boolean resume(Context context) {
        if (preferences(context).getString(FOLDER, null) == null) return false;
        try {
            context.startForegroundService(new Intent(context, Connected.class));
            return true;
        } catch (RuntimeException e) {
            Log.w(TAG, "cannot stay connected", e);
            return false;
        }
    }

    /** Whether the system lets it go on while the phone lies still. */
    public static boolean unrestricted(Context context) {
        return context.getSystemService(PowerManager.class).isIgnoringBatteryOptimizations(context.getPackageName());
    }

    /** Asks for that, on the system's own prompt. */
    @SuppressLint("BatteryLife") // It is what the app is for, and only asked for when the user presses Allow.
    public static void ask(Context context) {
        Intent ask = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.fromParts("package", context.getPackageName(), null));
        try {
            context.startActivity(ask.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        } catch (RuntimeException e) {
            context.startActivity(new Intent(Settings.ACTION_IGNORE_BATTERY_OPTIMIZATION_SETTINGS).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        }
    }

    @Override
    public int onStartCommand(Intent intent, int flags, int startId) {
        // Each start has to show itself, also one that finds it running.
        show(null);
        if (preferences(this).getString(FOLDER, null) == null) {
            stopSelf();
            return START_NOT_STICKY;
        }
        schedule();
        if (collecting == null) begin();
        else if (intent != null && TICK.equals(intent.getAction())) {
            nudge(false);
            if (freshen()) stayAwake();
        }
        return START_STICKY;
    }

    /** Until the calendar was read and sent; the lock ends by itself. */
    private void stayAwake() {
        PowerManager.WakeLock awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "divergent:sharing");
        awake.setReferenceCounted(false);
        awake.acquire(FRESHEN);
    }

    private void begin() {
        System.loadLibrary("nsh");
        collecting = new Thread(this::collect, "divergent-connected");
        collecting.start();
        network = new ConnectivityManager.NetworkCallback() {
            private Network last;

            @Override
            public void onAvailable(Network now) {
                // The first is the one it starts with.
                boolean other = last != null && !last.equals(now);
                last = now;
                nudge(other);
            }
        };
        getSystemService(ConnectivityManager.class).registerDefaultNetworkCallback(network);
    }

    private void collect() {
        PowerManager.WakeLock awake = getSystemService(PowerManager.class).newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "divergent:notification");
        awake.setReferenceCounted(false);
        String folder = preferences(this).getString(FOLDER, "");
        for (String what = next(folder); what != null; what = next(folder)) {
            // Held into the next call, which tells the relay that this one was shown.
            awake.acquire(AWAKE);
            try {
                JSONObject told = new JSONObject(what);
                JSONObject one = told.optJSONObject("show");
                if (one != null) Alerts.show(this, one.getString("id"), one.getString("title"), one.getString("body"), one.getString("bot"), one.getString("channel"), one.getString("name"), one.getString("priority"));
                else if (told.has("clear")) Alerts.clear(this, told.getString("clear"));
                else if (told.has("connected")) show(told.getBoolean("connected"));
            } catch (JSONException e) {
                Log.w(TAG, "cannot read a notification", e);
            }
        }
        Log.i(TAG, "no longer collecting notifications");
    }

    /** The standing notification, which says whether there is a connection. */
    private void show(Boolean connected) {
        SharedPreferences kept = preferences(this);
        if (connected != null) kept.edit().putBoolean(CHANNEL, connected).apply();
        NotificationManager manager = getSystemService(NotificationManager.class);
        NotificationChannel channel = new NotificationChannel(CHANNEL, kept.getString(NAME, "Connection"), NotificationManager.IMPORTANCE_MIN);
        channel.setShowBadge(false);
        manager.createNotificationChannel(channel);
        Notification standing = Alerts.builder(this, CHANNEL, "", ID)
                .setContentTitle(kept.getString(kept.getBoolean(CHANNEL, true) ? TITLE : AWAY, "Divergent"))
                .setContentText(kept.getString(TEXT, ""))
                .setOngoing(true)
                .setShowWhen(false)
                .setCategory(Notification.CATEGORY_SERVICE)
                .build();
        if (connected != null) {
            if (Build.VERSION.SDK_INT < 33 || checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) == android.content.pm.PackageManager.PERMISSION_GRANTED) manager.notify(ID, standing);
        } else if (Build.VERSION.SDK_INT >= 34) startForeground(ID, standing, ServiceInfo.FOREGROUND_SERVICE_TYPE_SPECIAL_USE);
        else startForeground(ID, standing);
    }

    private PendingIntent tick() {
        return PendingIntent.getService(this, ID, new Intent(TICK, null, this, Connected.class), PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
    }

    private void schedule() {
        getSystemService(AlarmManager.class).setAndAllowWhileIdle(AlarmManager.ELAPSED_REALTIME_WAKEUP, SystemClock.elapsedRealtime() + EVERY, tick());
    }

    @Override
    public void onTaskRemoved(Intent root) {
        if (collecting != null) swiped();
    }

    @Override
    public void onDestroy() {
        getSystemService(AlarmManager.class).cancel(tick());
        if (network != null) getSystemService(ConnectivityManager.class).unregisterNetworkCallback(network);
        if (collecting != null) end();
        super.onDestroy();
    }

    private static SharedPreferences preferences(Context context) {
        return context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE);
    }

    @Override
    public IBinder onBind(Intent intent) {
        return null;
    }
}
