package dev.divergent;

import android.app.AlarmManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.content.BroadcastReceiver;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.graphics.drawable.Icon;
import android.net.Uri;
import android.os.Build;
import android.service.notification.StatusBarNotification;
import android.util.Log;

import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * Divergent's notifications on Android, and the alarms that show a reminder on time whether or not the app runs
 * (docs/architecture/host.md "Reminders"). Only the system can start a receiver, which Rust can't define, so this is
 * Java; Rust calls {@link #show} and {@link #mirror} (src/reminders.rs).
 *
 * <p>The reminders to come are kept in the app's private storage, so they are set again after the phone restarts or the
 * app is updated, when Android has dropped its alarms. Each is a JSON object: {@code id}, {@code at} (ms since the
 * epoch), {@code title}, {@code body}, {@code bot}.
 */
public final class Alerts extends BroadcastReceiver {
    private static final String TAG = "divergent";
    private static final String FIRE = "dev.divergent.REMINDER";
    private static final String PREFERENCES = "dev.divergent.alerts";
    private static final String MIRROR = "reminders";
    private static final String CHANNEL_NAME = "reminders.channel";
    /** The channel of reminders, whose name the app gives in its language. */
    private static final String REMINDERS = "reminders";
    /** What the activity is opened with: the bot whose Thread the notification is about. */
    static final String BOT = "dev.divergent.bot";
    /** The id of every notification; the alert's own is its tag. */
    private static final int ID = 1;

    @Override
    public void onReceive(Context context, Intent intent) {
        String action = intent.getAction();
        if (FIRE.equals(action)) {
            Uri data = intent.getData();
            if (data != null) fire(context, data.getSchemeSpecificPart());
        } else {
            // The phone restarted, the app was updated, or exact alarms were allowed: Android has none of ours now.
            restore(context);
            Connected.resume(context);
        }
    }

    /**
     * Shows a notification in {@code channel}, making it first under {@code name}. {@code priority} is {@code high} (it
     * comes over what is on screen), {@code quiet} (no sound) or neither. Pressing it opens the app with {@code bot}. False
     * when notifications are off.
     */
    public static boolean show(Context context, String id, String title, String body, String bot, String channel, String name, String priority) {
        NotificationManager manager = (NotificationManager) context.getSystemService(Context.NOTIFICATION_SERVICE);
        if (!manager.areNotificationsEnabled()) return false;
        // Making a channel again only renames it, as when the app's language changes.
        int importance = priority.equals("high") ? NotificationManager.IMPORTANCE_HIGH : priority.equals("quiet") ? NotificationManager.IMPORTANCE_LOW : NotificationManager.IMPORTANCE_DEFAULT;
        manager.createNotificationChannel(new NotificationChannel(channel, name, importance));
        Notification.Builder builder = builder(context, channel, bot, id.hashCode())
                .setContentTitle(title)
                .setContentText(body)
                // Opened out, all of it.
                .setStyle(new Notification.BigTextStyle().bigText(body))
                .setAutoCancel(true)
                // The same one from the relay and by an alarm sounds once.
                .setOnlyAlertOnce(true)
                .setShowWhen(true)
                .setCategory(REMINDERS.equals(channel) ? Notification.CATEGORY_REMINDER : Notification.CATEGORY_MESSAGE);
        try {
            manager.notify(id, ID, builder.build());
            return true;
        } catch (RuntimeException e) {
            Log.w(TAG, "cannot show a notification", e);
            return false;
        }
    }

    /** One with the app's mark, which opens the app with {@code bot}; {@code request} tells what it opens from another's. */
    static Notification.Builder builder(Context context, String channel, String bot, int request) {
        Notification.Builder builder = new Notification.Builder(context, channel).setColor(0xff0088ff);
        builder.getExtras().putString(BOT, bot);
        int mark = context.getResources().getIdentifier("ic_notification", "drawable", context.getPackageName());
        if (mark != 0) builder.setSmallIcon(Icon.createWithResource(context, mark));
        else builder.setSmallIcon(android.R.drawable.ic_dialog_info);
        Intent open = context.getPackageManager().getLaunchIntentForPackage(context.getPackageName());
        if (open != null) {
            open.addFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP).putExtra(BOT, bot);
            builder.setContentIntent(PendingIntent.getActivity(context, request, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE));
        }
        return builder;
    }

    /** Takes away the notifications {@code bot} has showing: its Thread is on screen. */
    public static void clear(Context context, String bot) {
        NotificationManager manager = (NotificationManager) context.getSystemService(Context.NOTIFICATION_SERVICE);
        for (StatusBarNotification shown : manager.getActiveNotifications()) {
            if (shown.getId() == ID && bot.equals(shown.getNotification().extras.getString(BOT))) manager.cancel(shown.getTag(), ID);
        }
    }

    /**
     * Replaces the reminders to come with {@code json}, an array of them, and sets an alarm for each. One that was due
     * and whose alarm has yet to go off is shown now: the agent posts a reminder and drops it from its list at the moment
     * the alarm is for. Returns how many alarms are set.
     */
    public static synchronized int mirror(Context context, String json, String name) throws JSONException {
        SharedPreferences kept = preferences(context);
        JSONArray before = read(kept);
        JSONArray next = new JSONArray(json);
        kept.edit().putString(CHANNEL_NAME, name).apply();
        long now = System.currentTimeMillis();
        for (int i = 0; i < before.length(); i++) {
            JSONObject reminder = before.getJSONObject(i);
            String id = reminder.getString("id");
            boolean due = reminder.getLong("at") <= now;
            if (due || !has(next, id)) alarms(context).cancel(pending(context, id));
            if (due) show(context, reminder, name);
        }
        // One that is due and wasn't waiting has been shown: the agent's list still has it until it posts the card.
        JSONArray coming = new JSONArray();
        for (int i = 0; i < next.length(); i++) if (next.getJSONObject(i).getLong("at") > now) coming.put(next.getJSONObject(i));
        return schedule(context, coming, name, now);
    }

    /** A reminder's alarm went off: shows it, once. */
    private static synchronized void fire(Context context, String id) {
        SharedPreferences kept = preferences(context);
        try {
            JSONArray rest = new JSONArray();
            JSONArray all = read(kept);
            for (int i = 0; i < all.length(); i++) {
                JSONObject reminder = all.getJSONObject(i);
                if (reminder.getString("id").equals(id)) show(context, reminder, kept.getString(CHANNEL_NAME, "Reminders"));
                else rest.put(reminder);
            }
            kept.edit().putString(MIRROR, rest.toString()).commit();
        } catch (JSONException e) {
            Log.w(TAG, "cannot read the reminders", e);
        }
    }

    /** Sets the kept reminders' alarms again, and shows those that came due meanwhile (the phone was off). */
    private static synchronized void restore(Context context) {
        SharedPreferences kept = preferences(context);
        try {
            schedule(context, read(kept), kept.getString(CHANNEL_NAME, "Reminders"), System.currentTimeMillis());
        } catch (JSONException e) {
            Log.w(TAG, "cannot read the reminders", e);
        }
    }

    /** Keeps {@code reminders}, with an alarm for each to come; one that is due is shown. */
    private static int schedule(Context context, JSONArray reminders, String name, long now) throws JSONException {
        AlarmManager alarms = alarms(context);
        boolean exact = Build.VERSION.SDK_INT < 31 || alarms.canScheduleExactAlarms();
        JSONArray coming = new JSONArray();
        for (int i = 0; i < reminders.length(); i++) {
            JSONObject reminder = reminders.getJSONObject(i);
            long at = reminder.getLong("at");
            if (at <= now) {
                show(context, reminder, name);
                continue;
            }
            PendingIntent alarm = pending(context, reminder.getString("id"));
            if (exact) alarms.setExactAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, alarm);
            else alarms.setAndAllowWhileIdle(AlarmManager.RTC_WAKEUP, at, alarm);
            coming.put(reminder);
        }
        preferences(context).edit().putString(MIRROR, coming.toString()).commit();
        return coming.length();
    }

    private static void show(Context context, JSONObject reminder, String name) throws JSONException {
        show(context, "reminder:" + reminder.getString("id"), reminder.getString("title"), reminder.getString("body"), reminder.optString("bot"), REMINDERS, name, "high");
    }

    private static PendingIntent pending(Context context, String id) {
        // The data tells one reminder's alarm from another's.
        Intent intent = new Intent(FIRE, Uri.fromParts("divergent-reminder", id, null), context, Alerts.class);
        return PendingIntent.getBroadcast(context, 0, intent, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
    }

    private static boolean has(JSONArray reminders, String id) throws JSONException {
        for (int i = 0; i < reminders.length(); i++) if (reminders.getJSONObject(i).getString("id").equals(id)) return true;
        return false;
    }

    private static JSONArray read(SharedPreferences kept) throws JSONException {
        return new JSONArray(kept.getString(MIRROR, "[]"));
    }

    private static SharedPreferences preferences(Context context) {
        return context.getSharedPreferences(PREFERENCES, Context.MODE_PRIVATE);
    }

    private static AlarmManager alarms(Context context) {
        return (AlarmManager) context.getSystemService(Context.ALARM_SERVICE);
    }
}
