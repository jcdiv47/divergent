package dev.divergent;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.provider.AlarmClock;

/** Has the phone's own clock app set an alarm, or dismiss one (docs/architecture/capabilities.md "Device tools"). */
public final class Clock {
    private Clock() {}

    /** Whether the app is on screen: Android lets no other start the clock. */
    public static boolean onScreen() {
        ActivityManager.RunningAppProcessInfo state = new ActivityManager.RunningAppProcessInfo();
        ActivityManager.getMyMemoryState(state);
        return state.importance <= ActivityManager.RunningAppProcessInfo.IMPORTANCE_FOREGROUND;
    }

    /** At the next time the clock shows this. False when the phone has no clock that takes it. */
    public static boolean set(Context context, String title, int hour, int minute) {
        return start(context, new Intent(AlarmClock.ACTION_SET_ALARM)
                .putExtra(AlarmClock.EXTRA_MESSAGE, title)
                .putExtra(AlarmClock.EXTRA_HOUR, hour)
                .putExtra(AlarmClock.EXTRA_MINUTES, minute)
                .putExtra(AlarmClock.EXTRA_SKIP_UI, true));
    }

    public static boolean dismiss(Context context, String title) {
        return start(context, new Intent(AlarmClock.ACTION_DISMISS_ALARM)
                .putExtra(AlarmClock.EXTRA_ALARM_SEARCH_MODE, AlarmClock.ALARM_SEARCH_MODE_LABEL)
                .putExtra(AlarmClock.EXTRA_MESSAGE, title));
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
