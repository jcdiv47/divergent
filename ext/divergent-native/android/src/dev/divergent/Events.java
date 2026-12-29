package dev.divergent;

import android.content.ContentResolver;
import android.content.ContentUris;
import android.content.ContentValues;
import android.content.Context;
import android.database.Cursor;
import android.net.Uri;
import android.provider.CalendarContract;
import java.util.TimeZone;
import org.json.JSONArray;
import org.json.JSONException;
import org.json.JSONObject;

/**
 * The calendars on this device, as Rust asks for them (src/calendar/android.rs). It only moves rows: what may be read or
 * changed is decided there. Times are in ms; of an event that takes whole days they are midnights in UTC, the last one
 * after its end, as the system keeps them.
 */
public final class Events {
    private static final String[] OF_EVENT = {
        CalendarContract.Events.TITLE, CalendarContract.Events.ALL_DAY, CalendarContract.Events.CALENDAR_DISPLAY_NAME,
        CalendarContract.Events.ACCOUNT_NAME, CalendarContract.Events.EVENT_LOCATION, CalendarContract.Events.DESCRIPTION,
        CalendarContract.Events.RRULE, CalendarContract.Events.RDATE, CalendarContract.Events.ORIGINAL_ID,
        CalendarContract.Events.ORGANIZER, CalendarContract.Events.OWNER_ACCOUNT, CalendarContract.Events.CALENDAR_ACCESS_LEVEL,
    };

    private Events() {}

    /** Seconds east of UTC here at an instant. */
    public static long offset(long at) {
        return TimeZone.getDefault().getOffset(at) / 1000;
    }

    public static String list(Context context, long from, long to) throws JSONException {
        Uri.Builder at = CalendarContract.Instances.CONTENT_URI.buildUpon();
        ContentUris.appendId(at, from);
        ContentUris.appendId(at, to);
        JSONArray found = new JSONArray();
        try (Cursor rows = context.getContentResolver().query(at.build(), with(CalendarContract.Instances.EVENT_ID, CalendarContract.Instances.BEGIN, CalendarContract.Instances.END), CalendarContract.Instances.VISIBLE + "=1", null, CalendarContract.Instances.BEGIN)) {
            // More than a list holds, so that it can say there are more.
            while (rows != null && rows.moveToNext() && found.length() < 300) found.put(event(context.getContentResolver(), rows));
        }
        return found.toString();
    }

    /** The event, or an empty text. */
    public static String get(Context context, long id) throws JSONException {
        Uri at = ContentUris.withAppendedId(CalendarContract.Events.CONTENT_URI, id);
        try (Cursor rows = context.getContentResolver().query(at, with(CalendarContract.Events._ID, CalendarContract.Events.DTSTART, CalendarContract.Events.DTEND), CalendarContract.Events.DELETED + "=0", null, null)) {
            return rows != null && rows.moveToFirst() ? event(context.getContentResolver(), rows).toString() : "";
        }
    }

    /** The calendars that take new events, the person's main one first: `[{ id, name }]`. */
    public static String calendars(Context context) throws JSONException {
        JSONArray found = new JSONArray();
        String order = CalendarContract.Calendars.IS_PRIMARY + " DESC, " + CalendarContract.Calendars._ID;
        String which = CalendarContract.Calendars.VISIBLE + "=1 AND " + CalendarContract.Calendars.CALENDAR_ACCESS_LEVEL + ">=" + CalendarContract.Calendars.CAL_ACCESS_CONTRIBUTOR;
        try (Cursor rows = context.getContentResolver().query(CalendarContract.Calendars.CONTENT_URI, new String[] {CalendarContract.Calendars._ID, CalendarContract.Calendars.CALENDAR_DISPLAY_NAME}, which, null, order)) {
            while (rows != null && rows.moveToNext()) found.put(new JSONObject().put("id", rows.getLong(0)).put("name", text(rows, 1)));
        }
        return found.toString();
    }

    /** Adds an event to a calendar. Resolves its ID, or -1. */
    public static long add(Context context, long calendar, String fields) throws JSONException {
        ContentValues values = values(new JSONObject(fields));
        values.put(CalendarContract.Events.CALENDAR_ID, calendar);
        Uri made = context.getContentResolver().insert(CalendarContract.Events.CONTENT_URI, values);
        return made == null ? -1 : ContentUris.parseId(made);
    }

    /** Changes the fields that are given. Whether there was such an event. */
    public static boolean change(Context context, long id, String fields) throws JSONException {
        return context.getContentResolver().update(ContentUris.withAppendedId(CalendarContract.Events.CONTENT_URI, id), values(new JSONObject(fields)), null, null) == 1;
    }

    private static String[] with(String id, String start, String end) {
        String[] all = new String[OF_EVENT.length + 3];
        all[0] = id;
        all[1] = start;
        all[2] = end;
        System.arraycopy(OF_EVENT, 0, all, 3, OF_EVENT.length);
        return all;
    }

    private static String text(Cursor row, int column) {
        String text = row.getString(column);
        return text == null ? "" : text;
    }

    private static JSONObject event(ContentResolver from, Cursor row) throws JSONException {
        long id = row.getLong(0);
        String organizer = text(row, 12);
        String owner = text(row, 13);
        int access = row.getInt(14);
        return new JSONObject()
                .put("id", Long.toString(id))
                .put("start", row.getLong(1))
                .put("end", row.isNull(2) ? row.getLong(1) : row.getLong(2))
                .put("title", text(row, 3))
                .put("allDay", row.getInt(4) == 1)
                .put("calendar", text(row, 5))
                .put("account", text(row, 6))
                .put("location", text(row, 7))
                .put("notes", text(row, 8))
                .put("recurring", !text(row, 9).isEmpty() || !text(row, 10).isEmpty() || !text(row, 11).isEmpty())
                .put("attendees", invited(from, id, owner))
                .put("others", !organizer.isEmpty() && !organizer.equalsIgnoreCase(owner))
                .put("writable", access >= CalendarContract.Calendars.CAL_ACCESS_CONTRIBUTOR)
                .put("followed", access < CalendarContract.Calendars.CAL_ACCESS_CONTRIBUTOR);
    }

    /** Whether anybody but the calendar's owner is invited. */
    private static boolean invited(ContentResolver from, long id, String owner) {
        try (Cursor rows = CalendarContract.Attendees.query(from, id, new String[] {CalendarContract.Attendees.ATTENDEE_EMAIL})) {
            while (rows != null && rows.moveToNext()) if (!text(rows, 0).equalsIgnoreCase(owner)) return true;
        }
        return false;
    }

    private static ContentValues values(JSONObject fields) throws JSONException {
        ContentValues values = new ContentValues();
        if (fields.has("title")) values.put(CalendarContract.Events.TITLE, fields.getString("title"));
        if (fields.has("location")) values.put(CalendarContract.Events.EVENT_LOCATION, fields.getString("location"));
        if (fields.has("notes")) values.put(CalendarContract.Events.DESCRIPTION, fields.getString("notes"));
        if (fields.has("start")) {
            boolean allDay = fields.getBoolean("allDay");
            values.put(CalendarContract.Events.DTSTART, fields.getLong("start"));
            values.put(CalendarContract.Events.DTEND, fields.getLong("end"));
            values.put(CalendarContract.Events.ALL_DAY, allDay ? 1 : 0);
            values.put(CalendarContract.Events.EVENT_TIMEZONE, allDay ? "UTC" : TimeZone.getDefault().getID());
        }
        return values;
    }
}
