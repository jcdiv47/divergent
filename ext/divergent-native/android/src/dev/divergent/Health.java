package dev.divergent;

import android.content.Context;
import android.health.connect.AggregateRecordsGroupedByPeriodResponse;
import android.health.connect.AggregateRecordsRequest;
import android.health.connect.HealthConnectException;
import android.health.connect.HealthConnectManager;
import android.health.connect.LocalTimeRangeFilter;
import android.health.connect.ReadRecordsRequestUsingFilters;
import android.health.connect.ReadRecordsResponse;
import android.health.connect.TimeInstantRangeFilter;
import android.health.connect.datatypes.ActiveCaloriesBurnedRecord;
import android.health.connect.datatypes.AggregationType;
import android.health.connect.datatypes.DistanceRecord;
import android.health.connect.datatypes.ExerciseSessionRecord;
import android.health.connect.datatypes.FloorsClimbedRecord;
import android.health.connect.datatypes.HeartRateRecord;
import android.health.connect.datatypes.RestingHeartRateRecord;
import android.health.connect.datatypes.SleepSessionRecord;
import android.health.connect.datatypes.StepsRecord;
import android.health.connect.datatypes.WeightRecord;
import android.health.connect.datatypes.units.Energy;
import android.health.connect.datatypes.units.Length;
import android.health.connect.datatypes.units.Mass;
import android.os.OutcomeReceiver;
import java.time.Instant;
import java.time.LocalDate;
import java.time.Period;
import java.util.List;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.TimeUnit;
import java.util.function.Consumer;
import org.json.JSONArray;
import org.json.JSONException;

/**
 * Health Connect (docs/architecture/capabilities.md "Device tools"), read only, as Android has it from 14 on: a day's total or
 * average of one metric, and when the person slept. What is asked for and what is made of it, src/health.rs decides.
 */
public final class Health {
    private static final int PAGE = 1000;

    private Health() {}

    private static <T> T await(Consumer<OutcomeReceiver<T, HealthConnectException>> ask) throws Exception {
        CompletableFuture<T> answer = new CompletableFuture<>();
        ask.accept(new OutcomeReceiver<T, HealthConnectException>() {
            @Override
            public void onResult(T result) {
                answer.complete(result);
            }

            @Override
            public void onError(HealthConnectException error) {
                answer.completeExceptionally(error);
            }
        });
        return answer.get(30, TimeUnit.SECONDS);
    }

    /** {@code [day, value]} for each day from {@code first} up to {@code after} that has one, as JSON. */
    public static String days(Context context, String metric, String first, String after) throws Exception {
        switch (metric) {
            case "steps":
                return grouped(context, StepsRecord.STEPS_COUNT_TOTAL, first, after);
            case "flights":
                return grouped(context, FloorsClimbedRecord.FLOORS_CLIMBED_TOTAL, first, after);
            case "distance":
                return grouped(context, DistanceRecord.DISTANCE_TOTAL, first, after);
            case "active_energy":
                return grouped(context, ActiveCaloriesBurnedRecord.ACTIVE_CALORIES_TOTAL, first, after);
            case "exercise":
                return grouped(context, ExerciseSessionRecord.EXERCISE_DURATION_TOTAL, first, after);
            case "heart_rate":
                return grouped(context, HeartRateRecord.BPM_AVG, first, after);
            case "resting_heart_rate":
                return grouped(context, RestingHeartRateRecord.BPM_AVG, first, after);
            case "weight":
                return grouped(context, WeightRecord.WEIGHT_AVG, first, after);
            default:
                throw new IllegalArgumentException(metric);
        }
    }

    private static <T> String grouped(Context context, AggregationType<T> type, String first, String after) throws Exception {
        LocalTimeRangeFilter when = new LocalTimeRangeFilter.Builder()
                .setStartTime(LocalDate.parse(first).atStartOfDay())
                .setEndTime(LocalDate.parse(after).atStartOfDay())
                .build();
        AggregateRecordsRequest<T> request = new AggregateRecordsRequest.Builder<T>(when).addAggregationType(type).build();
        HealthConnectManager health = context.getSystemService(HealthConnectManager.class);
        List<AggregateRecordsGroupedByPeriodResponse<T>> groups =
                await(answer -> health.aggregateGroupByPeriod(request, Period.ofDays(1), Runnable::run, answer));
        JSONArray days = new JSONArray();
        for (AggregateRecordsGroupedByPeriodResponse<T> group : groups) {
            T value = group.get(type);
            if (value != null) days.put(new JSONArray().put(group.getStartTime().toLocalDate().toString()).put(number(value)));
        }
        return days.toString();
    }

    /** In the metric's own unit; a time stays in ms. */
    private static double number(Object value) {
        if (value instanceof Length) return ((Length) value).getInMeters() / 1000;
        if (value instanceof Energy) return ((Energy) value).getInCalories() / 1000;
        if (value instanceof Mass) return ((Mass) value).getInGrams() / 1000;
        return ((Number) value).doubleValue();
    }

    /** {@code [from, to]} in ms for each stretch of sleep that began between the two, as JSON. */
    public static String slept(Context context, long from, long to) throws Exception {
        HealthConnectManager health = context.getSystemService(HealthConnectManager.class);
        TimeInstantRangeFilter when = new TimeInstantRangeFilter.Builder()
                .setStartTime(Instant.ofEpochMilli(from))
                .setEndTime(Instant.ofEpochMilli(to))
                .build();
        JSONArray slept = new JSONArray();
        long page = -1;
        do {
            ReadRecordsRequestUsingFilters.Builder<SleepSessionRecord> request =
                    new ReadRecordsRequestUsingFilters.Builder<>(SleepSessionRecord.class).setTimeRangeFilter(when).setPageSize(PAGE);
            // A page carries the order of the one before.
            if (page == -1) request.setAscending(true);
            else request.setPageToken(page);
            ReadRecordsResponse<SleepSessionRecord> found = await(answer -> health.readRecords(request.build(), Runnable::run, answer));
            for (SleepSessionRecord night : found.getRecords()) add(slept, night);
            page = found.getNextPageToken();
        } while (page != -1);
        return slept.toString();
    }

    private static void add(JSONArray slept, SleepSessionRecord night) throws JSONException {
        if (night.getStages().isEmpty()) {
            slept.put(span(night.getStartTime(), night.getEndTime()));
            return;
        }
        for (SleepSessionRecord.Stage stage : night.getStages()) {
            switch (stage.getType()) {
                case SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING:
                case SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_LIGHT:
                case SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_DEEP:
                case SleepSessionRecord.StageType.STAGE_TYPE_SLEEPING_REM:
                    slept.put(span(stage.getStartTime(), stage.getEndTime()));
                    break;
                default:
            }
        }
    }

    private static JSONArray span(Instant from, Instant to) {
        return new JSONArray().put(from.toEpochMilli()).put(to.toEpochMilli());
    }
}
