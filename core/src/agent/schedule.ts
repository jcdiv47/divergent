// Routine triggers: one time, an interval, or a clock time on some weekdays, computed in the routine's time zone.

import { native } from "../host/native.ts";
import type { Trigger } from "./state.ts";

const UNIT: Record<string, number> = { m: 60_000, h: 3_600_000, d: 86_400_000, w: 7 * 86_400_000 };

export function parseInterval(text: string): number | undefined {
	const m = /^\s*(\d+(?:\.\d+)?)\s*(m|min|h|hr|d|day|w|wk)s?\s*$/i.exec(text);
	if (m === null) return undefined;
	const unit = m[2]!.toLowerCase()[0]!;
	return Number(m[1]) * UNIT[unit]!;
}

export function parseTrigger(input: { at?: string; every?: string; time?: string; days?: number[]; event?: { source?: string; filter?: Record<string, unknown> } }): Trigger | string {
	if (input.event) {
		const source = String(input.event.source ?? "");
		if (!/^[A-Za-z0-9_-]{1,64}$/.test(source)) return "Give the event source as 1–64 letters, digits, underscores or hyphens";
		const filter: Record<string, string> = {};
		for (const [k, v] of Object.entries(input.event.filter ?? {})) {
			if (typeof v !== "string" && typeof v !== "number" && typeof v !== "boolean") return `The filter compares top-level fields with text values; ${k} isn't one`;
			filter[k] = String(v);
		}
		return Object.keys(filter).length ? { kind: "event", source, filter } : { kind: "event", source };
	}
	if (input.at) {
		const t = Date.parse(input.at);
		if (!Number.isFinite(t)) return `Can't read the time ${input.at}; use ISO 8601 like 2026-12-20T17:00:00+08:00`;
		return { kind: "at", at: new Date(t).toISOString() };
	}
	if (input.time) {
		if (!/^\d{1,2}:\d{2}$/.test(input.time)) return "Give the time as HH:MM";
		const days = input.days?.filter((d) => Number.isInteger(d) && d >= 0 && d <= 6);
		// Stored documents are strict JSON: an absent field is left out, never `undefined`.
		return days?.length ? { kind: "cron", time: input.time.padStart(5, "0"), days } : { kind: "cron", time: input.time.padStart(5, "0") };
	}
	if (input.every) {
		const ms = parseInterval(input.every);
		if (ms === undefined || ms < 60_000) return "Give the interval like 30m, 2h, 1d or 1w (at least a minute)";
		return { kind: "every", every: input.every };
	}
	return "Give `at` for one time, `time` (and `days`) for a clock time, or `every` for an interval";
}

/** Wall-clock parts of an instant in a zone. */
function partsIn(epoch: number, tz: string): { y: number; mo: number; d: number; h: number; mi: number; dow: number } {
	const offset = native.zoneOffset(tz, epoch);
	const local = new Date(epoch + offset * 60_000);
	return { y: local.getUTCFullYear(), mo: local.getUTCMonth(), d: local.getUTCDate(), h: local.getUTCHours(), mi: local.getUTCMinutes(), dow: local.getUTCDay() };
}

/** The instant of a wall-clock time in a zone (two passes settle a DST change). */
function instantOf(y: number, mo: number, d: number, h: number, mi: number, tz: string): number {
	const guess = Date.UTC(y, mo, d, h, mi);
	let t = guess - native.zoneOffset(tz, guess) * 60_000;
	t = guess - native.zoneOffset(tz, t) * 60_000;
	return t;
}

/** The next time `trigger` is due strictly after `after`, or undefined when it never is again. */
export function nextDue(trigger: Trigger, tz: string, after: number, lastAt?: number): number | undefined {
	if (trigger.kind === "event") return undefined;
	if (trigger.kind === "at") {
		const t = Date.parse(trigger.at);
		return t > (lastAt ?? -Infinity) && (lastAt === undefined || t > lastAt) ? t : undefined;
	}
	if (trigger.kind === "every") {
		const ms = parseInterval(trigger.every) ?? 86_400_000;
		const base = lastAt ?? after;
		return Math.max(base + ms, after + 1000);
	}
	if (trigger.kind !== "cron") return undefined;
	const [hh, mm] = trigger.time.split(":").map(Number) as [number, number];
	const now = partsIn(after, tz);
	for (let offset = 0; offset < 9; offset++) {
		const day = new Date(Date.UTC(now.y, now.mo, now.d + offset));
		const t = instantOf(day.getUTCFullYear(), day.getUTCMonth(), day.getUTCDate(), hh, mm, tz);
		if (t <= after) continue;
		if (trigger.days && !trigger.days.includes(day.getUTCDay())) continue;
		return t;
	}
	return undefined;
}

const DAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

function clock(hhmm: string): string {
	const [h, m] = hhmm.split(":").map(Number) as [number, number];
	return `${h % 12 || 12}:${String(m).padStart(2, "0")} ${h < 12 ? "AM" : "PM"}`;
}

/** Whether an event payload passes a routine's filter: each named top-level field equals its text value. */
export function matchesEvent(trigger: Trigger, source: string, payload: Record<string, unknown>): boolean {
	if (trigger.kind !== "event" || trigger.source !== source) return false;
	return Object.entries(trigger.filter ?? {}).every(([k, v]) => {
		const field = payload[k];
		return (typeof field === "string" || typeof field === "number" || typeof field === "boolean") && String(field) === v;
	});
}

export function describeTrigger(trigger: Trigger): string {
	if (trigger.kind === "at") {
		const tz = native.localTimeZone();
		return new Intl.DateTimeFormat("en-US", { timeZone: tz, weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(Date.parse(trigger.at));
	}
	if (trigger.kind === "every") return `Every ${trigger.every}`;
	if (trigger.kind === "event") {
		const filter = Object.entries(trigger.filter ?? {}).map(([k, v]) => `${k} = ${v}`).join(", ");
		return `When a ${trigger.source} event arrives${filter ? ` with ${filter}` : ""}`;
	}
	if (!trigger.days || trigger.days.length === 7) return `Daily at ${clock(trigger.time)}`;
	const days = [...trigger.days].sort();
	if (days.join() === "1,2,3,4,5") return `Weekdays at ${clock(trigger.time)}`;
	if (days.join() === "0,6") return `Weekends at ${clock(trigger.time)}`;
	return `${days.map((d) => DAY_NAMES[d]).join(", ")} at ${clock(trigger.time)}`;
}
