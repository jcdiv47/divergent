// What a device shared ahead of time (server.md "Device tools"): its next events, open to-dos and last position, for when
// it isn't there to be asked. One copy per device and kind, replaced whole each time and deleted when sharing ends. It has a
// database of its own, since the runtime store keeps what a document was before for a while.

import { localZone } from "../host/zone.ts";
import { native } from "../host/native.ts";
import { instantOf } from "./schedule.ts";

export const SHAREABLE = ["calendar", "reminders", "location"] as const;
export type Shareable = (typeof SHAREABLE)[number];
/** The reads a copy can answer. */
const GROUP: Record<string, Shareable> = { calendar_list: "calendar", reminders_list: "reminders", location_current: "location" };
const DAY = 86_400_000;
/** The most one copy holds, in characters of JSON. */
export const MOST_SHARED = 512 * 1024;

type Db = { exec: (sql: string) => void; run: (sql: string, params: (string | number)[]) => void; all: (sql: string, params: (string | number)[]) => Record<string, unknown>[] };

export class Shared {
	constructor(private readonly db: Db) {
		db.exec("PRAGMA secure_delete = ON; CREATE TABLE IF NOT EXISTS copies (device TEXT NOT NULL, kind TEXT NOT NULL, at INTEGER NOT NULL, data TEXT NOT NULL, PRIMARY KEY (device, kind))");
	}

	put(device: string, kind: Shareable, at: number, data: unknown): void {
		this.db.run("INSERT OR REPLACE INTO copies (device, kind, at, data) VALUES (?, ?, ?, ?)", [device, kind, at, JSON.stringify(data)]);
	}

	remove(device: string, kind: Shareable): void {
		this.db.run("DELETE FROM copies WHERE device = ? AND kind = ?", [device, kind]);
	}

	/** Keeps only the copies that are still wanted. */
	keepOnly(wanted: (device: string, kind: string) => boolean): void {
		for (const { device, kind } of this.db.all("SELECT device, kind FROM copies", [])) if (!wanted(String(device), String(kind))) this.remove(String(device), kind as Shareable);
	}

	/** When each device last shared what. */
	times(): Record<string, Record<string, number>> {
		const times: Record<string, Record<string, number>> = {};
		for (const { device, kind, at } of this.db.all("SELECT device, kind, at FROM copies", [])) (times[String(device)] ??= {})[String(kind)] = Number(at);
		return times;
	}

	/** Answers a read from the newest copy there is; undefined when none can. */
	answer(tool: string, args: Record<string, unknown>): { deviceId: string; at: number; result: Record<string, unknown> } | undefined {
		const kind = GROUP[tool];
		if (kind === undefined) return undefined;
		const [row] = this.db.all("SELECT device, at, data FROM copies WHERE kind = ? ORDER BY at DESC LIMIT 1", [kind]);
		if (row === undefined) return undefined;
		const data = JSON.parse(String(row.data)) as Record<string, unknown>;
		const result = kind === "calendar" ? events(data, args) : kind === "reminders" ? todos(data, args) : data;
		return result && { deviceId: String(row.device), at: Number(row.at), result };
	}
}

const localDay = (epoch: number): string => new Date(epoch + native.zoneOffset(localZone(), epoch) * 60_000).toISOString().slice(0, 10);
function midnight(day: string, after = 0): number {
	const [y, m, d] = day.split("-").map(Number) as [number, number, number];
	return instantOf(y, m - 1, d + after, 0, 0, localZone());
}

/** A time as the tools take it, as an instant: one with an offset, a local one, or a day, which begins it (`after`: ends). */
function moment(value: unknown, after = 0): number | undefined {
	const text = String(value ?? "").trim();
	if (!text) return undefined;
	if (/^\d{4}-\d\d-\d\d$/.test(text)) return midnight(text, after);
	const local = /^(\d{4})-(\d\d)-(\d\d)[T ](\d\d):(\d\d)(?::\d\d(?:\.\d+)?)?$/.exec(text);
	const [y, m, d, h, min] = (local ?? []).slice(1, 6).map(Number) as [number, number, number, number, number];
	const at = local ? instantOf(y, m - 1, d, h, min, localZone()) : Date.parse(text);
	return Number.isFinite(at) ? at : undefined;
}

type Row = { start?: string; end?: string; due?: string; list?: string };

function events(data: Record<string, unknown>, args: Record<string, unknown>): Record<string, unknown> | undefined {
	const from = moment(args.from) ?? Date.now();
	const to = moment(args.to, 1) ?? midnight(localDay(from), 7);
	const [first, last] = [moment(data.from) ?? 0, moment(data.to, 1) ?? 0];
	// Beyond what was shared, an empty list would say that there is nothing.
	if (to <= from || from >= last || to <= first) return undefined;
	const found = ((data.events ?? []) as Row[]).filter((e) => (moment(e.start) ?? 0) < to && (moment(e.end, 1) ?? 0) > from);
	return { ...data, events: found, ...(from < first || to > last ? { covers: `only ${String(data.from)} to ${String(data.to)}` } : {}) };
}

function todos(data: Record<string, unknown>, args: Record<string, unknown>): Record<string, unknown> | undefined {
	// Only the open ones are shared.
	if (args.completed === true) return undefined;
	const before = moment(args.due_before, 1);
	const list = String(args.list ?? "").toLowerCase();
	return { ...data, todos: ((data.todos ?? []) as Row[]).filter((t) => (!list || t.list?.toLowerCase() === list) && (before === undefined || (t.due !== undefined && (moment(t.due) ?? Infinity) < before))) };
}
