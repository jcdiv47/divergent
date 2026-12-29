// What the agent says to the user in its own words (docs/DESIGN.md "Language"): a text's key and its values, which the
// UI shows in its own language. The model, the logs and errors get the same text in English, from locales/en.json.

import { said as texts } from "../../../locales/en.json";
import { native } from "../host/native.ts";
import { localZone } from "../host/zone.ts";

/** Values the UI writes as its language does: a clock time (`HH:MM`), a day of the week (0 is Sunday), an instant, an
 * interval (`2h`), a list. */
export type SaidValue = string | number | Said | { time: string } | { weekday: number } | { instant: string } | { interval: string } | { list: SaidValue[] };

/** A text of the agent's: one to be translated, one as it is (a name, a command), several lines, or parts of one line. */
export type Said = string | { key: string; values?: Record<string, SaidValue> } | { lines: Said[] } | { parts: Said[] };

type Keys<T> = { [K in keyof T & string]: T[K] extends string ? K : `${K}.${Keys<T[K]>}` }[keyof T & string];
export type SaidKey = Keys<typeof texts>;

export function said(key: SaidKey, values?: Record<string, SaidValue>): Said {
	return values === undefined ? { key } : { key, values };
}

/** Parts of one line, the empty ones left out ("Homelab · daily"). */
export function parts(...all: (Said | undefined | false)[]): Said {
	return { parts: all.filter((p): p is Said => p !== undefined && p !== false && p !== "") };
}

const DAYS = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];

function clock(hhmm: string): string {
	const [h, m] = hhmm.split(":").map(Number) as [number, number];
	return `${h % 12 || 12}:${String(m).padStart(2, "0")} ${h < 12 ? "AM" : "PM"}`;
}

function valueText(value: SaidValue): string {
	if (typeof value === "string" || typeof value === "number") return String(value);
	if ("time" in value) return clock(value.time);
	if ("weekday" in value) return DAYS[value.weekday] ?? "";
	if ("instant" in value) return new Intl.DateTimeFormat("en-US", { timeZone: localZone(), weekday: "short", month: "short", day: "numeric", hour: "numeric", minute: "2-digit" }).format(Date.parse(value.instant));
	if ("interval" in value) return value.interval;
	if ("list" in value) return value.list.map(valueText).join(", ");
	return english(value);
}

/** The text in English, for the model, the logs and errors. */
export function english(text: Said): string {
	if (typeof text === "string") return text;
	if ("lines" in text) return text.lines.map(english).join("\n");
	if ("parts" in text) return text.parts.map(english).join(" · ");
	const found = text.key.split(".").reduce<unknown>((at, name) => (at as Record<string, unknown> | undefined)?.[name], texts);
	if (typeof found !== "string") return text.key;
	return found.replace(/%\{(\w+)\}/g, (pattern, name: string) => (text.values?.[name] === undefined ? pattern : valueText(text.values[name]!)));
}

/** A refusal the user reads: an error whose message is in English, with the text for the UI to translate. */
export class Refusal extends Error {
	readonly said: Said;
	constructor(text: Said) {
		super(english(text));
		this.name = "Refusal";
		this.said = text;
	}
}

export const refuse = (key: SaidKey, values?: Record<string, SaidValue>) => new Refusal(said(key, values));

/** What the UI shows of an error: a refusal's own text, else the message as it is. */
export function saidOf(error: unknown): Said {
	if (error instanceof Refusal) return error.said;
	return error instanceof Error ? error.message : String(error);
}
