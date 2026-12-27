// QuickJS has no `Intl`. This polyfill covers what the core and its packages use: `DateTimeFormat` in en-US and
// en-CA shapes for any IANA zone (offsets from the host's `zoneOffset`, backed by the system's time zone database),
// a word and grapheme `Segmenter`, and plain `NumberFormat`, `PluralRules` and `Collator`. Anything else throws.

import { native } from "./native.ts";
import { localZone as theirZone } from "./zone.ts";

const g = globalThis as Record<string, unknown>;

type DateOptions = {
	timeZone?: string;
	year?: "numeric" | "2-digit";
	month?: "numeric" | "2-digit" | "short" | "long" | "narrow";
	day?: "numeric" | "2-digit";
	weekday?: "short" | "long" | "narrow";
	hour?: "numeric" | "2-digit";
	minute?: "numeric" | "2-digit";
	second?: "numeric" | "2-digit";
	hour12?: boolean;
	hourCycle?: "h11" | "h12" | "h23" | "h24";
	timeZoneName?: "short" | "long" | "shortOffset" | "longOffset";
	dateStyle?: "full" | "long" | "medium" | "short";
	timeStyle?: "full" | "long" | "medium" | "short";
	era?: string;
	fractionalSecondDigits?: number;
};

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
const WEEKDAYS = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];

function localZone(): string {
	try {
		return theirZone();
	} catch {
		return "UTC";
	}
}

function offsetMinutes(zone: string, epoch: number): number {
	if (zone === "UTC" || zone === "Etc/UTC" || zone === "GMT") return 0;
	return native.zoneOffset(zone, epoch);
}

function pad(n: number, width = 2): string {
	return String(n).padStart(width, "0");
}

function gmt(offset: number): string {
	if (offset === 0) return "GMT";
	const sign = offset > 0 ? "+" : "-";
	const abs = Math.abs(offset);
	const h = Math.floor(abs / 60);
	const m = abs % 60;
	return `GMT${sign}${h}${m ? `:${pad(m)}` : ""}`;
}

class DateTimeFormatPolyfill {
	readonly #locale: string;
	readonly #options: DateOptions;
	readonly #zone: string;

	constructor(locales?: string | string[], options: DateOptions = {}) {
		const locale = Array.isArray(locales) ? locales[0] : locales;
		this.#locale = locale === "en-CA" ? "en-CA" : "en-US";
		this.#zone = options.timeZone ?? localZone();
		const o = { ...options };
		if (o.dateStyle !== undefined || o.timeStyle !== undefined) {
			if (o.dateStyle === "full") Object.assign(o, { weekday: "long", year: "numeric", month: "long", day: "numeric" });
			else if (o.dateStyle === "long") Object.assign(o, { year: "numeric", month: "long", day: "numeric" });
			else if (o.dateStyle === "medium") Object.assign(o, { year: "numeric", month: "short", day: "numeric" });
			else if (o.dateStyle === "short") Object.assign(o, { year: "2-digit", month: "numeric", day: "numeric" });
			if (o.timeStyle !== undefined) Object.assign(o, { hour: "numeric", minute: "2-digit" });
			if (o.timeStyle === "medium" || o.timeStyle === "long" || o.timeStyle === "full") o.second = "2-digit";
		} else if (
			o.year === undefined &&
			o.month === undefined &&
			o.day === undefined &&
			o.weekday === undefined &&
			o.hour === undefined &&
			o.minute === undefined &&
			o.second === undefined
		) {
			Object.assign(o, { year: "numeric", month: "numeric", day: "numeric" });
		}
		this.#options = o;
	}

	resolvedOptions(): Record<string, unknown> {
		const hour12 = this.#hour12();
		return {
			locale: this.#locale,
			calendar: "gregory",
			numberingSystem: "latn",
			timeZone: this.#zone,
			...this.#options,
			...(this.#options.hour !== undefined ? { hour12, hourCycle: hour12 ? "h12" : "h23" } : {}),
		};
	}

	#hour12(): boolean {
		if (this.#options.hour12 !== undefined) return this.#options.hour12;
		if (this.#options.hourCycle !== undefined) return this.#options.hourCycle === "h11" || this.#options.hourCycle === "h12";
		return true;
	}

	formatToParts(date?: Date | number): { type: string; value: string }[] {
		const epoch = date === undefined ? Date.now() : typeof date === "number" ? date : date.getTime();
		if (!Number.isFinite(epoch)) throw new RangeError("Invalid time value");
		const offset = offsetMinutes(this.#zone, epoch);
		const d = new Date(epoch + offset * 60_000);
		const o = this.#options;
		const year = d.getUTCFullYear();
		const month = d.getUTCMonth();
		const day = d.getUTCDate();
		const weekday = d.getUTCDay();
		const hours = d.getUTCHours();
		const parts: { type: string; value: string }[] = [];
		const lit = (value: string) => parts.push({ type: "literal", value });
		const yearText = o.year === "2-digit" ? pad(year % 100) : String(year);
		const monthText =
			o.month === "long"
				? MONTHS[month]!
				: o.month === "short"
					? MONTHS[month]!.slice(0, 3)
					: o.month === "narrow"
						? MONTHS[month]!.slice(0, 1)
						: o.month === "2-digit" || (this.#locale === "en-CA" && o.month === "numeric")
							? pad(month + 1)
							: String(month + 1);
		const dayText = o.day === "2-digit" || (this.#locale === "en-CA" && o.day === "numeric") ? pad(day) : String(day);
		const textual = o.month === "long" || o.month === "short" || o.month === "narrow";

		if (o.weekday !== undefined) {
			const name = WEEKDAYS[weekday]!;
			parts.push({ type: "weekday", value: o.weekday === "long" ? name : o.weekday === "short" ? name.slice(0, 3) : name.slice(0, 1) });
			if (o.month !== undefined || o.day !== undefined || o.year !== undefined) lit(", ");
		}
		if (textual) {
			parts.push({ type: "month", value: monthText });
			if (o.day !== undefined) {
				lit(" ");
				parts.push({ type: "day", value: dayText });
			}
			if (o.year !== undefined) {
				lit(o.day !== undefined ? ", " : " ");
				parts.push({ type: "year", value: yearText });
			}
		} else if (this.#locale === "en-CA") {
			const fields: { type: string; value: string }[] = [];
			if (o.year !== undefined) fields.push({ type: "year", value: yearText });
			if (o.month !== undefined) fields.push({ type: "month", value: monthText });
			if (o.day !== undefined) fields.push({ type: "day", value: dayText });
			fields.forEach((field, index) => {
				if (index > 0) lit("-");
				parts.push(field);
			});
		} else {
			const fields: { type: string; value: string }[] = [];
			if (o.month !== undefined) fields.push({ type: "month", value: monthText });
			if (o.day !== undefined) fields.push({ type: "day", value: dayText });
			if (o.year !== undefined) fields.push({ type: "year", value: yearText });
			fields.forEach((field, index) => {
				if (index > 0) lit("/");
				parts.push(field);
			});
		}

		if (o.hour !== undefined || o.minute !== undefined || o.second !== undefined) {
			if (parts.length > 0) lit(", ");
			const hour12 = this.#hour12();
			if (o.hour !== undefined) {
				const h = hour12 ? hours % 12 || 12 : hours;
				parts.push({ type: "hour", value: o.hour === "2-digit" || (!hour12 && o.minute !== undefined) ? pad(h) : String(h) });
			}
			if (o.minute !== undefined) {
				if (o.hour !== undefined) lit(":");
				parts.push({ type: "minute", value: pad(d.getUTCMinutes()) });
			}
			if (o.second !== undefined) {
				if (o.minute !== undefined || o.hour !== undefined) lit(":");
				parts.push({ type: "second", value: pad(d.getUTCSeconds()) });
			}
			if (o.hour !== undefined && hour12) {
				lit(" ");
				parts.push({ type: "dayPeriod", value: hours < 12 ? "AM" : "PM" });
			}
		}
		if (o.timeZoneName !== undefined) {
			lit(" ");
			parts.push({ type: "timeZoneName", value: o.timeZoneName === "long" ? this.#zone : gmt(offset) });
		}
		return parts;
	}

	format(date?: Date | number): string {
		return this.formatToParts(date)
			.map((part) => part.value)
			.join("");
	}

	formatRange(a: Date | number, b: Date | number): string {
		return `${this.format(a)} – ${this.format(b)}`;
	}

	static supportedLocalesOf(locales: string | string[]): string[] {
		return (Array.isArray(locales) ? locales : [locales]).filter((l) => l === "en-US" || l === "en-CA");
	}
}

class NumberFormatPolyfill {
	readonly #options: { minimumFractionDigits?: number; maximumFractionDigits?: number; style?: string; currency?: string; useGrouping?: boolean; notation?: string };
	constructor(_locales?: string | string[], options: NumberFormatPolyfill["resolvedOptions"] extends () => infer R ? R : never = {}) {
		this.#options = options as never;
	}
	resolvedOptions(): Record<string, unknown> {
		return { locale: "en-US", numberingSystem: "latn", ...this.#options };
	}
	format(value: number | bigint): string {
		if (typeof value === "bigint") return value.toString();
		const o = this.#options;
		const max = o.maximumFractionDigits ?? (o.style === "currency" ? 2 : 3);
		const min = o.minimumFractionDigits ?? (o.style === "currency" ? 2 : 0);
		let text = Math.abs(value).toFixed(max);
		if (text.includes(".")) {
			text = text.replace(/0+$/, "");
			const [, frac = ""] = text.split(".");
			if (frac.length < min) text = text.replace(/\.?$/, ".") + "0".repeat(min - frac.length);
			text = text.replace(/\.$/, "");
		}
		const [int, frac] = text.split(".");
		const grouped = o.useGrouping === false ? int! : int!.replace(/\B(?=(\d{3})+(?!\d))/g, ",");
		const body = frac ? `${grouped}.${frac}` : grouped;
		const sign = value < 0 ? "-" : "";
		if (o.style === "percent") return `${sign}${body}%`;
		if (o.style === "currency") return `${sign}${o.currency === "USD" || o.currency === undefined ? "$" : `${o.currency} `}${body}`;
		return sign + body;
	}
	formatToParts(value: number): { type: string; value: string }[] {
		return [{ type: "integer", value: this.format(value) }];
	}
}

class PluralRulesPolyfill {
	select(n: number): string {
		return n === 1 ? "one" : "other";
	}
	resolvedOptions(): Record<string, unknown> {
		return { locale: "en-US", pluralCategories: ["one", "other"] };
	}
}

class CollatorPolyfill {
	readonly #sensitivity: string | undefined;
	readonly #numeric: boolean;
	constructor(_locales?: string | string[], options: { sensitivity?: string; numeric?: boolean } = {}) {
		this.#sensitivity = options.sensitivity;
		this.#numeric = options.numeric ?? false;
	}
	compare = (a: string, b: string): number => {
		let x = String(a);
		let y = String(b);
		if (this.#sensitivity === "base" || this.#sensitivity === "accent") {
			x = x.toLowerCase();
			y = y.toLowerCase();
		}
		if (this.#numeric) {
			const nx = Number(x);
			const ny = Number(y);
			if (!Number.isNaN(nx) && !Number.isNaN(ny)) return nx - ny;
		}
		return x < y ? -1 : x > y ? 1 : 0;
	};
	resolvedOptions(): Record<string, unknown> {
		return { locale: "en-US", sensitivity: this.#sensitivity ?? "variant" };
	}
}

class SegmenterPolyfill {
	readonly #granularity: "grapheme" | "word" | "sentence";
	constructor(_locales?: string | string[], options: { granularity?: "grapheme" | "word" | "sentence" } = {}) {
		this.#granularity = options.granularity ?? "grapheme";
	}
	segment(input: string): Iterable<{ segment: string; index: number; input: string; isWordLike?: boolean }> {
		const text = String(input);
		const granularity = this.#granularity;
		const segments: { segment: string; index: number; input: string; isWordLike?: boolean }[] = [];
		if (granularity === "grapheme") {
			let index = 0;
			for (const ch of text) {
				segments.push({ segment: ch, index, input: text });
				index += ch.length;
			}
		} else if (granularity === "word") {
			const re = /[\p{L}\p{N}_'’]+|\s+|[^\p{L}\p{N}_'’\s]/gu;
			for (const match of text.matchAll(re)) {
				segments.push({ segment: match[0], index: match.index ?? 0, input: text, isWordLike: /[\p{L}\p{N}]/u.test(match[0]) });
			}
		} else {
			const re = /[^.!?。！？]+[.!?。！？]*\s*/gu;
			for (const match of text.matchAll(re)) segments.push({ segment: match[0], index: match.index ?? 0, input: text });
		}
		return segments;
	}
}

class RelativeTimeFormatPolyfill {
	format(value: number, unit: string): string {
		const u = unit.replace(/s$/, "");
		const n = Math.abs(value);
		const label = `${n} ${u}${n === 1 ? "" : "s"}`;
		return value < 0 ? `${label} ago` : `in ${label}`;
	}
}

if (g.Intl === undefined) {
	g.Intl = {
		DateTimeFormat: DateTimeFormatPolyfill,
		NumberFormat: NumberFormatPolyfill,
		PluralRules: PluralRulesPolyfill,
		Collator: CollatorPolyfill,
		Segmenter: SegmenterPolyfill,
		RelativeTimeFormat: RelativeTimeFormatPolyfill,
		getCanonicalLocales: (l: string | string[]) => (Array.isArray(l) ? l : [l]),
		supportedValuesOf: () => [],
	};
}
