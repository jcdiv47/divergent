// What the agent says in its own words (docs/DESIGN.md "Language"): it sends a text's key and values, and the UI shows
// it in its own language, so a paired device reads its own whatever its hub's. A plain string is shown as it is: a name,
// a command, or a text kept from before the agent sent keys.

import { t, type TranslationKey } from "nsh/i18n";
import { formatLocale } from "./language";

export type SaidValue = string | number | Said | { time: string } | { weekday: number } | { instant: string } | { interval: string } | { list: SaidValue[] };
export type Said = string | { key: string; values?: Record<string, SaidValue> } | { lines: Said[] } | { parts: Said[] };

const UNITS = { m: "interval.minutes", h: "interval.hours", d: "interval.days", w: "interval.weeks" } as const;

function valueText(value: SaidValue): string {
	if (typeof value === "string" || typeof value === "number") return String(value);
	if ("time" in value) {
		const [h, m] = value.time.split(":").map(Number);
		return new Date(2026, 0, 1, h, m).toLocaleTimeString(formatLocale(), { hour: "numeric", minute: "2-digit" });
	}
	// 4 January 2026 was a Sunday.
	if ("weekday" in value) return new Date(2026, 0, 4 + value.weekday).toLocaleDateString(formatLocale(), { weekday: "short" });
	if ("instant" in value) {
		const at = new Date(value.instant);
		return t("time.dateAndTime", { date: at.toLocaleDateString(formatLocale(), { weekday: "short", month: "short", day: "numeric" }), time: at.toLocaleTimeString(formatLocale(), { hour: "numeric", minute: "2-digit" }) });
	}
	if ("interval" in value) {
		const [, count, unit] = /^\s*(\d+(?:\.\d+)?)\s*([mhdw])/i.exec(value.interval) ?? [];
		return count && unit ? t(UNITS[unit.toLowerCase() as keyof typeof UNITS], { count }) : value.interval;
	}
	if ("list" in value) return value.list.map(valueText).join(t("list.separator"));
	return say(value);
}

/** The text in the language the app shows. */
export function say(text: Said | null | undefined): string {
	if (text === null || text === undefined) return "";
	if (typeof text === "string") return text;
	if ("lines" in text) return text.lines.map(say).join("\n");
	if ("parts" in text) return text.parts.map(say).join(" · ");
	const values = Object.fromEntries(Object.entries(text.values ?? {}).map(([name, value]) => [name, valueText(value)]));
	return (t as (key: TranslationKey, values: Record<string, string>) => string)(`said.${text.key}` as TranslationKey, values);
}

/** The sky in words, from the forecast's weather code; what the card says for a code the app doesn't know. */
export function sky(code: number, otherwise: string): string {
	const known = SKIES.find((c) => c === code);
	return known === undefined ? otherwise : t(`weather.sky.${known}`);
}
const SKIES = [0, 1, 2, 3, 45, 48, 51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 71, 73, 75, 77, 80, 81, 82, 85, 86, 95, 96, 99] as const;
