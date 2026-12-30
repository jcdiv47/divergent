// Dates, times and durations as the app writes them, in the language it shows.

import { t } from "nsh/i18n";
import { formatLocale, hours } from "./language";

export function clock(ms: number): string {
	const chosen = hours();
	return new Date(ms).toLocaleTimeString(formatLocale(), { hour: "numeric", minute: "2-digit", ...(chosen !== "system" && { hourCycle: chosen === "12" ? "h12" : "h23" }) });
}

/** A time of day given as `HH:MM`. */
export function clockAt(time: string): string {
	const [h, m] = time.split(":").map(Number);
	return clock(new Date(2026, 0, 1, h, m).getTime());
}

export function dayAndTime(ms: number): string {
	const d = new Date(ms);
	const now = new Date();
	const sameDay = d.toDateString() === now.toDateString();
	const tomorrow = new Date(now.getTime() + 86_400_000).toDateString() === d.toDateString();
	const yesterday = new Date(now.getTime() - 86_400_000).toDateString() === d.toDateString();
	const time = clock(ms);
	if (sameDay) return t("time.today", { time });
	if (tomorrow) return t("time.tomorrow", { time });
	if (yesterday) return t("time.yesterday", { time });
	return t("time.dateAndTime", { date: d.toLocaleDateString(formatLocale(), { weekday: "short", month: "short", day: "numeric" }), time });
}

export function ago(ms: number, now = Date.now()): string {
	const s = Math.max(0, Math.round((now - ms) / 1000));
	if (s < 45) return t("ago.now");
	const m = Math.round(s / 60);
	if (m < 60) return t("ago.minutes", { count: m });
	const h = Math.round(m / 60);
	if (h < 24) return t("ago.hours", { count: h });
	const d = Math.round(h / 24);
	return d === 1 ? t("ago.yesterday") : t("ago.days", { count: d });
}

/** When, in a list: a time today, then Yesterday, the day of the week, and the date after that. */
export function listTime(ms: number, now = Date.now()): string {
	const midnight = (at: number) => new Date(at).setHours(0, 0, 0, 0);
	const days = Math.round((midnight(now) - midnight(ms)) / 86_400_000);
	if (days <= 0) return clock(ms);
	if (days === 1) return t("ago.yesterday");
	if (days < 7) return new Date(ms).toLocaleDateString(formatLocale(), { weekday: "long" });
	return new Date(ms).toLocaleDateString(formatLocale(), { month: "short", day: "numeric", ...(days > 330 && { year: "numeric" }) });
}

export function elapsed(ms: number): string {
	const s = Math.max(0, Math.floor(ms / 1000));
	if (s < 60) return t("elapsed.seconds", { seconds: s });
	const m = Math.floor(s / 60);
	if (m < 60) return t("elapsed.minutes", { minutes: m, seconds: s % 60 });
	return m % 60 === 0 ? t("elapsed.wholeHours", { hours: m / 60 }) : t("elapsed.hours", { hours: Math.floor(m / 60), minutes: m % 60 });
}

/** A line that starts with a word of its own case ("researcher · 2 min ago"), as a sentence starts. */
export const sentence = (text: string) => text.slice(0, 1).toUpperCase() + text.slice(1);

export function shortDate(iso: string): string {
	const [y, m, d] = iso.slice(0, 10).split("-").map(Number);
	const date = new Date(Date.UTC(y!, m! - 1, d!));
	return date.toLocaleDateString(formatLocale(), { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });
}

export function bytes(n: number): string {
	if (n < 1024) return `${n} B`;
	if (n < 1024 * 1024) return `${(n / 1024).toFixed(1)} KB`;
	return `${(n / 1024 / 1024).toFixed(1)} MB`;
}

/** The start of a Markdown text as plain words on one line, for a preview. */
export function plainStart(markdown: string, length = 240): string {
	const code: string[] = [];
	const plain = markdown
		.slice(0, length * 4)
		.replace(/^[ \t]*(```|~~~).*$/gm, "")
		// Code keeps its own asterisks and underscores.
		.replace(/(`+)([^`]+)\1/g, (_, __, inner: string) => `\u0000${code.push(inner.trim()) - 1}\u0000`)
		.replace(/^[ \t]*\|?[ \t]*:?-+:?[ \t]*(\|[ \t]*:?-+:?[ \t]*)+\|?[ \t]*$/gm, "")
		.replace(/^[ \t]*([-*_])([ \t]*\1){2,}[ \t]*$/gm, "")
		.replace(/^[ \t]*\|(.*?)\|?[ \t]*$/gm, (_, cells: string) => cells.split("|").map((c) => c.trim()).filter(Boolean).join(" · "))
		.replace(/!?\[([^\]]*)\]\((?:[^()]|\([^()]*\))*\)/g, "$1")
		.replace(/^([ \t]*>)+/gm, "")
		.replace(/^[ \t]*(#{1,6}|[-*+]|\d+[.)])[ \t]+/gm, "");
	// Emphasis starts and ends at a word's edge: `2*x + 3*y` and `snake_case` have none. Twice, for one inside another.
	const emphasis = /(?<![\w*])(\*{1,3}|_{1,3})(?=\S)(.+?)(?<=\S)\1(?![\w*])/g;
	return plain
		.replace(emphasis, "$2")
		.replace(emphasis, "$2")
		.replace(/\u0000(\d+)\u0000/g, (_, i: string) => code[Number(i)] ?? "")
		.replace(/\s+/g, " ")
		.trim()
		.slice(0, length);
}

/** A piece cut out of a Markdown text (what a search found) as plain words: its ends may cut emphasis or code in two. */
export const plainExcerpt = (markdown: string) => plainStart(markdown).replace(/\*{2,3}|_{2,3}|`/g, "").replace(/\s+/g, " ").trim();

/** How much of a line stands before what a search matched, in letters; a Chinese character is as wide as two. */
const BEFORE = 20;

/** `text` on one line, from a little before the first `phrase` in it, so a row cut at its end still shows the match. */
export function around(text: string, phrase: string): string {
	const line = text.replace(/\s+/g, " ").trim();
	const at = line.toLowerCase().indexOf(phrase.trim().toLowerCase());
	let from = at;
	for (let room = BEFORE; from > 0; from--) {
		room -= /[\u2e80-\uffef]/.test(line[from - 1]!) ? 2 : 1;
		if (room < 0) break;
	}
	if (from <= 0) return line;
	// Not from the middle of a word, where another starts before the match.
	const inWord = /^[^\s\u2e80-\uffef]{2}$/.test(line.slice(from - 1, from + 1));
	const next = line.slice(from, at).search(/(?<=[\s\u2e80-\uffef])\S/);
	if (inWord && next > 0) from += next;
	const cut = line.slice(from).trimStart();
	return cut.startsWith("…") ? cut : `…${cut}`;
}
