// Citing an answer and replying to a message (docs/architecture/app.md "Citing an answer", "Replying to a message"): what is
// on its way to the composer, what each draft replies to, which citation is open, and the passage being shown.

import { signal, untracked } from "nsh";
import { t } from "nsh/i18n";
import { type Citation, type Item, threadItems } from "./agent";
import { formatLocale } from "./language";
import { plainText } from "./markdown";
import { openPlace, push } from "./nav";
import { haptics, toastError } from "./ui";

export const CITATION_LIMIT = 10;
const PASSAGE_LIMIT = 4000;

/** Splits a message at its citation markers: text, or the index of a citation it carries. */
export function messageParts(text: string, count: number): (string | number)[] {
	return text
		.split(/(\[\^\d+\])/)
		.map((part) => {
			const n = Number(/^\[\^(\d+)\]$/.exec(part)?.[1] ?? 0);
			return n >= 1 && n <= count ? n - 1 : part;
		})
		.filter((part) => part !== "");
}

type Message = { text: string; citations: Citation[] };

/** Two messages as one: the second's markers count on from the first's citations. */
export const joinMessages = (first: Message, second: Message): Message => ({
	text: [first.text, messageParts(second.text, second.citations.length).map((part) => (typeof part === "number" ? `[^${part + 1 + first.citations.length}]` : part)).join("")].filter(Boolean).join("\n"),
	citations: [...first.citations, ...second.citations],
});

/** A message as words alone, each citation as its passage in quotes. */
export const plainMessage = (text: string, citations: Citation[] = []) =>
	messageParts(text, citations.length)
		.map((part) => (typeof part === "number" ? `“${citations[part]!.text}”` : part))
		.join("");

// ---- replies: a citation of a whole message, on the first line of the message that replies ----

/** What a passage too long to cite ends with, where it was cut. */
const CUT = "…";

/** The start of `text` that a citation holds: whole paragraphs or sentences, else whole words, where they reach near the
 * limit. */
export function cutPassage(text: string, limit = PASSAGE_LIMIT): string {
	const whole = text.trim();
	if (whole.length <= limit) return whole;
	const head = whole.slice(0, limit - CUT.length);
	const near = [/^[\s\S]*(?:\n|[.!?](?=\s)|[。！？])/, /^[\s\S]*(?=\s)/].map((end) => end.exec(head)?.[0].trimEnd() ?? "").find((part) => part.length > limit * 0.8);
	// Never half of a character that takes two units.
	return (near ?? head.replace(/[\uD800-\uDBFF]$/, "")) + CUT;
}

/** The words of a passage as its message has them, without the mark of a cut. */
export const uncut = (passage: string) => (passage.endsWith(CUT) ? passage.slice(0, -CUT.length) : passage);

/** What a message of the user's says beside what it replies to. */
const wordsIn = (item: { text: string; citations?: Citation[] }) => splitReply({ text: item.text, citations: item.citations ?? [] }).message;

/** Whether a row of the Thread can be replied to: an answer that has landed, or a message of the user's, with words in it. */
export function canReply(item: { kind: string }): boolean {
	const row = item as Item;
	if (row.kind === "answer") return row.text ? row.entry !== undefined : !!row.preamble && row.preambleEntry !== undefined;
	return row.kind === "user" && wordsIn(row).text !== "";
}

/** The whole message a row shows, as a citation. */
export function replyTo(item: { kind: string }): Citation | undefined {
	const row = item as Item;
	if (row.kind === "answer") {
		const [entry, words] = row.text ? [row.entry, row.text] : [row.preambleEntry, row.preamble ?? ""];
		const text = cutPassage(plainText(words));
		return entry !== undefined && text ? { entry, text } : undefined;
	}
	if (row.kind !== "user") return undefined;
	const entry = Number(row.id.slice(1));
	// What it cites itself is someone else's words: a mark stands for each, and what it replies to goes.
	const message = wordsIn(row);
	const text = cutPassage(messageParts(message.text, message.citations.length).map((part) => (typeof part === "number" ? "“…”" : part)).join(""));
	return Number.isInteger(entry) && text ? { entry, text, own: true } : undefined;
}

/** A message of the user's on one line: its words, or those of what it replies to when it has none of its own. */
export function shortMessage(item: { text: string; citations?: Citation[] }): string {
	const { text, citations } = wordsIn(item);
	return plainMessage(text, citations) || plainMessage(item.text, item.citations);
}

/** What the draft in each bot's composer replies to, kept until the app quits, as its text is. */
const replies = signal<Record<string, Citation | undefined>>({});
export const replyIn = (thread: string) => replies()[thread];
export const setReply = (thread: string, reply?: Citation) => replies.update((all) => ({ ...all, [thread]: reply }));

/** A message the user chose to reply to, on its way to the composer, which takes it. */
export const replying = signal<Citation | null>(null);

/** The message as it goes: what it replies to is its first citation, on a line of its own. */
export const withReply = (reply: Citation, message: Message): Message => joinMessages({ text: "[^1]", citations: [reply] }, message);

/** What a message replies to, and the message without it. */
export function splitReply(message: Message): { reply?: Citation; message: Message } {
	const [reply, ...citations] = message.citations;
	const line = /^\[\^1\](?:\n|$)/.exec(message.text);
	if (!reply || reply.comment || !line) return { message };
	const text = messageParts(message.text.slice(line[0].length), message.citations.length)
		.map((part) => (typeof part === "string" ? part : part > 0 ? `[^${part}]` : ""))
		.join("");
	return { reply, message: { text, citations } };
}

/** A passage on its way into the composer, which takes it. */
export const citing = signal<Citation | null>(null);

export function cite(entry: number, passage: string) {
	const text = passage.trim();
	if (!text) return;
	if (text.length > PASSAGE_LIMIT) {
		toastError(t("citation.tooLong"), t("citation.tooLongDetail", { count: PASSAGE_LIMIT.toLocaleString(formatLocale()) }));
		return;
	}
	haptics.selection();
	citing.set({ entry, text });
}

/** The citation whose sheet is open. One in the draft can still change. */
export type OpenCitation = { citation: Citation; draft?: { setComment: (comment: string) => void; remove: () => void } };
export const openCitation = signal<OpenCitation | null>(null);

/** The passage a citation points at, marked in its answer for a moment. */
export const spotlight = signal<Citation | null>(null);
let timer: ReturnType<typeof setTimeout> | undefined;

export function showPassage(citation: Citation) {
	clearTimeout(timer);
	spotlight.set({ ...citation });
	timer = setTimeout(() => spotlight.set(null), 3000);
}

/** Whether an item is the message at `entry`: one of an answer's, or one of yours, whose id carries it. */
export const holdsEntry = (item: { kind: string; id?: string; entry?: number; preambleEntry?: number }, entry: number) =>
	item.kind === "answer" ? item.entry === entry || item.preambleEntry === entry : item.kind === "user" && item.id === `u${entry}`;

/** Goes to the cited passage: in the Thread while it holds the answer, else on a page of its own. */
export function goToCitation(citation: Citation) {
	if (untracked(threadItems).some((item) => holdsEntry(item, citation.entry))) {
		openPlace("thread");
		showPassage(citation);
	} else push({ name: "message", citation });
}
