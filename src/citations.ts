// Citing an answer (docs/architecture/app.md "Citing an answer"): what is on its way to the composer, which citation is
// open, and the passage being shown.

import { signal, untracked } from "nsh";
import { t } from "nsh/i18n";
import { type Citation, threadItems } from "./agent";
import { formatLocale } from "./language";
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
