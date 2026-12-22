// Citations (docs/architecture/app.md "Citing an answer"): passages of earlier answers that a message of yours points
// at. The message's text holds a marker, `[^1]`, where each one sits; the passages travel beside it, so they are never
// stored, searched or read as your own words.

import { refuse } from "./said.ts";
import { shortId } from "./vault.ts";

export type Citation = {
	/** The answer's entry in this Thread, which `recall_zoom` opens as `r<entry>`. */
	entry: number;
	/** The passage, as plain text. */
	text: string;
	/** What you say about it, in your own words. */
	comment?: string;
};

export const CITATION_LIMIT = 10;
export const PASSAGE_LIMIT = 4000;
const COMMENT_LIMIT = 2000;

/** The citations a `submit` carries, checked. */
export function readCitations(value: unknown): Citation[] {
	if (value === undefined || value === null) return [];
	if (!Array.isArray(value)) throw refuse("error.citations");
	if (value.length > CITATION_LIMIT) throw refuse("error.citationLimit", { count: CITATION_LIMIT });
	return value.map((raw: { entry?: unknown; text?: unknown; comment?: unknown } | null) => {
		const text = typeof raw?.text === "string" ? raw.text.trim() : "";
		const comment = typeof raw?.comment === "string" ? raw.comment.trim() : "";
		if (!Number.isInteger(raw?.entry) || (raw!.entry as number) < 0 || !text) throw refuse("error.citations");
		if (text.length > PASSAGE_LIMIT) throw refuse("error.passageLimit", { count: PASSAGE_LIMIT });
		if (comment.length > COMMENT_LIMIT) throw refuse("error.commentLimit", { count: COMMENT_LIMIT });
		return { entry: raw!.entry as number, text, ...(comment ? { comment } : {}) };
	});
}

/** What the model reads: your message, then each passage in a nonce fence that says whose words it is. */
export function citedInput(text: string, citations: readonly Citation[]): string {
	if (citations.length === 0) return text;
	const passages = citations.map((c, i) => {
		const nonce = shortId() + shortId();
		const comment = c.comment ? `\nThe user's comment on [^${i + 1}]: ${c.comment}` : "";
		return `<cited id="${nonce}" marker="[^${i + 1}]" answer="r${c.entry}">\n${c.text}\n</cited id="${nonce}">${comment}`;
	});
	return `${text}\n\n${passages.join("\n\n")}`;
}
