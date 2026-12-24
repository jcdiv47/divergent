// Recall (docs/architecture/memory.md "Context assembly"): a lexical full-text index over a Thread's archived
// originals, which compaction never deletes, and the excerpts each request gets from it. The index is derived: it
// lives in its own SQLite file beside the runtime store and is rebuilt from the transcripts when it is missing.

/** The synchronous SQL the index needs; the host's SQLite in the app, `bun:sqlite` in tests. */
export interface RecallDb {
	exec(sql: string): void;
	run(sql: string, params: readonly (string | number | null)[]): void;
	all(sql: string, params: readonly (string | number | null)[]): Record<string, unknown>[];
}

/** One archived original as the index keeps it. */
export type RecallDoc = { entry: number; who: "you" | "assistant"; at: number; text: string };

/** An entry of a Thread, as far as recall reads it. */
export type RecallEntry = { id: number; kind: string; head?: number; model?: readonly { role: string; content: unknown; timestamp?: number }[]; data?: unknown };

export type Excerpt = { id: string; entry: number; who: string; at: number; text: string };

/** The most excerpts a turn note carries, and how long each is. */
export const RECALL_LIMIT = 6;
const EXCERPT_CHARS = 240;
const MAX_TERMS = 24;

const STOPWORDS = new Set(
	"about above after again also because been before being below between both could does doing down during each from further have having here hers herself himself into itself just more most myself once only other ours over same should some such than that their theirs them then there these they this those through under until very what when where which while whom will with would your yours yourself what's that's there's i'm you're it's don't can't won't please thanks thank".split(" "),
);

function textOf(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content.flatMap((b: { type?: string; text?: string }) => (b?.type === "text" && typeof b.text === "string" ? [b.text] : [])).join("\n");
}

/** What an entry adds to the archive: your own messages and the assistant's text, nothing else. */
export function recallDoc(entry: RecallEntry): RecallDoc | undefined {
	const message = entry.model?.[0];
	const at = message?.timestamp ?? 0;
	if (entry.kind === "app.input" || entry.kind === "pi.user") {
		const data = (entry.data ?? {}) as { origin?: string; text?: string };
		if ((data.origin ?? "user") !== "user") return undefined;
		const text = (data.text ?? textOf(message?.content)).trim();
		return text ? { entry: entry.id, who: "you", at, text } : undefined;
	}
	if (entry.kind === "pi.assistant" && message?.role === "assistant") {
		const text = textOf(message.content).trim();
		return text && text !== "NO_REPLY" ? { entry: entry.id, who: "assistant", at, text } : undefined;
	}
	return undefined;
}

const CJK = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}]+/gu;

/** Search terms for an input: its longer words, and every three-character run of its CJK text (the index splits
 * text into trigrams, so it also finds words in languages without spaces). */
export function recallTerms(input: string): string[] {
	const terms = new Set<string>();
	for (const run of input.match(CJK) ?? []) {
		const chars = [...run];
		for (let i = 0; i + 3 <= chars.length; i++) terms.add(chars.slice(i, i + 3).join(""));
	}
	for (const word of input.replace(CJK, " ").toLowerCase().split(/[^\p{L}\p{N}']+/u)) {
		const w = word.replace(/^'+|'+$/g, "");
		if ([...w].length >= 4 && !STOPWORDS.has(w)) terms.add(w);
	}
	return [...terms].slice(0, MAX_TERMS);
}

function ftsQuery(terms: readonly string[]): string {
	return terms.map((t) => `"${t.replace(/"/g, '""')}"`).join(" OR ");
}

/** The part of a text around its first match, at most `EXCERPT_CHARS` long, on one line. */
export function excerpt(text: string, terms: readonly string[], chars = EXCERPT_CHARS): string {
	const flat = text.replace(/\s+/g, " ").trim();
	if (flat.length <= chars) return flat;
	const lower = flat.toLowerCase();
	const hits = terms.map((t) => lower.indexOf(t.toLowerCase())).filter((i) => i >= 0);
	const hit = hits.length ? Math.min(...hits) : 0;
	const start = Math.max(0, Math.min(hit - Math.floor(chars / 3), flat.length - chars));
	return `${start > 0 ? "…" : ""}${flat.slice(start, start + chars).trim()}${start + chars < flat.length ? "…" : ""}`;
}

export class Recall {
	constructor(private readonly db: RecallDb) {
		db.exec(`CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(text, conversation UNINDEXED, entry UNINDEXED, who UNINDEXED, at UNINDEXED, tokenize = 'trigram');
CREATE TABLE IF NOT EXISTS recall_progress (conversation INTEGER PRIMARY KEY, last INTEGER NOT NULL, head INTEGER NOT NULL);`);
	}

	/** Empties the index, which then rebuilds from the transcripts (after a restore replaced them). */
	reset(): void {
		this.db.exec("DELETE FROM recall; DELETE FROM recall_progress;");
	}

	/** The newest entry indexed for a conversation, and the first entry its model context still holds. */
	progress(conversation: number): { last: number; head: number } {
		const row = this.db.all("SELECT last, head FROM recall_progress WHERE conversation = ?", [conversation])[0];
		return { last: Number(row?.last ?? 0), head: Number(row?.head ?? 0) };
	}

	/** Indexes entries newer than the last indexed, in ascending order; a compaction summary moves the head. */
	add(conversation: number, entries: readonly RecallEntry[]): void {
		const progress = this.progress(conversation);
		let { last, head } = progress;
		this.db.exec("BEGIN");
		try {
			for (const entry of entries) {
				if (entry.id <= last) continue;
				last = entry.id;
				if (entry.kind === "pi.compaction" && entry.head !== undefined) head = Math.max(head, entry.head);
				const doc = recallDoc(entry);
				if (doc !== undefined) this.db.run("INSERT INTO recall (text, conversation, entry, who, at) VALUES (?, ?, ?, ?, ?)", [doc.text, conversation, doc.entry, doc.who, doc.at]);
			}
			if (last !== progress.last || head !== progress.head) this.db.run("INSERT OR REPLACE INTO recall_progress (conversation, last, head) VALUES (?, ?, ?)", [conversation, last, head]);
			this.db.exec("COMMIT");
		} catch (error) {
			this.db.exec("ROLLBACK");
			throw error;
		}
	}

	/** The best matches for an input among entries the model context no longer holds (before the head), best first. */
	search(conversation: number, input: string, limit = RECALL_LIMIT, chars = EXCERPT_CHARS): Excerpt[] {
		const terms = recallTerms(input);
		const { head } = this.progress(conversation);
		if (terms.length === 0 || head === 0) return [];
		const rows = this.db.all(
			"SELECT text, entry, who, at FROM recall WHERE recall MATCH ? AND conversation = ? AND entry < ? ORDER BY bm25(recall) LIMIT ?",
			[ftsQuery(terms), conversation, head, limit],
		);
		return rows.map((r) => ({ id: `r${Number(r.entry)}`, entry: Number(r.entry), who: String(r.who), at: Number(r.at), text: excerpt(String(r.text), terms, chars) }));
	}

	/** The originals that hold a text (three characters or more), the latest first. */
	holding(conversation: number, part: string, limit: number): RecallDoc[] {
		return this.db
			.all("SELECT text, entry, who, at FROM recall WHERE recall MATCH ? AND conversation = ? ORDER BY entry DESC LIMIT ?", [ftsQuery([part]), conversation, limit])
			.map((r) => ({ entry: Number(r.entry), who: String(r.who) as RecallDoc["who"], at: Number(r.at), text: String(r.text) }));
	}

	/** An archived original by its excerpt ID, with the message before and after it. */
	zoom(conversation: number, id: string): { before?: RecallDoc; doc: RecallDoc; after?: RecallDoc } | undefined {
		const entry = Number(/^r?(\d+)$/.exec(id.trim())?.[1] ?? Number.NaN);
		if (!Number.isFinite(entry)) return undefined;
		const read = (sql: string) => {
			const row = this.db.all(sql, [conversation, entry])[0];
			return row === undefined ? undefined : { entry: Number(row.entry), who: String(row.who) as RecallDoc["who"], at: Number(row.at), text: String(row.text) };
		};
		const doc = read("SELECT text, entry, who, at FROM recall WHERE conversation = ? AND entry = ?");
		if (doc === undefined) return undefined;
		const before = read("SELECT text, entry, who, at FROM recall WHERE conversation = ? AND entry < ? ORDER BY entry DESC LIMIT 1");
		const after = read("SELECT text, entry, who, at FROM recall WHERE conversation = ? AND entry > ? ORDER BY entry ASC LIMIT 1");
		return { before, doc, after };
	}
}
