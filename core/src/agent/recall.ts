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
	private readonly progressCache = new Map<number, { last: number; head: number }>();
	private readonly headRowCache = new Map<number, { head: number; maxRow: number }>();

	constructor(private readonly db: RecallDb) {
		const hasDocs = db.all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'recall_docs'", []).length > 0;
		if (!hasDocs) {
			// Derived index: drop any earlier schema so it rebuilds cleanly from transcripts.
			db.exec("DROP TABLE IF EXISTS recall; DROP TABLE IF EXISTS recall_progress;");
		}
		db.exec(`CREATE TABLE IF NOT EXISTS recall_docs (id INTEGER PRIMARY KEY, conversation INTEGER NOT NULL, entry INTEGER NOT NULL, who TEXT NOT NULL, at INTEGER NOT NULL, text TEXT NOT NULL);
CREATE UNIQUE INDEX IF NOT EXISTS recall_docs_ce ON recall_docs(conversation, entry);
CREATE VIRTUAL TABLE IF NOT EXISTS recall USING fts5(text, content='recall_docs', content_rowid='id', tokenize = 'trigram');
CREATE TRIGGER IF NOT EXISTS recall_docs_ai AFTER INSERT ON recall_docs BEGIN INSERT INTO recall(rowid, text) VALUES (new.id, new.text); END;
CREATE TABLE IF NOT EXISTS recall_progress (conversation INTEGER PRIMARY KEY, last INTEGER NOT NULL, head INTEGER NOT NULL);`);
	}

	/** Empties the index, which then rebuilds from the transcripts (after a restore replaced them). */
	reset(): void {
		this.db.exec("DELETE FROM recall_docs; INSERT INTO recall(recall) VALUES ('rebuild'); DELETE FROM recall_progress;");
		this.progressCache.clear();
		this.headRowCache.clear();
	}

	/** The newest entry indexed for a conversation, and the first entry its model context still holds. */
	progress(conversation: number): { last: number; head: number } {
		let cached = this.progressCache.get(conversation);
		if (cached === undefined) {
			const row = this.db.all("SELECT last, head FROM recall_progress WHERE conversation = ?", [conversation])[0];
			cached = { last: Number(row?.last ?? 0), head: Number(row?.head ?? 0) };
			this.progressCache.set(conversation, cached);
		}
		return cached;
	}

	/** The highest `recall_docs.id` before `head` for `conversation`, so FTS5 skips newer rows. */
	private maxRowBeforeHead(conversation: number, head: number): number {
		const cached = this.headRowCache.get(conversation);
		if (cached !== undefined && cached.head === head) return cached.maxRow;
		const row = this.db.all("SELECT max(id) AS m FROM recall_docs WHERE conversation = ? AND entry < ?", [conversation, head])[0];
		const maxRow = Number(row?.m ?? 0);
		this.headRowCache.set(conversation, { head, maxRow });
		return maxRow;
	}

	/** Indexes entries newer than the last indexed, in ascending order; a compaction summary moves the head. */
	add(conversation: number, entries: readonly RecallEntry[]): void {
		const progress = this.progress(conversation);
		let { last, head } = progress;
		let hasNew = false;
		for (let i = 0; i < entries.length; i++) {
			if (entries[i]!.id > last) {
				hasNew = true;
				break;
			}
		}
		if (!hasNew) return;
		this.db.exec("BEGIN");
		try {
			for (const entry of entries) {
				if (entry.id <= last) continue;
				last = entry.id;
				if (entry.kind === "pi.compaction" && entry.head !== undefined) head = Math.max(head, entry.head);
				const doc = recallDoc(entry);
				if (doc !== undefined) this.db.run("INSERT OR IGNORE INTO recall_docs (conversation, entry, who, at, text) VALUES (?, ?, ?, ?, ?)", [conversation, doc.entry, doc.who, doc.at, doc.text]);
			}
			if (last !== progress.last || head !== progress.head) this.db.run("INSERT OR REPLACE INTO recall_progress (conversation, last, head) VALUES (?, ?, ?)", [conversation, last, head]);
			this.db.exec("COMMIT");
			this.progressCache.set(conversation, { last, head });
			if (head !== progress.head) this.headRowCache.delete(conversation);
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
		const maxRow = this.maxRowBeforeHead(conversation, head);
		if (maxRow === 0) return [];
		const rows = this.db.all(
			"SELECT d.text, d.entry, d.who, d.at FROM recall CROSS JOIN recall_docs d ON d.id = recall.rowid WHERE recall MATCH ? AND recall.rowid <= ? AND d.conversation = ? AND d.entry < ? ORDER BY bm25(recall) LIMIT ?",
			[ftsQuery(terms), maxRow, conversation, head, limit],
		);
		return rows.map((r) => ({ id: `r${Number(r.entry)}`, entry: Number(r.entry), who: String(r.who), at: Number(r.at), text: excerpt(String(r.text), terms, chars) }));
	}

	/** The originals that hold a text, the latest first; `before`: only those of earlier entries. */
	holding(conversation: number, part: string, limit: number, before = Number.MAX_SAFE_INTEGER): RecallDoc[] {
		const rows =
			[...part].length >= 3
				? this.db.all("SELECT d.text, d.entry, d.who, d.at FROM recall CROSS JOIN recall_docs d ON d.id = recall.rowid WHERE recall MATCH ? AND d.conversation = ? AND d.entry < ? ORDER BY recall.rowid DESC LIMIT ?", [ftsQuery([part]), conversation, before, limit])
				: this.holdingShort(conversation, part, limit, before);
		return rows.map((r) => ({ entry: Number(r.entry), who: String(r.who) as RecallDoc["who"], at: Number(r.at), text: String(r.text) }));
	}

	/** A text too short for the index's trigrams (many Chinese words are two characters) is looked for in the texts
	 * themselves, from the latest back until there are enough. SQLite ignores the case of ASCII letters only. */
	private holdingShort(conversation: number, part: string, limit: number, before: number): Record<string, unknown>[] {
		const [lower, upper] = [part.toLowerCase(), part.toUpperCase()];
		const forms = (/[^ -~]/.test(part) ? [...new Set([lower, upper, upper.slice(0, 1) + lower.slice(1)])] : [lower]).map((form) => `%${form.replace(/[\\%_]/g, "\\$&")}%`);
		return this.db.all(`SELECT text, entry, who, at FROM recall_docs WHERE conversation = ? AND entry < ? AND (${forms.map(() => "text LIKE ? ESCAPE '\\'").join(" OR ")}) ORDER BY entry DESC LIMIT ?`, [conversation, before, ...forms, limit]);
	}

	/** An archived original by its excerpt ID, with the message before and after it. */
	zoom(conversation: number, id: string): { before?: RecallDoc; doc: RecallDoc; after?: RecallDoc } | undefined {
		const entry = Number(/^r?(\d+)$/.exec(id.trim())?.[1] ?? Number.NaN);
		if (!Number.isFinite(entry)) return undefined;
		const read = (sql: string) => {
			const row = this.db.all(sql, [conversation, entry])[0];
			return row === undefined ? undefined : { entry: Number(row.entry), who: String(row.who) as RecallDoc["who"], at: Number(row.at), text: String(row.text) };
		};
		const doc = read("SELECT text, entry, who, at FROM recall_docs WHERE conversation = ? AND entry = ?");
		if (doc === undefined) return undefined;
		const before = read("SELECT text, entry, who, at FROM recall_docs WHERE conversation = ? AND entry < ? ORDER BY entry DESC LIMIT 1");
		const after = read("SELECT text, entry, who, at FROM recall_docs WHERE conversation = ? AND entry > ? ORDER BY entry ASC LIMIT 1");
		return { before, doc, after };
	}
}
