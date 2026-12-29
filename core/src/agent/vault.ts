// The vault layer: knowledge as plain files in the device's vault folder (docs/architecture/vault.md). Every write is
// an outbox entry committed with the run that made it; the materializer then writes the file atomically, and a file
// that changed underneath an edit is never overwritten: the app's version is saved beside it as a conflict copy.

import { defineDoc, type Tx } from "@earendil-works/pi-durable";
import { fromHost } from "../host/hostcall.ts";
import { native as host } from "../host/native.ts";
import type { DatasetWrite } from "./datasets.ts";
import { refuse } from "./said.ts";

/** The host returns `undefined` for a missing file; the vault layer says `null`. */
const native = { ...host, vaultRead: (root: "vault" | "data", path: string): string | null => host.vaultRead(root, path) ?? null };

export type OutboxEntry = { id: string; path: string; baseHash: string | null; content: string | null; botId: string; at: number };
/** `entries` are writes to vault files, `data` changes to datasets; each list applies in order. */
export type OutboxState = { next: number; entries: OutboxEntry[]; data?: DatasetWrite[]; /** Recent dataset changes, oldest first, and why one failed. */ queued?: { id: string; failed?: string }[]; [key: string]: any };

export const OutboxDoc = defineDoc<OutboxState>({
	kind: "app.outbox",
	version: 1,
	scope: "session",
	initial: () => ({ next: 1, entries: [] }),
	checkpointWhen: () => false,
});

/** How many dataset changes the outbox remembers after they are written. */
const REMEMBERED = 500;

/** Queues a dataset change in the caller's commit; the materializer applies it after the commit is stored. `id` names
 * the call that makes it: a call that runs again after a crash finds its change already queued, or written, and never
 * makes it twice, so it can't undo what came after. */
export async function queueData(tx: Tx, id: string, write: DatasetWrite extends infer W ? (W extends DatasetWrite ? Omit<W, "id" | "at"> : never) : never): Promise<string> {
	const outbox = await tx.doc(OutboxDoc);
	// Read back after the first assignment: only the document's own copy is saved, not the array assigned to it.
	if (outbox.data === undefined) outbox.data = [];
	if (outbox.queued === undefined) outbox.queued = [];
	if (outbox.queued.some((q) => q.id === id)) return id;
	outbox.data.push({ ...write, id, at: Date.now() } as DatasetWrite);
	outbox.queued.push({ id });
	if (outbox.queued.length > REMEMBERED) {
		// One still waiting to be written is never forgotten, however many came after it.
		const waiting = new Set(outbox.data.map((e) => e.id));
		const oldest = outbox.queued.findIndex((q) => !waiting.has(q.id));
		if (oldest >= 0) outbox.queued.splice(oldest, 1);
	}
	return id;
}

/** FNV-1a over UTF-16 units: the content hash the outbox checks a file against. */
export function hash(text: string | null | undefined): string | null {
	if (text === null || text === undefined) return null;
	let h = 0x811c9dc5;
	for (let i = 0; i < text.length; i++) {
		h ^= text.charCodeAt(i);
		h = Math.imul(h, 0x01000193);
	}
	return (h >>> 0).toString(16).padStart(8, "0") + text.length.toString(16);
}

const SECRET_PATTERNS = [
	/\bsk-[A-Za-z0-9_-]{20,}/,
	/\bsk-ant-[A-Za-z0-9_-]{20,}/,
	/\bAKIA[0-9A-Z]{16}\b/,
	/\bgh[pousr]_[A-Za-z0-9]{30,}/,
	/\bxox[abposr]-[A-Za-z0-9-]{10,}/,
	/-----BEGIN [A-Z ]*PRIVATE KEY-----/,
	/\bAIza[0-9A-Za-z_-]{35}\b/,
];

/** Whether text holds something that looks like a credential; such text never enters the vault. */
export function looksSecret(text: string): boolean {
	return SECRET_PATTERNS.some((pattern) => pattern.test(text));
}

export type Fact = { id: string; tag: "pinned" | "aging" | "perishable"; until?: string; date: string; text: string };
export type Note = { id: string; path: string; title: string; tags: string[]; created: string; source?: string; body: string; mtime: number };
/** A file in a bot's `assets/`, with what its sidecar says of it. */
export type Asset = { id: string; path: string; name: string; type: string; kind: "photo" | "document"; size: number; at: number; text: string };
export type Skill = { id: string; name: string; description: string; body: string; path: string };

/** `lists`: the keys whose value is a YAML list, `[a, b]` or an item a line. */
function parseFrontmatter(text: string): { meta: Record<string, string>; lists: Record<string, string[]>; body: string } {
	const match = /^---\n([\s\S]*?)\n---\n?/.exec(text);
	if (match === null) return { meta: {}, lists: {}, body: text };
	const meta: Record<string, string> = {};
	const lists: Record<string, string[]> = {};
	/** The key without a value just read, which the items on the next lines belong to. */
	let open: string | undefined;
	for (const line of match[1]!.split("\n")) {
		const m = /^([A-Za-z_][\w-]*):\s*(.*)$/.exec(line);
		const item = /^\s*-\s+(.*)$/.exec(line);
		if (m) {
			const value = m[2]!.trim();
			meta[m[1]!] = value.replace(/^"(.*)"$/, "$1");
			if (/^\[.*\]$/.test(value)) lists[m[1]!] = inlineList(value.slice(1, -1));
			open = value === "" ? m[1]! : undefined;
		} else if (item && open !== undefined) (lists[open] ??= []).push(unquoted(item[1]!));
	}
	return { meta, lists, body: text.slice(match[0].length) };
}

/** A YAML value without its quotes. */
function unquoted(value: string): string {
	const text = value.trim();
	if (/^'.*'$/.test(text)) return text.slice(1, -1).replace(/''/g, "'");
	if (!/^".*"$/.test(text)) return text;
	try {
		return String(JSON.parse(text));
	} catch {
		return text.slice(1, -1);
	}
}

/** The items between the brackets of `[a, "b, c"]`: a comma inside quotes separates nothing. */
const inlineList = (text: string) => [...text.matchAll(/\s*("(?:[^"\\]|\\.)*"|'(?:[^']|'')*'|[^,]*?)\s*(?:,|$)/g)].map((m) => unquoted(m[1]!)).filter(Boolean);

function frontmatter(meta: Record<string, string | string[] | undefined>, body: string): string {
	// Quoted when YAML would read it as something else.
	const item = (text: string) => (/^[\p{L}\p{N}_][\p{L}\p{N}_ ./-]*$/u.test(text) ? text : JSON.stringify(text));
	const lines = Object.entries(meta)
		.filter(([, v]) => v !== undefined && v.length > 0)
		.map(([k, v]) => `${k}: ${Array.isArray(v) ? `[${v.map(item).join(", ")}]` : /[:#\n"]/.test(v!) ? JSON.stringify(v) : v}`);
	return `---\n${lines.join("\n")}\n---\n\n${body.trim()}\n`;
}

/** A bot's `Bot.md` as the app writes it. */
function botFile(id: string, name: string): string {
	return frontmatter({ id, name }, `# ${name}\n\nThis folder is ${name}'s part of your Divergent vault.`);
}

export function shortId(): string {
	return Array.from(crypto.getRandomValues(new Uint8Array(4)), (b) => b.toString(36).padStart(2, "0")).join("").slice(0, 6);
}

function today(): string {
	return new Intl.DateTimeFormat("en-CA", { year: "numeric", month: "2-digit", day: "2-digit" }).format(Date.now());
}

export function parseFacts(text: string): Fact[] {
	const facts: Fact[] = [];
	for (const line of text.split("\n")) {
		const m = /^- \[(pinned|aging|perishable(?: until (\d{4}-\d{2}-\d{2}))?)\]\s+(\d{4}-\d{2}-\d{2})\s+(.*?)(?:\s+\^([a-z0-9]+))?\s*$/.exec(line);
		if (m === null) continue;
		const tag = m[1]!.startsWith("perishable") ? "perishable" : (m[1] as "pinned" | "aging");
		facts.push({ id: m[5] ?? shortId(), tag, until: m[2], date: m[3]!, text: m[4]! });
	}
	return facts;
}

export function serializeFacts(facts: Fact[]): string {
	const order = { pinned: 0, aging: 1, perishable: 2 } as const;
	const sorted = [...facts].sort((a, b) => order[a.tag] - order[b.tag] || (a.date < b.date ? 1 : -1));
	const lines = sorted.map((f) => `- [${f.tag === "perishable" ? `perishable until ${f.until ?? today()}` : f.tag}] ${f.date} ${f.text.replace(/\n/g, " ")} ^${f.id}`);
	return `# Facts\n\n${lines.join("\n")}\n`;
}

/** The shared folder of the device's skills, at the top of the vault. */
const SKILLS = "skills";
/** The vault's own folders at its top, which no bot's folder may take the name of. */
export const VAULT_FOLDERS = [SKILLS, "import"];

type Entry = { path: string; dir: boolean; size: number; mtime: number; link: boolean };

export class Vault {
	/** Where the last look through a bot's `assets/` found each file, by ID: only where to look first for one of them. */
	private readonly assetPaths = new Map<string, Map<string, string>>();
	/** Where the last look through a bot's `notes/` found each note, by ID: only where to look first for one of them. */
	private readonly notePaths = new Map<string, Map<string, string>>();

	constructor(private readonly folderOf: (botId: string) => string) {}

	location(): string {
		return native.vaultLocation("vault");
	}

	/** The file as the agent should see it: a pending outbox write wins over the disk. */
	read(path: string, pending: OutboxEntry[] = []): string | null {
		for (let i = pending.length - 1; i >= 0; i--) if (pending[i]!.path === path) return pending[i]!.content;
		return native.vaultRead("vault", path);
	}

	ensureBot(botId: string, name: string): void {
		const folder = this.folderOf(botId);
		if (native.vaultStat("vault", `${folder}/Bot.md`) === "") {
			native.vaultWrite("vault", `${folder}/Bot.md`, botFile(botId, name));
		}
		if (native.vaultStat("vault", `${folder}/Facts.md`) === "") native.vaultWrite("vault", `${folder}/Facts.md`, serializeFacts([]));
		if (native.vaultStat("vault", "Import") === "") native.vaultWrite("vault", "Import/README.md", "Drop CSV, JSON or SQLite files here to import them as datasets.\n");
	}

	/** Queues a renamed bot's new name in its `Bot.md`. Its folder keeps its place, and what the user wrote in the file stays. */
	async renameBot(tx: Tx, botId: string, from: string, to: string): Promise<void> {
		const path = `${this.folderOf(botId)}/Bot.md`;
		const text = this.read(path);
		if (text === null) return;
		const line = botFile(botId, to).split("\n").find((l) => l.startsWith("name: ")) ?? "";
		const next = text === botFile(botId, from) ? botFile(botId, to) : text.replace(/^(---\n(?:(?!---\n)[^\n]*\n)*?)name: [^\n]*/, (_, before: string) => before + line);
		if (next !== text) await this.queue(tx, botId, path, next);
	}

	/** Queues a write in the caller's commit; `materialize()` writes it after the commit is stored. */
	async queue(tx: Tx, botId: string, path: string, content: string | null, baseHash?: string | null): Promise<void> {
		if (content !== null && looksSecret(content)) throw refuse("vault.secret");
		const outbox = await tx.doc(OutboxDoc);
		const base = baseHash !== undefined ? baseHash : hash(this.read(path, outbox.entries as OutboxEntry[]));
		outbox.entries.push({ id: `w${outbox.next++}`, path, baseHash: base, content, botId, at: Date.now() });
	}

	/**
	 * Writes pending entries to their files. A file whose hash no longer matches the base keeps its content; the app's
	 * version goes beside it as `<name> (conflict <date>).md`. Returns the conflicts, for cards.
	 */
	materialize(entries: readonly OutboxEntry[]): { path: string; copy: string; botId: string }[] {
		const conflicts: { path: string; copy: string; botId: string }[] = [];
		for (let i = 0; i < entries.length; i++) {
			const entry = entries[i]!;
			const current = native.vaultRead("vault", entry.path);
			const currentHash = hash(current);
			// A later entry of the same file is on disk: a run before a crash got that far, and this one is behind it.
			let superseded = false;
			for (let j = i + 1; j < entries.length; j++) {
				const later = entries[j]!;
				if (later.path === entry.path && hash(later.content) === currentHash) {
					superseded = true;
					break;
				}
			}
			if (superseded) continue;
			if (currentHash === hash(entry.content)) continue;
			// A base of `null` says there was no file: one that appeared since is a change like any other.
			if (current !== null && currentHash !== entry.baseHash) {
				if (entry.content === null) continue;
				const copy = this.conflictPath(entry.path, entry.content);
				if (copy === undefined) continue;
				native.vaultWrite("vault", copy, entry.content);
				conflicts.push({ path: entry.path, copy, botId: entry.botId });
				continue;
			}
			if (entry.content === null) native.vaultRemove("vault", entry.path);
			else native.vaultWrite("vault", entry.path, entry.content);
		}
		return conflicts;
	}

	/** Where a conflict copy goes: never over an earlier copy. Undefined when this very copy is there already (a replay
	 * after a crash). */
	private conflictPath(path: string, content: string): string | undefined {
		const m = /^(.*?)(\.[a-z]+)?$/is.exec(path)!;
		for (let n = 1; ; n++) {
			const copy = `${m[1]} (conflict ${today()}${n > 1 ? ` ${n}` : ""})${m[2] ?? ".md"}`;
			const there = native.vaultRead("vault", copy);
			if (there === null) return copy;
			if (there === content) return undefined;
		}
	}

	/** Where a bot's standing rules were before its Persona held them (persona.ts `foldDirections`). */
	directionsPath(botId: string): string {
		return `${this.folderOf(botId)}/Directions.md`;
	}

	factsPath(botId: string): string {
		return `${this.folderOf(botId)}/Facts.md`;
	}

	facts(botId: string, pending: OutboxEntry[] = []): Fact[] {
		const text = this.read(this.factsPath(botId), pending) ?? "";
		const now = today();
		return parseFacts(text).filter((f) => f.tag !== "perishable" || (f.until ?? now) >= now);
	}

	notes(botId: string, pending: OutboxEntry[] = []): Note[] {
		return this.noteFiles(botId, pending).map(({ note }) => note);
	}

	/** The bot's notes, each with the text of its file it was read from, whose hash is the note's version. */
	noteFiles(botId: string, pending: OutboxEntry[] = []): { note: Note; text: string }[] {
		const folder = `${this.folderOf(botId)}/notes`;
		const listing = JSON.parse(native.vaultList("vault", folder, true) || "[]") as { path: string; dir: boolean; mtime: number }[];
		const notes: { note: Note; text: string }[] = [];
		const seen = new Set<string>();
		for (const entry of listing) {
			if (entry.dir || !entry.path.endsWith(".md") || /\(conflict /.test(entry.path)) continue;
			const text = this.read(entry.path, pending);
			seen.add(entry.path);
			if (text === null) continue;
			notes.push({ note: this.parseNote(entry.path, text, entry.mtime), text });
		}
		// Not written yet: the last thing said of each counts.
		for (const { botId: of, path, content, at } of [...pending].reverse()) {
			if (of !== botId || !path.startsWith(`${folder}/`) || seen.has(path)) continue;
			seen.add(path);
			if (content !== null) notes.push({ note: this.parseNote(path, content, at), text: content });
		}
		notes.sort((a, b) => b.note.mtime - a.note.mtime);
		const found = new Map<string, string>();
		for (const { note } of notes) if (!found.has(note.id)) found.set(note.id, note.path);
		this.notePaths.set(botId, found);
		return notes;
	}

	/** Remembers where a note's file lives so a single-note read or save checks there first. */
	rememberNote(botId: string, id: string, path: string): void {
		let map = this.notePaths.get(botId);
		if (map === undefined) this.notePaths.set(botId, (map = new Map()));
		map.set(id, path);
	}

	/** One of the bot's notes, with the text its version hashes. Checks where it was last seen before scanning all notes. */
	noteFile(botId: string, id: string, pending: OutboxEntry[] = []): { note: Note; text: string } | undefined {
		const folder = `${this.folderOf(botId)}/notes`;
		const path = this.notePaths.get(botId)?.get(id);
		if (path !== undefined && path.startsWith(`${folder}/`) && path.endsWith(".md") && !/\(conflict /.test(path)) {
			const text = this.read(path, pending);
			if (text !== null) {
				let mtime = 0;
				const pendingHit = [...pending].reverse().find((e) => e.path === path);
				if (pendingHit !== undefined) mtime = pendingHit.at;
				else {
					const stat = native.vaultStat("vault", path);
					if (stat !== "") mtime = (JSON.parse(stat) as { mtime: number }).mtime;
				}
				const note = this.parseNote(path, text, mtime);
				if (note.id === id) return { note, text };
			}
		}
		return this.noteFiles(botId, pending).find(({ note }) => note.id === id);
	}

	parseNote(path: string, text: string, mtime: number): Note {
		const { meta, lists, body } = parseFrontmatter(text);
		const fileTitle = path.split("/").pop()!.replace(/\.md$/, "").replace(/^\d{4}-\d{2} /, "");
		const heading = /^#\s+(.+)$/m.exec(body)?.[1];
		return {
			id: meta.id ?? `p:${path}`,
			path,
			title: meta.title || heading || fileTitle,
			// Text rather than a list, as the app once wrote them: commas or spaces between tags.
			tags: (lists.tags ?? (meta.tags ?? "").split(/[,\s]+/)).map((t) => t.replace(/^#/, "").trim()).filter(Boolean),
			created: meta.created ?? "",
			source: meta.source,
			body: body.trim(),
			mtime,
		};
	}

	/** The file of a new note, named by month and title. A title another note already has gets a number, so a new note
	 * never replaces one; the same note (its `id`, on a retry) keeps its file. */
	notePath(botId: string, title: string, id: string, pending: OutboxEntry[] = []): string {
		const clean = title.replace(/[\\/:*?"<>|#^[\]]/g, " ").replace(/\s+/g, " ").trim().slice(0, 80) || "Untitled";
		for (let n = 1; ; n++) {
			const path = `${this.folderOf(botId)}/notes/${today().slice(0, 7)} ${clean}${n > 1 ? ` ${n}` : ""}.md`;
			const there = this.read(path, pending);
			if (there === null || parseFrontmatter(there).meta.id === id) return path;
		}
	}

	/** The bot's files, the latest first. One without a sidecar, put there by hand, goes by its path. */
	assets(botId: string): Asset[] {
		const listing = JSON.parse(native.vaultList("vault", `${this.folderOf(botId)}/assets`, true) || "[]") as Entry[];
		const files = listing.filter((e) => !e.dir && !e.link && !e.path.split("/").pop()!.startsWith("."));
		const paths = new Set(files.map((e) => e.path));
		const assets = files
			.filter((e) => !(e.path.endsWith(".md") && paths.has(e.path.slice(0, -3))))
			.map((e) => this.readAsset(e, paths.has(`${e.path}.md`)))
			.sort((a, b) => b.at - a.at);
		const found = new Map<string, string>();
		for (const { id, path } of assets) if (!found.has(id)) found.set(id, path);
		this.assetPaths.set(botId, found);
		return assets;
	}

	/** One of the bot's files. It is looked for where it was last seen, and read again there; when it isn't there any more,
	 * all of them are looked through. */
	asset(botId: string, id: string): Asset | undefined {
		const path = this.assetPaths.get(botId)?.get(id);
		const asset = path === undefined ? undefined : this.assetAt(botId, path);
		return asset?.id === id ? asset : this.assets(botId).find((a) => a.id === id);
	}

	/** The file at `path`, by the rules of `assets()`: in the bot's own folder, with nothing hidden and no link on the way. */
	private assetAt(botId: string, path: string): Asset | undefined {
		const folder = `${this.folderOf(botId)}/assets`;
		if (!path.startsWith(`${folder}/`)) return undefined;
		const entry = (at: string): Entry | undefined => {
			try {
				const stat = native.vaultStat("vault", at);
				return stat === "" ? undefined : (JSON.parse(stat) as Entry);
			} catch {
				// A link out of the vault, which the host refuses.
				return undefined;
			}
		};
		const isFile = (e: Entry | undefined) => e !== undefined && !e.dir && !e.link;
		const names = path.slice(folder.length + 1).split("/");
		if (names.some((name) => name.startsWith("."))) return undefined;
		let at = folder;
		for (const name of names.slice(0, -1)) {
			at += `/${name}`;
			const e = entry(at);
			if (e === undefined || !e.dir || e.link) return undefined;
		}
		const file = entry(path);
		if (file === undefined || !isFile(file)) return undefined;
		// The sidecar of another file is no file of its own.
		if (path.endsWith(".md") && isFile(entry(path.slice(0, -3)))) return undefined;
		return this.readAsset(file, isFile(entry(`${path}.md`)));
	}

	private readAsset(e: Entry, hasSidecar: boolean): Asset {
		const sidecar = hasSidecar ? native.vaultRead("vault", `${e.path}.md`) : null;
		const { meta, body } = parseFrontmatter(sidecar ?? "");
		const file = e.path.split("/").pop()!;
		// What the sidecar says it is counts: a text may be named like a picture.
		const type = meta.type ?? (/\.png$/i.test(file) ? "image/png" : /\.jpe?g$/i.test(file) ? "image/jpeg" : "application/octet-stream");
		return {
			id: meta.id ?? `p:${e.path}`,
			path: e.path,
			name: meta.name || file,
			type,
			kind: type.startsWith("image/") ? "photo" : "document",
			size: e.size,
			at: Date.parse(meta.added ?? "") || e.mtime,
			text: body.trim(),
		};
	}

	/** Saves a file you sent as it is, with its sidecar beside it. A name that is taken gets a number. */
	saveAsset(botId: string, file: { name: string; type: string; data: string; text?: string }): Asset {
		const said = file.name.replace(/[\\/:*?"<>|#^[\]\p{Cc}]/gu, " ").replace(/\s+/g, " ").trim().replace(/^\.+/, "");
		const [, stem = "", ending = ""] = /^(.*?)(\.[A-Za-z0-9]{1,8})?$/s.exec(said)!;
		// The picture's own format names it: a HEIC that came as a JPEG is one.
		// A PDF's text without the PDF (from a paired device) is a text.
		const extension = file.type === "application/pdf" ? ".pdf" : /^\.pdf$/i.test(ending) ? ".txt" : file.type === "image/png" ? ".png" : file.type === "image/jpeg" ? (/^\.jpe?g$/i.test(ending) ? ending : ".jpg") : ending || ".txt";
		// Short enough for a file system with its number, its sidecar's ending and an atomic write's.
		const clean = [...stem].slice(0, 48).join("").trim() || "Untitled";
		const at = Date.now();
		const folder = `${this.folderOf(botId)}/assets/${today().slice(0, 7).replace("-", "/")}`;
		for (let n = 1; ; n++) {
			const name = `${clean}${n > 1 ? ` ${n}` : ""}${extension}`;
			const path = `${folder}/${name}`;
			if (native.vaultStat("vault", path) !== "" || native.vaultStat("vault", `${path}.md`) !== "") continue;
			const id = `f${shortId()}`;
			const asset: Asset = { id, path, name, type: file.type, kind: file.type.startsWith("image/") ? "photo" : "document", size: 0, at, text: file.text ?? "" };
			try {
				native.vaultWriteBase64(path, file.data);
				native.vaultWrite("vault", `${path}.md`, frontmatter({ id, name, type: file.type, source: "attachment", added: new Date(at).toISOString() }, asset.text));
			} catch (error) {
				this.removeAsset(asset);
				throw error;
			}
			return asset;
		}
	}

	/** Takes back a file whose message wasn't stored. */
	removeAsset(asset: Asset): void {
		native.vaultRemove("vault", `${asset.path}.md`);
		native.vaultRemove("vault", asset.path);
	}

	/** A file as base64, or its small picture. */
	assetData(asset: Asset): string | null {
		return native.vaultReadBase64(asset.path) ?? null;
	}
	assetThumb(asset: Asset, side: number): Promise<string | null> {
		return fromHost((id) => native.vaultThumb(id, asset.path, side));
	}

	/** The files whose name or text has any of the words. */
	searchAssets(botId: string, query: string, limit = 20): Asset[] {
		const words = query.toLowerCase().split(/\s+/).filter(Boolean);
		return this.assets(botId).filter((a) => words.length === 0 || words.some((w) => `${a.name}\n${a.text}`.toLowerCase().includes(w))).slice(0, limit);
	}

	noteText(note: { id: string; title: string; tags: string[]; created?: string; source?: string; body: string }): string {
		return frontmatter({ id: note.id, title: note.title, tags: note.tags, created: note.created || today(), source: note.source }, note.body);
	}

	/** The device's skills, which every bot has. */
	skills(): Skill[] {
		return this.skillFiles(SKILLS).map((path) => this.parseSkill(path));
	}

	private skillFiles(folder: string): string[] {
		const listing = JSON.parse(native.vaultList("vault", folder, false) || "[]") as { path: string; dir: boolean }[];
		return listing.filter((e) => !e.dir && e.path.endsWith(".md") && !/\(conflict /.test(e.path)).map((e) => e.path);
	}

	/** Brings the skills kept in one bot's folder to the shared one, so every bot has them. A name taken by another skill
	 * gets the bot's name added. A file goes from its old place only once the new one holds the same text, so a crash or
	 * a failed write between the two loses nothing. */
	gatherSkills(bot: { id: string; name: string }): void {
		const suffix = (bot.name.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-+|-+$/g, "") || bot.id).slice(0, 12);
		for (const from of this.skillFiles(`${this.folderOf(bot.id)}/${SKILLS}`)) {
			const text = native.vaultRead("vault", from);
			if (text === null) continue;
			const skill = this.parseSkill(from);
			for (let n = 0; ; n++) {
				const name = n === 0 ? skill.name : `${skill.name.slice(0, 30)}-${suffix}${n > 1 ? `-${n}` : ""}`;
				const to = this.skillPath(name);
				const moved = n === 0 ? text : this.skillText({ ...skill, id: name, name });
				const there = native.vaultRead("vault", to);
				if (there !== null && there !== moved) continue;
				if (there === null) native.vaultWrite("vault", to, moved);
				if (native.vaultRead("vault", to) === moved) native.vaultRemove("vault", from);
				break;
			}
		}
	}

	private parseSkill(path: string): Skill {
		const { meta, body } = parseFrontmatter(native.vaultRead("vault", path) ?? "");
		const name = meta.name ?? path.split("/").pop()!.replace(/\.md$/, "");
		return { id: meta.id ?? name, name, description: meta.description ?? "", body: body.trim(), path };
	}

	skillText(skill: { id: string; name: string; description: string; body: string }): string {
		return frontmatter({ id: skill.id, name: skill.name, description: skill.description }, skill.body);
	}

	skillPath(name: string): string {
		return `${SKILLS}/${name.replace(/[^a-z0-9-]/gi, "-").toLowerCase()}.md`;
	}

	/** Literal, case-insensitive search over the bot's notes and skills: titles, tags and text. */
	search(botId: string, query: string, limit = 50, pending: OutboxEntry[] = []): { id: string; path: string; title: string; snippet: string; tags: string[] }[] {
		const q = query.toLowerCase().trim();
		const words = q.split(/\s+/).filter(Boolean);
		const results: { id: string; path: string; title: string; snippet: string; tags: string[]; score: number }[] = [];
		for (const note of this.notes(botId, pending)) {
			const hay = `${note.title}\n${note.tags.join(" ")}\n${note.body}`.toLowerCase();
			const score = words.reduce((s, w) => s + (hay.includes(w) ? (note.title.toLowerCase().includes(w) ? 3 : 1) : 0), 0);
			if (words.length > 0 && score === 0) continue;
			const index = words.length > 0 ? hay.indexOf(words[0]!) : 0;
			const body = note.body.replace(/\s+/g, " ");
			const start = Math.max(0, index - 60);
			results.push({ id: note.id, path: note.path, title: note.title, tags: note.tags, snippet: body.slice(start, start + 200), score });
		}
		return results.sort((a, b) => b.score - a.score).slice(0, limit).map(({ score: _s, ...r }) => r);
	}

	size(): { files: number; bytes: number } {
		const listing = JSON.parse(native.vaultList("vault", ".", true) || "[]") as { path: string; dir: boolean; size: number }[];
		let files = 0;
		let bytes = 0;
		for (const entry of listing) {
			if (entry.dir || entry.path.split("/").some((part) => part.startsWith("."))) continue;
			files++;
			bytes += entry.size;
		}
		return { files, bytes };
	}
}
