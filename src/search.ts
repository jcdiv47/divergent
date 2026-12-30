// The search over everything of every bot (docs/architecture/app.md "Search"): what this device holds of the space (bots,
// rooms, routines, tasks, pages), each bot's notes, and what was said in each one's Thread, in one list, the newest first.

import { type AppState, type Artifact, type Bot, type Found, inOrder, type Room, type Routine, SEARCH_LIMIT, searchThread, spaceThere, spaceView, requestOf, type Task, timesReached } from "./agent";
import { cleanup, effect, signal, untracked } from "nsh";
import { around, plainExcerpt } from "./format";
import { notesSaved, waitingNotes } from "./queue";
import { say } from "./said";

type Note = { id: string; title: string; tags: string[]; mtime: number; excerpt: string };

/** What was found. `at`: when, where that is known; `order` places it in the list; `text`: the words that matched, where
 * its name didn't. */
export type Hit = { key: string; order: number; at?: number; text?: string } & (
	| { kind: "bot"; bot: Bot }
	| { kind: "room"; room: Room }
	| { kind: "routine"; bot: Bot; routine: Routine }
	| { kind: "task"; bot: Bot; task: Task }
	| { kind: "note"; bot: Bot; note: Note }
	| { kind: "page"; bot: Bot; page: Artifact }
	| { kind: "message"; bot: Bot; found: Found }
);

/** What a bot answered so far. `more`: its Thread may hold matches before the last of these. */
type Answer = { bot: Bot; found: Found[]; notes: Note[]; more: boolean };

/** Typing has paused for this long: the bots are asked. */
const PAUSE = 150;
/** Once one bot has answered, the others have this long before the list shows without them. */
const GRACE = 600;
/** What a bot's notes are is asked once while you type. */
const NOTES_KEPT = 30_000;

/** Whether a name holds the words, or else which of its texts does. */
function match(q: string, name: string, texts: (string | undefined)[] = []): { text?: string } | undefined {
	if (name.toLowerCase().includes(q)) return {};
	const text = texts.find((t) => t?.toLowerCase().includes(q));
	return text === undefined ? undefined : { text };
}

/** The bots and the rooms by name: they have no time, and stand first. */
export function named(s: AppState | null, query: string): Hit[] {
	const q = query.trim().toLowerCase();
	if (!q) return [];
	return [
		...inOrder(s).filter((bot) => match(q, bot.name)).map((bot): Hit => ({ kind: "bot", key: `bot-${bot.id}`, order: Number.POSITIVE_INFINITY, bot })),
		...(s?.rooms ?? []).filter((room) => match(q, room.name)).map((room): Hit => ({ kind: "room", key: `room-${room.id}`, order: Number.POSITIVE_INFINITY, room })),
	];
}

/** The bots, the one whose Thread moved last first: what a phone offers before anything is typed. */
export const recentBots = (s: AppState | null): Hit[] =>
	[...(s?.bots ?? [])].sort((a, b) => (b.at ?? 0) - (a.at ?? 0)).map((bot): Hit => ({ kind: "bot", key: `bot-${bot.id}`, order: bot.at ?? 0, bot }));

/** Whether what was found for earlier words holds these too, where it was found. The bots and the rooms are looked
 * through anew each time. */
function stillHolds(hit: Hit, q: string): boolean {
	const has = (name: string) => (hit.text ?? name).toLowerCase().includes(q);
	switch (hit.kind) {
		case "bot":
		case "room":
			return false;
		case "routine":
			return has(hit.routine.name);
		case "task":
			return has(hit.task.title);
		case "note":
			return has(hit.note.title);
		case "page":
			return has(hit.page.title);
		case "message":
			return has(hit.found.text);
	}
}

/** The routines, tasks and pages of every bot, from the state the space keeps this device at. A routine is as new as its
 * last run; one that hasn't run yet stands before what has a time. */
function things(s: AppState | null, q: string): Hit[] {
	const bots = new Map(s?.bots.map((bot) => [bot.id, bot]));
	const hits: Hit[] = [];
	for (const routine of s?.routines ?? []) {
		const bot = bots.get(routine.botId);
		const found = routine.status !== "done" && match(q, routine.name, [routine.action.kind === "notify" ? routine.action.text : routine.action.instruction, say(routine.schedule)]);
		if (bot && found) hits.push({ kind: "routine", key: `routine-${routine.id}`, order: routine.lastAt ?? Number.MAX_VALUE, at: routine.lastAt, bot, routine, ...found });
	}
	for (const task of s?.tasks ?? []) {
		const bot = bots.get(task.botId);
		const found = match(q, task.title, [task.reports.at(-1)?.summary, task.brief]);
		if (bot && found) hits.push({ kind: "task", key: `task-${task.id}`, order: task.updatedAt, at: task.updatedAt, bot, task, ...found });
	}
	for (const page of s?.artifacts ?? []) {
		const bot = bots.get(page.botId);
		const found = match(q, page.title, [page.summary]);
		if (bot && found) hits.push({ kind: "page", key: `page-${page.id}`, order: page.updatedAt, at: page.updatedAt, bot, page, ...found });
	}
	return hits;
}

const noteHits = ({ bot, notes }: Answer, q: string): Hit[] =>
	notes.flatMap((note): Hit[] => {
		const found = match(q, note.title, [note.excerpt, note.tags.map((tag) => `#${tag}`).join(" ")]);
		return found ? [{ kind: "note", key: `note-${bot.id}-${note.id}`, order: note.mtime, at: note.mtime, bot, note, ...found }] : [];
	});

/** A Thread's matches, the latest first. An older space doesn't say when each was said: such a one stands by the one after
 * it, or by when the Thread last moved, and shows no time. */
function messageHits({ bot, found }: Answer): Hit[] {
	let order = bot.at ?? 0;
	return found.map((f): Hit => {
		order = f.at ?? order;
		return { kind: "message", key: `message-${bot.id}-${f.entryId}`, order, at: f.at, bot, found: f, text: f.text };
	});
}

/** Everything found, the newest first, as far back as every Thread was looked through: what is older waits until the
 * Threads that hold more are asked again, so what comes then only ever follows what shows. */
function merged(first: Hit[], local: Hit[], answers: Answer[], q: string): { hits: Hit[]; older: boolean } {
	const since = Math.max(...answers.filter((a) => a.more).map((a) => a.found.at(-1)?.at ?? 0), Number.NEGATIVE_INFINITY);
	const dated = [...local, ...answers.flatMap((a) => [...noteHits(a, q), ...messageHits(a)])].sort((a, b) => b.order - a.order);
	const hits = dated.filter((hit) => hit.order >= since);
	return { hits: [...first, ...hits], older: Number.isFinite(since) };
}

/** What shows for the words typed. `waiting`: not every bot has answered; `late`: one did after the list showed, and its
 * matches wait to be asked for, so no row moves under a finger. */
export type Results = { query: string; hits: Hit[]; ready: boolean; waiting: string[]; late: boolean; older: boolean; missed: string[] };

const NOTHING: Results = { query: "", hits: [], ready: true, waiting: [], late: false, older: false, missed: [] };

/** One search page's search. `query`: the words as they are typed: each letter narrows what shows at once, and the bots are
 * asked when typing pauses. Call it in the page's body. */
export function createSearch(query: () => string) {
	const results = signal<Results>(NOTHING);
	/** Counts the searches: an answer to an earlier one changes nothing. */
	let current = 0;
	let answers = new Map<string, Answer>();
	let first: Hit[] = [];
	let local: Hit[] = [];
	const notes = new Map<string, { until: number; list: Promise<Note[]> }>();
	let stamp = "";
	// A page that is gone asks nothing more.
	cleanup(() => void current++);

	const notesOf = (bot: string): Promise<Note[]> => {
		const kept = notes.get(bot);
		if (kept && kept.until > Date.now()) return kept.list;
		const list = requestOf<Note[]>(bot, "notes");
		notes.set(bot, { until: Date.now() + NOTES_KEPT, list });
		list.catch(() => notes.delete(bot));
		return list;
	};
	/** The edits that wait to be sent stand in for the notes they change. */
	const withWaiting = (bot: string, list: Note[]): Note[] => {
		const edits = untracked(() => waitingNotes(bot));
		return [...edits.map((e) => ({ id: e.note, title: e.title, tags: e.tags, mtime: e.at, excerpt: e.body })), ...list.filter((n) => !edits.some((e) => e.note === n.id))];
	};
	const show = (more: Partial<Results> = {}) => results.update((r) => ({ ...r, ...merged(first, local, [...answers.values()], r.query.trim().toLowerCase()), ready: true, late: false, ...more }));

	effect(() => {
		const asked = query();
		// Again once the space is there, for what this device lacked.
		const there = spaceThere();
		const next = `${timesReached()}/${notesSaved()}/${there}`;
		untracked(() => {
			if (next !== stamp) notes.clear();
			stamp = next;
			const run = ++current;
			const q = asked.trim().toLowerCase();
			if (!q) return results.set(NOTHING);
			const s = spaceView();
			const bots = inOrder(s);
			answers = new Map();
			first = named(s, q);
			local = things(s, q);
			const kept = results().hits.filter((hit) => stillHolds(hit, q));
			results.set({ query: asked, hits: [...first, ...kept], ready: false, waiting: bots.map((b) => b.name), late: false, older: false, missed: [] });
			if (bots.length === 0) return show({ waiting: [] });
			setTimeout(() => {
				if (run !== current) return;
				let timer: ReturnType<typeof setTimeout> | undefined;
				for (const bot of bots) {
					let failed = false;
					const miss = <T,>(empty: T) => () => ((failed = true), empty);
					void Promise.all([searchThread(bot.id, asked.trim()).catch(miss<Found[]>([])), notesOf(bot.id).catch(miss<Note[]>([]))]).then(([found, list]) => {
						if (run !== current) return;
						answers.set(bot.id, { bot, found, notes: withWaiting(bot.id, list), more: found.length >= SEARCH_LIMIT && found.at(-1)?.at !== undefined });
						const before = results();
						const waiting = before.waiting.filter((name) => name !== bot.name);
						// Without a connection the page says what it searched.
						const missed = failed && there ? [...before.missed, bot.name] : before.missed;
						if (!before.ready) {
							if (waiting.length === 0) {
								clearTimeout(timer);
								return show({ waiting, missed });
							}
							timer ??= setTimeout(() => run === current && !results().ready && show(), GRACE);
							return results.set({ ...before, waiting, missed });
						}
						const known = new Set(before.hits.map((hit) => hit.key));
						const { hits } = merged(first, local, [...answers.values()], q);
						results.set({ ...before, waiting, missed, late: before.late || hits.some((hit) => !known.has(hit.key)) });
					});
				}
			}, PAUSE);
		});
	});

	return {
		results: () => results(),
		/** Shows what came after the list did. */
		showLate: () => show(),
		/** Looks further back in the Threads that hold more. */
		showOlder: async () => {
			const run = current;
			const asked = untracked(results).query.trim();
			const asking = await Promise.allSettled(
				[...answers.values()].filter((a) => a.more).map(async (a) => {
					const found = await searchThread(a.bot.id, asked, a.found.at(-1)!.entryId);
					if (run !== current) return;
					const held = new Set(a.found.map((f) => f.entryId));
					const fresh = found.filter((f) => !held.has(f.entryId));
					answers.set(a.bot.id, { ...a, found: [...a.found, ...fresh], more: fresh.length >= SEARCH_LIMIT });
				}),
			);
			if (run !== current) return;
			show();
			const failed = asking.find((a) => a.status === "rejected");
			if (failed) throw failed.reason;
		},
	};
}

/** The part of a text around the words, without its Markdown, or as it was written where that would hide the match. */
export function aroundMatch(text: string, query: string): string {
	const q = query.trim().toLowerCase();
	const at = text.toLowerCase().indexOf(q);
	const start = Math.max(0, at - 80);
	const cut = `${start > 0 ? "…" : ""}${text.slice(start, at + 240)}`;
	const plain = plainExcerpt(cut);
	return around(plain.toLowerCase().includes(q) ? plain : cut, query);
}
