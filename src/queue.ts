// What you write without a connection waits on this device and goes in order once the space is there
// (docs/architecture/devices.md "The queue"). The native side keeps it sealed; this decides what goes when. A message's
// request ID is made when you send it, so one the space took before the connection ended arrives once.

import { batch, computed, effect, signal, untracked } from "nsh";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";
import { type Citation, inSpace, type Item, itemsOf, requestId, requestOf, SpaceAwayError, spaceStatus, spaceThere, spaceView, submit } from "./agent";
import { type Draft, upload } from "./attachments";
import { errorText } from "./errors";
import { toastError } from "./ui";

export type Queued = {
	kind: "queued";
	/** The request's ID, which never changes: the space knows the message again by it. */
	id: string;
	bot: string;
	text: string;
	citations: Citation[];
	files: Draft[];
	at: number;
	/** The space refused it, or it is old and you haven't said to send it: it stays until you do something. */
	error?: string;
	confirmed?: boolean;
};

/** An edit of a note, with the version it began from: when the note changed meanwhile, the space keeps both. */
export type WaitingNote = { kind: "note"; id: string; bot: string; note: string; /** The space has no such note yet. */ fresh: boolean; title: string; body: string; tags: string[]; version?: string; at: number; error?: string };

/** A tap on a page. `base` is what its control sends whatever you do with it, `extra` what you chose there; `was` is
 * whether a box was ticked before. */
export type WaitingTap = { kind: "tap"; id: string; bot: string; artifact: string; action: string; base: Record<string, unknown>; extra: Record<string, unknown>; was?: boolean; /** The latest one counts, as of a switch or a slider. */ choice?: boolean; at: number; error?: string };

type Waiting = Queued | WaitingNote | WaitingTap;

/** What a message asked for may be past after this long. */
const OLD = 24 * 60 * 60 * 1000;

const queue = signal<Waiting[]>([]);
/** The one on its way, which can't be changed any more. */
const going = signal<string | null>(null);
/** Taken by the space, and not in its Thread here yet. */
const taken = signal<string | null>(null);

export const queuedFor = (bot: string) => queue().filter((q): q is Queued => q.kind === "queued" && q.bot === bot);
export const waitingNotes = (bot: string) => queue().filter((q): q is WaitingNote => q.kind === "note" && q.bot === bot);
export const waitingTaps = (artifact: string) => queue().filter((q): q is WaitingTap => q.kind === "tap" && q.artifact === artifact);
/** How often a waiting edit reached its note: the pages that list notes read them again. */
const saved = signal(0);
export const notesSaved = () => saved();
export const isGoing = (id: string) => going() === id;
export const isTaken = (id: string) => taken() === id;
/** It was written so long ago that it asks before it goes. */
export const asksFirst = (q: Waiting) => q.kind === "queued" && !q.error && !q.confirmed && Date.now() - q.at > OLD;

/** Sent or taken out while the app runs: what was read from the disk before that doesn't bring one back. */
const over = new Set<string>();
const drop = (id: string) => {
	over.add(id);
	queue.update((all) => all.filter((q) => q.id !== id));
};

const change = (to: Waiting) => queue.update((all) => all.map((q) => (q.id === to.id ? to : q)));
const keep = async (q: Waiting) => {
	await Agent.spaceQueuePut(q.id, JSON.stringify(q));
};

/** Sends a message, or lets it wait where the space can't be reached. Rejects when the space refuses it, or when it
 * can't be kept: then it is still the composer's. */
export async function sendOrWait(bot: string, text: string, citations: Citation[] = [], files: Draft[] = []): Promise<void> {
	await goOrWait({ kind: "queued", id: requestId("submit"), bot, text, citations, files, at: Date.now() });
}

/** Resolves whether it went; `false` when it waits. */
async function goOrWait(q: Waiting): Promise<boolean> {
	// Behind what waits already for the same bot.
	if (untracked(spaceThere) && !untracked(queue).some((other) => other.bot === q.bot && !other.error && !asksFirst(other))) {
		try {
			await deliver(q);
			return true;
		} catch (error) {
			if (!(error instanceof SpaceAwayError)) throw error;
		}
	}
	await keep(q);
	queue.update((all) => [...all, q]);
	void flush();
	return false;
}

/** The version a waiting edit made of its note, for a page that is still open on the one before. */
const since = new Map<string, { from?: string; to: string }>();

/** Saves a note, or lets the edit wait. One that waits already is replaced: a note has one waiting edit, from the version
 * the first began from. Resolves whether the space has it. */
export async function saveOrWait(edit: Omit<WaitingNote, "kind" | "id" | "at" | "error">): Promise<boolean> {
	const before = untracked(() => waitingNotes(edit.bot)).find((q) => q.note === edit.note && untracked(going) !== q.id && untracked(taken) !== q.id);
	const moved = since.get(edit.note);
	const next: WaitingNote = { kind: "note", id: requestId("note-save"), at: Date.now(), ...edit, ...(moved && moved.from === edit.version && { version: moved.to, fresh: false }), ...(before && { version: before.version, fresh: before.fresh }) };
	if (!before) return goOrWait(next);
	// The new one is on the disk before the old one goes.
	await keep(next);
	queue.update((all) => [...all, next]);
	await takeOut(before);
	void flush();
	return false;
}

/** Runs a page's action, or lets the tap wait. A choice made again takes the place of the one that waits. */
export async function tapOrWait(tap: Omit<WaitingTap, "kind" | "id" | "at">): Promise<void> {
	const before = tap.choice ? untracked(() => waitingTap(tap.artifact, tap.action, tap.base)) : undefined;
	if (before) await takeOut(before);
	await goOrWait({ kind: "tap", id: requestId("act"), at: Date.now(), ...tap });
}

const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);
/** The latest tap that waits on one control. */
export const waitingTap = (artifact: string, action: string, base: Record<string, unknown>) => waitingTaps(artifact).findLast((q) => q.action === action && same(q.base, base));

async function deliver(q: Waiting) {
	if (q.kind === "queued") {
		await upload(q.bot, q.files);
		await submit(q.text, "typed", q.citations, q.files.map((f) => f.id), q.bot, q.id);
	} else if (q.kind === "tap") {
		await requestOf(q.bot, "act", { requestId: q.id, artifactId: q.artifact, action: q.action, args: { ...q.base, ...q.extra }, at: q.at });
	} else {
		// Nobody is at the page any more for one that waited: the space keeps both instead of refusing it.
		const waited = untracked(queue).some((other) => other.id === q.id);
		const { version } = (await requestOf<{ version?: string } | undefined>(q.bot, "note-save", { requestId: q.id, ...(q.fresh ? { draftId: q.note } : { id: q.note, draftId: q.note }), title: q.title, body: q.body, tags: q.tags, version: q.version, ...(waited && { waited }) })) ?? {};
		if (version !== undefined) since.set(q.note, { from: q.version, to: version });
		// An edit made while this one was on its way began from it.
		for (const later of untracked(() => waitingNotes(q.bot)).filter((other) => other.note === q.note && other.id !== q.id)) {
			const next = { ...later, fresh: false, version: version ?? later.version };
			change(next);
			await keep(next).catch((error) => console.error("queue", error));
		}
	}
}

/** Takes one out. False when it is on its way already. */
export async function takeOut(q: Waiting): Promise<boolean> {
	if (untracked(going) === q.id || untracked(taken) === q.id) return false;
	drop(q.id);
	await Agent.spaceQueueRemove(q.id);
	return true;
}

/** Send, on one that is old or was refused. */
export async function sendNow(q: Queued) {
	const next: Queued = { ...q, error: undefined, confirmed: true };
	change(next);
	await keep(next).catch((error) => console.error("queue", error));
	void flush();
}

let flushing = false;

/** Sends what waits, in the order it was written, while the space is there. */
async function flush() {
	if (flushing) return;
	flushing = true;
	try {
		while (untracked(spaceThere)) {
			const next = untracked(queue).find((q) => !q.error && !asksFirst(q));
			if (!next) return;
			going.set(next.id);
			const before = next.kind === "queued" ? lastEntry(next.bot) : next.kind === "tap" ? revOf(next.artifact) : 0;
			try {
				await deliver(next);
			} catch (error) {
				if (error instanceof SpaceAwayError) return;
				if (next.kind === "tap") {
					// The page changed meanwhile, and the space decides: what it has shows again.
					drop(next.id);
					await Agent.spaceQueueRemove(next.id).catch((failed: unknown) => console.error("queue", failed));
					toastError(t("artifact.actionFailed"), errorText(error));
					continue;
				}
				const refused = { ...next, error: errorText(error) };
				change(refused);
				await keep(refused).catch((failed) => console.error("queue", failed));
				continue;
			}
			taken.set(next.id);
			over.add(next.id);
			// Before it leaves the screen: were the app to end now, it would only be sent again under the same ID.
			await Agent.spaceQueueRemove(next.id).catch((error: unknown) => console.error("queue", error));
			await shows(next, before);
			batch(() => {
				drop(next.id);
				taken.set(null);
				if (next.kind === "note") saved.update((n) => n + 1);
			});
		}
	} finally {
		going.set(null);
		flushing = false;
	}
}

const entryOf = (item: Item) => Number(item.id.slice(1)) || 0;
const lastEntry = (bot: string) => Math.max(0, ...untracked(() => itemsOf(bot)).map(entryOf));

const revOf = (artifact: string) => untracked(spaceView)?.artifacts.find((a) => a.id === artifact)?.rev ?? 0;

/** Waits a moment for its Thread or page to have it, so it changes places with itself. */
async function shows(q: Waiting, before: number) {
	const there = () => (q.kind === "queued" ? itemsOf(q.bot).some((item) => item.kind === "user" && entryOf(item) > before && item.text === q.text) : q.kind === "tap" ? revOf(q.artifact) !== before : true);
	for (let i = 0; i < 30; i++) {
		if (untracked(there)) return;
		await new Promise((r) => setTimeout(r, 50));
	}
}

async function load() {
	const kept = (await Agent.spaceQueue()) as string[];
	const read = kept.map((text) => JSON.parse(text) as Waiting);
	const here = new Set(untracked(queue).map((q) => q.id));
	queue.update((all) => [...all, ...read.filter((q) => !here.has(q.id) && !over.has(q.id))].sort((a, b) => a.at - b.at));
}

let started = false;

export function startQueue() {
	if (started) return;
	started = true;
	// Its text is this space's; a copy that is shut keeps it shut too.
	const shown = computed(() => inSpace() && spaceStatus().copyShut !== true);
	effect(() => {
		const open = shown();
		untracked(() => {
			if (open) void load().catch((error) => console.error("queue", error)).then(flush);
			else queue.set([]);
		});
	});
	effect(() => {
		if (spaceThere()) untracked(() => void flush());
	});
}
