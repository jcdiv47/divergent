// What you write without a connection waits on this device and goes in order once the space is there
// (docs/architecture/devices.md "The queue"). The native side keeps it sealed; this decides what goes when. A message's
// request ID is made when you send it, so one the space took before the connection ended arrives once.

import { batch, computed, effect, signal, untracked } from "nsh";
import { Agent } from "divergent-native";
import { type Citation, inSpace, type Item, itemsOf, requestId, SpaceAwayError, spaceStatus, spaceThere, submit } from "./agent";
import { type Draft, upload } from "./attachments";
import { errorText } from "./errors";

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

/** What a message asked for may be past after this long. */
const OLD = 24 * 60 * 60 * 1000;

const queue = signal<Queued[]>([]);
/** The one on its way, which can't be changed any more. */
const going = signal<string | null>(null);
/** Taken by the space, and not in its Thread here yet. */
const taken = signal<string | null>(null);

export const queuedFor = (bot: string) => queue().filter((q) => q.bot === bot);
export const isGoing = (id: string) => going() === id;
export const isTaken = (id: string) => taken() === id;
/** It was written so long ago that it asks before it goes. */
export const asksFirst = (q: Queued) => !q.error && !q.confirmed && Date.now() - q.at > OLD;

/** Sent or taken out while the app runs: what was read from the disk before that doesn't bring one back. */
const over = new Set<string>();
const drop = (id: string) => {
	over.add(id);
	queue.update((all) => all.filter((q) => q.id !== id));
};

const change = (id: string, to: (q: Queued) => Queued) => queue.update((all) => all.map((q) => (q.id === id ? to(q) : q)));
const keep = async (q: Queued) => {
	await Agent.spaceQueuePut(q.id, JSON.stringify(q));
};

/** Sends a message, or lets it wait where the space can't be reached. Rejects when the space refuses it, or when it
 * can't be kept: then it is still the composer's. */
export async function sendOrWait(bot: string, text: string, citations: Citation[] = [], files: Draft[] = []): Promise<void> {
	const message: Queued = { kind: "queued", id: requestId("submit"), bot, text, citations, files, at: Date.now() };
	// Behind what waits already.
	if (untracked(spaceThere) && !untracked(() => queuedFor(bot)).some((q) => !q.error && !asksFirst(q))) {
		try {
			return await deliver(message);
		} catch (error) {
			if (!(error instanceof SpaceAwayError)) throw error;
		}
	}
	await keep(message);
	queue.update((all) => [...all, message]);
	void flush();
}

async function deliver(q: Queued) {
	await upload(q.bot, q.files);
	await submit(q.text, "typed", q.citations, q.files.map((f) => f.id), q.bot, q.id);
}

/** Takes a message out. False when it is on its way already. */
export async function takeOut(q: Queued): Promise<boolean> {
	if (untracked(going) === q.id || untracked(taken) === q.id) return false;
	drop(q.id);
	await Agent.spaceQueueRemove(q.id);
	return true;
}

/** Send, on one that is old or was refused. */
export async function sendNow(q: Queued) {
	const next: Queued = { ...q, error: undefined, confirmed: true };
	change(q.id, () => next);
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
			const before = lastEntry(next.bot);
			try {
				await deliver(next);
			} catch (error) {
				if (error instanceof SpaceAwayError) return;
				const refused = { ...next, error: errorText(error) };
				change(next.id, () => refused);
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
			});
		}
	} finally {
		going.set(null);
		flushing = false;
	}
}

const entryOf = (item: Item) => Number(item.id.slice(1)) || 0;
const lastEntry = (bot: string) => Math.max(0, ...untracked(() => itemsOf(bot)).map(entryOf));

/** Waits a moment for its Thread to have it, so it changes places with itself. */
async function shows(q: Queued, before: number) {
	for (let i = 0; i < 30; i++) {
		if (untracked(() => itemsOf(q.bot)).some((item) => item.kind === "user" && entryOf(item) > before && item.text === q.text)) return;
		await new Promise((r) => setTimeout(r, 50));
	}
}

async function load() {
	const kept = (await Agent.spaceQueue()) as string[];
	const read = kept.map((text) => JSON.parse(text) as Queued);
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
