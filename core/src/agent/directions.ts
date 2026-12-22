// Directions are the user's standing rules, so the bot follows only a version the user accepted (docs/architecture/
// trust.md "Directions edited outside the app"). The last accepted text is kept in the runtime store. A change made to
// `Directions.md` outside the app waits on a review card, and the app's own edits always start from the accepted text,
// so they never carry an unreviewed change in with them.

import type { Tx } from "@earendil-works/pi-durable";
import { MemoryDoc, type MemoryState } from "./memory.ts";
import { hash, looksSecret, OutboxDoc, type OutboxEntry, type OutboxState, type Vault } from "./vault.ts";
import { refuse } from "./said.ts";

export const EMPTY_DIRECTIONS = "# Directions\n\n";

/** A base no file has: a write with it lands beside whatever is there. */
const NO_BASE = "-";

export type DirectionsReview = {
	id: string;
	botId: string;
	/** The file as the card shows it, kept until the review is answered; what Accept accepts. */
	text?: string;
	/** `text`'s hash once it is answered, to notice when the file changes again. */
	hash: string;
	at: number;
	/** `secret`: the file holds something like a credential, so there is nothing to accept until it is removed. */
	status: "open" | "accepted" | "kept" | "replaced" | "secret";
};

export type DirectionsNotice =
	| { kind: "review"; id: string; removed: string[]; added: string[] }
	| { kind: "secret"; id: string };

/** Directions without their heading, as the prompt and Settings show them. */
export function directionsBody(text: string): string {
	return text.replace(/^\s*#\s*Directions\s*/i, "").trim();
}

/** The lines a change removes and adds, in order (longest common subsequence; blank lines don't count). */
export function lineDiff(before: string, after: string): { removed: string[]; added: string[] } {
	const lines = (text: string) => text.split("\n").map((l) => l.trimEnd()).filter(Boolean);
	const a = lines(before);
	const b = lines(after);
	const common = Array.from({ length: a.length + 1 }, () => new Uint32Array(b.length + 1));
	for (let i = a.length - 1; i >= 0; i--)
		for (let j = b.length - 1; j >= 0; j--) common[i]![j] = a[i] === b[j] ? common[i + 1]![j + 1]! + 1 : Math.max(common[i + 1]![j]!, common[i]![j + 1]!);
	const removed: string[] = [];
	const added: string[] = [];
	for (let i = 0, j = 0; i < a.length || j < b.length; ) {
		if (i < a.length && j < b.length && a[i] === b[j]) i++, j++;
		else if (j >= b.length || (i < a.length && common[i + 1]![j]! >= common[i]![j + 1]!)) removed.push(a[i++]!);
		else added.push(b[j++]!);
	}
	return { removed, added };
}

function reviewsOf(memory: MemoryState): Record<string, DirectionsReview> {
	// Read back after the first assignment: only the document's own copy is saved, not the object assigned to it.
	if (memory.reviews === undefined) memory.reviews = {};
	return memory.reviews;
}

function latest(memory: MemoryState, botId: string): DirectionsReview | undefined {
	return Object.values(reviewsOf(memory)).filter((r) => r.botId === botId).pop();
}

function close(review: DirectionsReview, status: "accepted" | "kept" | "replaced"): void {
	review.status = status;
	delete review.text;
}

/** Whether a bot's file may need `checkDirections`: a cheap look outside a commit. */
export function directionsMoved(vault: Vault, botId: string, outbox: OutboxState | undefined, memory: MemoryState | undefined): boolean {
	const accepted = outbox?.directions[botId];
	const file = vault.read(vault.directionsPath(botId)) ?? EMPTY_DIRECTIONS;
	const last = Object.values(memory?.reviews ?? {}).filter((r) => r.botId === botId).pop();
	if (accepted !== undefined && accepted.text === file) return last?.status === "open" || last?.status === "kept" || last?.status === "secret";
	return last === undefined || last.status === "accepted" || last.status === "replaced" || last.hash !== hash(file);
}

/**
 * Compares a bot's `Directions.md` with the last accepted version. With none accepted yet (a new bot, a vault the user
 * brought), the file is accepted as written. A change made outside the app opens a review, closing an earlier one, and
 * is returned to be shown; a deleted file reads as empty Directions, so it is reviewed too.
 */
export async function checkDirections(tx: Tx, vault: Vault, botId: string, now: number): Promise<DirectionsNotice | undefined> {
	const outbox = await tx.doc(OutboxDoc);
	const path = vault.directionsPath(botId);
	// The app's own write is on its way to the file: what is there now is the version before it.
	if ((outbox.entries as OutboxEntry[]).some((e) => e.path === path)) return undefined;
	const memory = (await tx.doc(MemoryDoc)) as MemoryState;
	const file = vault.read(path) ?? EMPTY_DIRECTIONS;
	const accepted = outbox.directions[botId];
	const last = latest(memory, botId);
	if (accepted !== undefined && accepted.text === file) {
		if (last !== undefined && last.status !== "accepted") close(last, "replaced");
		return undefined;
	}
	const waiting = last !== undefined && last.status !== "accepted" && last.status !== "replaced";
	if (waiting && last.hash === hash(file) && (last.text === undefined || last.text === file)) return undefined;
	if (waiting) close(last, "replaced");
	const secret = looksSecret(file);
	if (accepted === undefined && !secret) {
		outbox.directions[botId] = { hash: hash(file)!, text: file };
		return undefined;
	}
	const id = `v${memory.next++}`;
	if (secret || accepted === undefined) {
		reviewsOf(memory)[id] = { id, botId, hash: hash(file)!, at: now, status: "secret" };
		return { kind: "secret", id };
	}
	reviewsOf(memory)[id] = { id, botId, text: file, hash: hash(file)!, at: now, status: "open" };
	return { kind: "review", id, ...lineDiff(directionsBody(accepted.text), directionsBody(file)) };
}

/** Answers a review: Accept takes exactly the text its card showed, and only while the file still holds it. */
export async function answerReview(tx: Tx, vault: Vault, id: string, accept: boolean): Promise<"done" | "changed"> {
	const memory = (await tx.doc(MemoryDoc)) as MemoryState;
	const review = reviewsOf(memory)[id];
	if (review === undefined || review.status !== "open" || review.text === undefined) throw refuse("directions.answered");
	if (!accept) {
		close(review, "kept");
		return "done";
	}
	const outbox = await tx.doc(OutboxDoc);
	const path = vault.directionsPath(review.botId);
	if ((vault.read(path, outbox.entries as OutboxEntry[]) ?? EMPTY_DIRECTIONS) !== review.text) return "changed";
	outbox.directions[review.botId] = { hash: review.hash, text: review.text };
	close(review, "accepted");
	return "done";
}

/**
 * Changes Directions from inside the app, after the user confirmed it: `change` gets the last accepted text, never the
 * file's, and the result is accepted and queued. When the file holds a change made outside the app, that change stays:
 * the app's version goes beside it as a conflict copy, and the bot follows the app's version.
 */
export async function writeDirections(tx: Tx, vault: Vault, botId: string, change: (current: string) => string, path = vault.directionsPath(botId)): Promise<void> {
	const outbox = await tx.doc(OutboxDoc);
	const accepted = outbox.directions[botId];
	const file = vault.read(path, outbox.entries as OutboxEntry[]);
	const usable = accepted === undefined && file !== null && !looksSecret(file) ? file : undefined;
	const current = accepted?.text ?? usable ?? EMPTY_DIRECTIONS;
	const next = change(current);
	const base = file === null ? null : accepted !== undefined || usable !== undefined ? hash(current) : NO_BASE;
	await vault.queue(tx, botId, path, next, base);
	outbox.directions[botId] = { hash: hash(next)!, text: next };
	// An open review compared the file with the Directions before this change: its card would hide that accepting it
	// drops the change. The next check posts one against the new Directions.
	const review = latest((await tx.doc(MemoryDoc)) as MemoryState, botId);
	if (review?.status === "open") close(review, "replaced");
}

/** Adds one Direction to the accepted ones. */
export function withDirection(text: string): (current: string) => string {
	return (current) => `${directionsBody(current) === "" ? EMPTY_DIRECTIONS : `${current.trimEnd()}\n`}- ${text.trim()}\n`;
}
