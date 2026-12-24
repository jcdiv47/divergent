// `stow`, the daily built-in routine that curates each bot's Facts (docs/architecture/memory.md "Curation"). One
// sleeping task wakes at 04:00 local time. For each bot it drops perishable facts past their date in code; only when
// Facts changed since its last pass does it ask the `cheap` tier to merge, resolve and re-check them, and to suggest
// rules for the Persona, which become cards: it never changes a Persona.

import { defineTask, type Tx, UsageDoc } from "@earendil-works/pi-durable";
import { env } from "./env.ts";
import { addUsage, applyStow, cheapCall, dropExpired, MEMORY_REPLY_TOKENS, MemoryDoc, type MemoryState, newSuggestions, parseStow, stowPrompt } from "./memory.ts";
import { nextDue } from "./schedule.ts";
import { hash, OutboxDoc, type OutboxEntry, parseFacts, serializeFacts } from "./vault.ts";

export const STOW_TIME = "04:00";

type StowState = { phase: "sleep" } | { phase: "run"; at: number; done: string[] };

function localDay(at: number, tz: string): string {
	return new Intl.DateTimeFormat("en-CA", { timeZone: tz, year: "numeric", month: "2-digit", day: "2-digit" }).format(at);
}

export const StowTask = defineTask<{ tz: string }, StowState, null>({
	name: "app.stow",
	version: 1,
	initial: () => ({ phase: "sleep" }),
	phases: {
		sleep: async (task, runtime, context) => {
			const at = nextDue({ kind: "cron", time: STOW_TIME }, task.input.tz, Date.now()) ?? Date.now() + 86_400_000;
			await runtime.sleepUntil(at, { phase: "run", at, done: [] }, context);
		},
		run: async (task, runtime, context) => {
			const checkpoint = task.state.checkpoint as Extract<StowState, { phase: "run" }>;
			if (checkpoint.at > Date.now()) {
				await runtime.sleepUntil(checkpoint.at, checkpoint, context);
				return;
			}
			const e = env();
			const bot = e.prefs().bots.find((b) => !checkpoint.done.includes(b.id));
			if (bot === undefined) {
				await runtime.commit(() => ({ status: "running", checkpoint: { phase: "sleep" } }), context);
				return;
			}
			try {
				await stowBot(bot.id, localDay(Date.now(), task.input.tz));
			} catch (error) {
				e.log(`stow ${bot.id}: ${error instanceof Error ? error.message : String(error)}`);
			}
			await runtime.commit(() => ({ status: "running", checkpoint: { ...checkpoint, done: [...checkpoint.done, bot.id] } }), context);
			e.afterCommit();
		},
	},
	abort: async (_task, runtime, context) => {
		await runtime.commit(() => ({ status: "terminal", outcome: { status: "aborted" } }), context);
	},
});

/** One bot's pass. Facts are read and written in one commit each, against the version read, so an edit made in the
 * meantime wins: the outbox's base hash turns the late write into a conflict copy instead of overwriting it. */
export async function stowBot(botId: string, today: string): Promise<void> {
	const e = env();
	const commit = <T>(change: (tx: Tx) => Promise<T>) => e.harness.commit(change, e.context);
	const path = e.vault.factsPath(botId);
	// 1. In code: perishable facts past their date leave the file.
	const read = await commit(async (tx) => {
		const outbox = await tx.doc(OutboxDoc);
		const current = e.vault.read(path, outbox.entries as OutboxEntry[]) ?? "";
		const facts = parseFacts(current);
		const kept = dropExpired(facts, today);
		if (kept.length === facts.length) return { text: current, facts };
		const text = serializeFacts(kept);
		await e.vault.queue(tx, botId, path, text, hash(current));
		return { text, facts: kept };
	});
	const memory = (await e.harness.snapshot(MemoryDoc, e.context)) as MemoryState | undefined;
	const seen = hash(read.text) ?? "";
	if (read.facts.length === 0 || memory?.bots[botId]?.stowHash === seen) return;
	// 2. On the cheap tier, only when Facts changed since the last pass.
	const ref = e.models.resolve(e.prefs(), "cheap");
	if (ref === undefined) return;
	const persona = e.prefs().bots.find((b) => b.id === botId)?.persona ?? "";
	const { text: reply, message } = await cheapCall(e.models.models, ref, e.models.thinking(ref, "cheap"), stowPrompt(read.facts, persona, today), {
		maxTokens: MEMORY_REPLY_TOKENS,
		sessionId: `stow:${botId}`,
	});
	const stow = parseStow(reply);
	const suggestions = newSuggestions(stow.suggestions, persona);
	const proposals = await commit(async (tx) => {
		const usage = await tx.doc(UsageDoc, e.threadOf(botId) as never);
		const key = `${message.provider}/${message.model}`;
		const total = { ...(usage.models[key] ?? {}) } as Record<string, unknown>;
		addUsage(total, message.usage);
		usage.models[key] = total as never;
		const outbox = await tx.doc(OutboxDoc);
		const current = e.vault.read(path, outbox.entries as OutboxEntry[]) ?? "";
		const doc = (await tx.doc(MemoryDoc)) as MemoryState;
		// A file changed since the read is left alone, and isn't counted as curated, so the next pass sees the change.
		if (current === read.text) {
			let text = current;
			const result = applyStow(read.facts, stow, today);
			if (result.changed) {
				text = serializeFacts(result.facts);
				await e.vault.queue(tx, botId, path, text, hash(current));
			}
			doc.bots[botId] = { ...doc.bots[botId], stowHash: hash(text) ?? "" };
		}
		const open = new Set(Object.values(doc.proposals).filter((p) => p.botId === botId && p.status === "open").map((p) => p.text));
		const made: { id: string; text: string }[] = [];
		for (const suggestion of suggestions) {
			if (open.has(suggestion)) continue;
			const id = `d${doc.next++}`;
			doc.proposals[id] = { botId, text: suggestion, at: Date.now(), status: "open" };
			made.push({ id, text: suggestion });
		}
		return made;
	});
	for (const p of proposals) await e.postCard(botId, { type: "persona-suggested", proposalId: p.id, text: p.text }, `proposal:${p.id}`);
}
