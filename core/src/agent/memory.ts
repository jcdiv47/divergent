// Keeping a Thread that lasts years affordable without forgetting (docs/architecture/memory.md): the checkpoint
// prompt compaction summarizes with, the memory flush that saves Facts and open threads before compacting, and the
// `stow` pass that curates Facts. Everything here but `cheapCall` is pure, so it is tested without a model.

import type { AssistantMessage, Message, Usage } from "@earendil-works/pi-ai";
import type { MutableModels } from "@earendil-works/pi-ai/models";
import { CompactionTask, defineDoc, hook } from "@earendil-works/pi-durable";
import type { ModelRef } from "./state.ts";
import { type Fact, looksSecret } from "./vault.ts";

/** What memory keeps per bot beside its files: the flush's open threads and stow's last pass. */
export type MemoryState = {
	bots: Record<string, { open?: string[]; stowHash?: string | null; stowDay?: string; stowTaskId?: number }>;
	[key: string]: any;
};

export const MemoryDoc = defineDoc<MemoryState>({
	kind: "app.memory",
	version: 1,
	scope: "session",
	initial: () => ({ bots: {} }),
	checkpointWhen: () => false,
});

/** The most open threads the turn note carries. */
export const OPEN_LIMIT = 10;

/** The Facts budget in the prompt prefix, in UTF-16 units. */
export const FACTS_BUDGET = 8192;

const TOOL_RESULT_CHARS = 1500;

function contentText(content: unknown): string {
	if (typeof content === "string") return content;
	if (!Array.isArray(content)) return "";
	return content
		.flatMap((block: { type?: string; text?: string }) => (block?.type === "text" && typeof block.text === "string" ? [block.text] : []))
		.join("\n");
}

/** The summarized messages as a plain transcript, so the model reads it instead of continuing it. Thinking is left out
 * and tool results are shortened. */
export function serializeTranscript(messages: readonly Message[]): string {
	const parts: string[] = [];
	for (const message of messages) {
		if (message.role === "user") {
			const text = contentText(message.content).trim();
			if (text) parts.push(`[User]: ${text}`);
		} else if (message.role === "assistant") {
			const text = message.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("\n").trim();
			const calls = message.content.flatMap((c) =>
				c.type === "toolCall"
					? [`${c.name}(${Object.entries(c.arguments ?? {}).map(([k, v]) => `${k}=${JSON.stringify(v)}`).join(", ")})`]
					: [],
			);
			if (text) parts.push(`[Assistant]: ${text}`);
			if (calls.length) parts.push(`[Assistant tool calls]: ${calls.join("; ")}`);
		} else if (message.role === "toolResult") {
			const text = contentText(message.content).trim();
			if (!text) continue;
			const cut = text.length > TOOL_RESULT_CHARS ? `${text.slice(0, TOOL_RESULT_CHARS)} [… ${text.length - TOOL_RESULT_CHARS} more characters]` : text;
			parts.push(`[Tool result${message.isError ? ", error" : ""}]: ${cut}`);
		}
	}
	return parts.join("\n\n");
}

/** One system prompt for both passes over a transcript, so the second request reuses the first's cached prefix. */
export const MEMORY_SYSTEM =
	"You maintain the memory of a personal assistant: you read a part of its long conversation with one person and write what the assistant needs to keep. You never answer, continue or comment on the conversation. You follow the output format exactly.";

function transcriptBlock(transcript: string): string {
	return `<conversation>\n${transcript}\n</conversation>`;
}

/** `beforeCompact`'s summary prompt: a structured checkpoint ranked by value (memory.md "Compaction"). */
export function checkpointPrompt(transcript: string, instructions?: string): string {
	const focus = instructions ? `\n\nAlso keep in mind: ${instructions}` : "";
	return `${transcriptBlock(transcript)}

The conversation above is about to leave the assistant's context. Write the checkpoint that replaces it. Use these headings, most valuable first:

## The user's own words
Requests, preferences and decisions the user stated, nearly verbatim, with dates where the conversation shows them.
## Lasting effects
What changed in the world (messages sent, events created, notes saved, routines set up) and what failed, with why.
## Findings and answers
What was found out or answered, with the figures, names and links that matter.
## Steps
Tool steps, a few words each.
## Still open
Questions not answered yet and work not finished.

Never drop an item entirely: when space is short, shorten it to a one-line stub that says what it was about and roughly when, which the assistant can expand later from the archive. If the conversation opens with an earlier checkpoint, carry its items forward, merged with the new ones. Write only the checkpoint.${focus}`;
}

/** The memory flush's prompt: durable facts and open threads from the part about to be compacted. */
export function flushPrompt(transcript: string, facts: readonly Fact[], open: readonly string[], today: string): string {
	const saved = facts.length ? facts.map((f) => `^${f.id} ${f.tag === "perishable" ? `perishable ${f.until ?? today}` : f.tag} ${f.text}`).join("\n") : "(none)";
	const listed = open.length ? open.map((o) => `- ${o}`).join("\n") : "(none)";
	return `${transcriptBlock(transcript)}

The conversation above is about to leave the assistant's context. Today is ${today}.

Facts already saved about the user:
${saved}

Open threads already listed:
${listed}

Find what must not be lost:
- A fact is something durable about the user or their world (people, places, preferences, plans, possessions, health, work) that will still matter in later conversations. Skip small talk, one-off lookups and anything already saved. Never write passwords, keys or codes.
- A saved fact the conversation shows is now wrong or outdated gets corrected.
- An open thread is a question the conversation left unanswered, work it left unfinished, or something the assistant promised to do later.

Write one line for each, nothing else:
FACT <pinned|aging|perishable> [YYYY-MM-DD] <the fact, one sentence>
FIX <^id> <pinned|aging|perishable> [YYYY-MM-DD] <the corrected fact>
OPEN <the open thread, one sentence>

Use aging for most facts, pinned only for what always matters (names, family, allergies), and perishable with the last date it applies for what expires (a trip, a deadline). OPEN lines are the whole list of open threads now: repeat a listed one that is still open and leave out one that was settled. Write NONE when there is nothing to save and no thread is open.`;
}

export type FactLine = { tag: Fact["tag"]; until?: string; text: string };
export type Flush = { facts: FactLine[]; fixes: (FactLine & { id: string })[]; open: string[] | undefined };

const DATE = /^\d{4}-\d{2}-\d{2}$/;

function factLine(rest: string): FactLine | undefined {
	const m = /^(pinned|aging|perishable)\b\s*(\d{4}-\d{2}-\d{2})?\s*(.+)$/i.exec(rest.trim());
	if (m === null) return undefined;
	const tag = m[1]!.toLowerCase() as Fact["tag"];
	const text = m[3]!.trim().replace(/\s+/g, " ");
	if (!text) return undefined;
	if (tag === "perishable") return m[2] === undefined ? undefined : { tag, until: m[2], text };
	return { tag, text };
}

function strip(line: string): string {
	return line.trim().replace(/^(?:[-*•]|\d+[.)])\s+/, "").replace(/^`+|`+$/g, "").trim();
}

/** Reads the flush's lines. `open` is undefined when the reply holds no line in the format, so a garbled reply never
 * clears the list. */
export function parseFlush(reply: string): Flush {
	const out: Flush = { facts: [], fixes: [], open: undefined };
	let understood = false;
	const open: string[] = [];
	for (const raw of reply.split("\n")) {
		const line = strip(raw);
		if (/^NONE\.?$/i.test(line)) {
			understood = true;
			continue;
		}
		const m = /^(FACT|FIX|OPEN)\b:?\s*(.*)$/i.exec(line);
		if (m === null) continue;
		const kind = m[1]!.toUpperCase();
		const rest = m[2]!;
		if (kind === "OPEN") {
			const text = rest.trim().replace(/\s+/g, " ");
			understood = true;
			if (text) open.push(text);
		} else if (kind === "FACT") {
			const fact = factLine(rest);
			if (fact === undefined) continue;
			understood = true;
			out.facts.push(fact);
		} else {
			const f = /^\^?([a-z0-9]+)\s+(.*)$/i.exec(rest.trim());
			const fact = f === null ? undefined : factLine(f[2]!);
			if (f === null || fact === undefined) continue;
			understood = true;
			out.fixes.push({ id: f[1]!, ...fact });
		}
	}
	if (understood) out.open = [...new Set(open)].slice(0, OPEN_LIMIT);
	return out;
}

/** A fact's text for comparing: lowercase words only. */
function normal(text: string): string {
	return text.toLowerCase().replace(/[^\p{L}\p{N}]+/gu, " ").trim();
}

function usable(line: FactLine, today: string): boolean {
	if (looksSecret(line.text)) return false;
	if (line.tag === "perishable") return line.until !== undefined && DATE.test(line.until) && line.until >= today;
	return true;
}

/** Applies a flush to the saved Facts: fixes rewrite their fact (newly dated), new facts are added unless one says
 * the same already. Text that looks like a credential never enters. */
export function applyFlush(facts: readonly Fact[], flush: Pick<Flush, "facts" | "fixes">, today: string, newId: () => string): { facts: Fact[]; changed: boolean } {
	const next = facts.map((f) => ({ ...f }));
	let changed = false;
	for (const fix of flush.fixes) {
		const at = next.findIndex((f) => f.id === fix.id);
		if (at < 0 || !usable(fix, today)) continue;
		const before = next[at]!;
		if (before.text === fix.text && before.tag === fix.tag && before.until === fix.until) continue;
		next[at] = { id: before.id, tag: fix.tag, until: fix.until, date: today, text: fix.text };
		changed = true;
	}
	const known = new Set(next.map((f) => normal(f.text)));
	for (const fact of flush.facts) {
		const key = normal(fact.text);
		if (!key || known.has(key) || !usable(fact, today)) continue;
		known.add(key);
		next.push({ id: newId(), tag: fact.tag, until: fact.until, date: today, text: fact.text });
		changed = true;
	}
	return { facts: next, changed };
}

// ---- the model call ---------------------------------------------------------------

/** One request to a tier's model with no tools and no conversation. Returns the reply's text, and the message for its
 * usage; throws on a failed request, so the caller falls back. */
export async function cheapCall(
	models: MutableModels,
	ref: ModelRef,
	thinking: string,
	prompt: string,
	options: { maxTokens: number; signal?: AbortSignal; sessionId?: string },
): Promise<{ text: string; message: AssistantMessage }> {
	const model = models.getModel(ref.provider, ref.modelId);
	if (model === undefined) throw new Error(`Model ${ref.provider}/${ref.modelId} is not available`);
	const now = Date.now();
	const message = await models.completeSimple(
		model,
		{ systemPrompt: MEMORY_SYSTEM, messages: [{ role: "user", content: [{ type: "text", text: prompt }], timestamp: now }] },
		{
			maxTokens: Math.min(options.maxTokens, model.maxTokens > 0 ? model.maxTokens : options.maxTokens),
			...(options.signal ? { signal: options.signal } : {}),
			...(options.sessionId ? { sessionId: options.sessionId } : {}),
			...(thinking === "off" ? {} : { reasoning: thinking as never }),
		},
	);
	if (message.stopReason === "error" || message.stopReason === "aborted") throw new Error(message.errorMessage ?? "The memory request failed");
	const text = message.content.flatMap((c) => (c.type === "text" ? [c.text] : [])).join("").trim();
	if (message.stopReason === "length") throw new Error("The memory request hit its token limit");
	if (!text) throw new Error("The memory request returned no text");
	return { text, message };
}

/** Adds one usage record into another, counter by counter, the way `pi.usage` sums them. */
export function addUsage(total: Record<string, unknown>, usage: Usage): void {
	const add = (into: Record<string, unknown>, from: Record<string, unknown>) => {
		for (const [key, value] of Object.entries(from)) {
			if (typeof value === "number") into[key] = (typeof into[key] === "number" ? (into[key] as number) : 0) + value;
			else if (value !== null && typeof value === "object") {
				if (typeof into[key] !== "object" || into[key] === null) into[key] = {};
				add(into[key] as Record<string, unknown>, value as Record<string, unknown>);
			}
		}
	};
	add(total, usage as unknown as Record<string, unknown>);
}

/** Whether a transcript fits a model's context with room for the prompt and the reply (about 3 characters a token,
 * cautiously). */
export function fits(transcript: string, contextWindow: number, reply: number): boolean {
	return transcript.length / 3 + 2_000 + reply < contextWindow;
}

// ---- compaction -------------------------------------------------------------------

/** The longest reply a memory pass may write. */
export const MEMORY_REPLY_TOKENS = 8192;

/** What the compaction hooks need of the app. */
export type CompactionDeps = {
	models: MutableModels;
	/** The `cheap` tier's model and thinking level now, if a key is set. */
	cheap(): { ref: ModelRef; thinking: string } | undefined;
	/** The bot whose Thread this conversation is; undefined for workers and other conversations. */
	threadBot(conversationId: number): Promise<string | undefined>;
	/** A bot's saved Facts (expired ones left out) and listed open threads. */
	facts(botId: string): Promise<Fact[]>;
	open(botId: string): Promise<string[]>;
	/** Saves a flush: new and corrected Facts through the vault layer, and the open threads. */
	saveFlush(botId: string, flush: Flush): Promise<void>;
	/** Adds a memory request's spend to the conversation's `pi.usage`. */
	charge(conversationId: number, message: AssistantMessage): Promise<void>;
	today(): string;
	log(message: string): void;
};

/**
 * `beforeCompact` for a bot's Thread (memory.md "Compaction"): first the memory flush, once per range even if the
 * compaction runs again after a crash, then the checkpoint, both on the `cheap` tier. Workers, a missing cheap model, a
 * range too big for it and a failed request all fall back to Pi Durable's own summary.
 */
export function compactionHooks(deps: CompactionDeps) {
	return hook(CompactionTask, {
		beforeCompact: async (compaction, api, context) => {
			const botId = await deps.threadBot(api.conversationId as number);
			if (botId === undefined) return undefined;
			const cheap = deps.cheap();
			const model = cheap === undefined ? undefined : deps.models.getModel(cheap.ref.provider, cheap.ref.modelId);
			if (cheap === undefined || model === undefined) return undefined;
			const transcript = serializeTranscript(compaction.messages);
			if (!transcript || !fits(transcript, model.contextWindow, MEMORY_REPLY_TOKENS)) return undefined;
			const call = { maxTokens: MEMORY_REPLY_TOKENS, sessionId: `memory:${api.conversationId as number}` };
			const flushed = `memory.flush.${compaction.firstKept as number}`;
			if ((await api.memo<boolean>(flushed, context)) === undefined) {
				try {
					const prompt = flushPrompt(transcript, await deps.facts(botId), await deps.open(botId), deps.today());
					const { text, message } = await cheapCall(deps.models, cheap.ref, cheap.thinking, prompt, call);
					await deps.charge(api.conversationId as number, message);
					await deps.saveFlush(botId, parseFlush(text));
				} catch (error) {
					deps.log(`memory flush: ${error instanceof Error ? error.message : String(error)}`);
				}
				await api.memo(flushed, true, context);
			}
			try {
				const { text, message } = await cheapCall(deps.models, cheap.ref, cheap.thinking, checkpointPrompt(transcript, compaction.instructions), call);
				await deps.charge(api.conversationId as number, message);
				return { kind: "summary" as const, summary: text };
			} catch (error) {
				deps.log(`checkpoint: ${error instanceof Error ? error.message : String(error)}`);
				return undefined;
			}
		},
	});
}

/** The first line of a compaction summary in model context, as Pi Durable writes it. */
export const SUMMARY_MARK = "The conversation history before this point was compacted";

/** Whether a request's messages open with a compaction summary. */
export function compacted(messages: readonly Message[]): boolean {
	const first = messages.find((m) => m.role === "user");
	return first !== undefined && contentText(first.content).startsWith(SUMMARY_MARK);
}
