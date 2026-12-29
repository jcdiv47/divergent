// The Thread view model the UI renders (app.md "Surfaces", orchestration.md "Narration and answers"): one answer per
// run, placed by where the model wrote it. Text before the first tool call is the preamble; thinking and text between
// tool calls fold into the steps; text after the last tool call is the answer. Cards are their own rows.

import type { LiveState } from "@earendil-works/pi-durable";
import type { Attached } from "./attachments.ts";
import { type Citation, unmarked } from "./citations.ts";
import { stepLabel } from "./tools.ts";
import { english, said, type Said } from "./said.ts";

type Block = { type: string; text?: string; thinking?: string; id?: string; name?: string; arguments?: Record<string, unknown> };
type Entry = { id: number; kind: string; data?: unknown; model?: { role: string; content?: string | Block[]; toolCallId?: string; toolName?: string; isError?: boolean; stopReason?: string; errorMessage?: string; timestamp?: number }[] };

export type Step = { id: string; kind: "tool" | "thinking" | "note"; label: Said; icon: string; status: "running" | "done" | "error" | "declined"; detail?: string; count?: number };

/** `at`: when it was sent, or came; left out where nothing says. */
export type Item = { at?: number } & (
	/** `[^1]` in the text marks where the first of the citations sits. */
	| { kind: "user"; id: string; text: string; source: string; citations?: Citation[]; attachments?: Attached[] }
	/** A request another of the user's bots handed to this one: read-only, collapsed. */
	| { kind: "handoff"; id: string; from: string; fromName: Said; text: string; roomId?: string }
	/** `entry` and `preambleEntry` are the entries that hold its text and its preamble, which a citation names. */
	/** `forBot`: it answers another bot or a room, not the user. */
	| { kind: "answer"; id: string; preamble?: string; preambleEntry?: number; steps: Step[]; text: string; entry?: number; forBot?: true; failed?: { reason: string; detail?: string } }
	| { kind: "card"; id: string; card: unknown }
);

export type Live = {
	startedAt: number;
	label: Said;
	steps: Step[];
	/** The end of what the model is thinking, or of what it last thought. */
	thinking?: string;
	text?: string;
	preamble?: string;
	waiting?: string;
};

export type ThreadView = { items: Item[]; live?: Live; busy: boolean; failure?: { reason: string; detail?: string }; hasEarlier: boolean };

function textOf(content: string | Block[] | undefined): string {
	if (typeof content === "string") return content;
	return (content ?? [])
		.filter((b) => b.type === "text")
		.map((b) => b.text ?? "")
		.join("");
}

function resultText(content: string | Block[] | undefined): string {
	const t = textOf(content).replace(/<untrusted[^>]*>|<\/untrusted[^>]*>/g, "").trim();
	return t.length > 600 ? `${t.slice(0, 600)}…` : t;
}

const FAILURES: Record<string, Said> = {
	model_error: said("failure.model_error"),
	no_model: said("failure.no_model"),
	aborted: said("failure.aborted"),
	interrupted: said("failure.interrupted"),
	restart_limit: said("failure.restart_limit"),
	turn_limit: said("failure.turn_limit"),
	faulted: said("failure.faulted"),
	orphaned: said("failure.orphaned"),
	nothing_to_answer: said("failure.nothing_to_answer"),
	reset: said("failure.reset"),
};

export function failureText(reason: string): Said {
	return FAILURES[reason] ?? said("failure.other");
}

type Group = { id: string; preamble?: string; preambleEntry?: number; steps: Step[]; text: string; entry?: number; at?: number; sawTool: boolean; firstEntry: number; hidden: boolean; forBot: boolean };

/** Merges identical steps in a row that have nothing of their own to say ("Searching notes ×3"). */
function mergeSteps(steps: Step[]): Step[] {
	const out: Step[] = [];
	for (const step of steps) {
		const last = out[out.length - 1];
		if (last && last.kind === "tool" && step.kind === "tool" && english(last.label) === english(step.label) && last.status === step.status && !last.detail && !step.detail) {
			last.count = (last.count ?? 1) + 1;
		} else out.push({ ...step });
	}
	return out;
}

/** A card as the UI draws it now. Before Personas held the standing rules, cards said "direction"; the ones about a
 * `Directions.md` have nothing left to show. */
function currentCard(data: unknown): unknown {
	const card = data as { type?: string; kind?: string; title?: { key?: string } };
	if (card?.type === "direction-suggested") return { ...card, type: "persona-suggested" };
	if (card?.type === "memory" && card.kind === "direction") return { ...card, kind: "persona" };
	if (card?.type === "directions-review" || (card?.type === "notice" && card.title?.key === "notice.secret.title")) return undefined;
	return data;
}

/** At least this much of the end of the thinking is sent: more than the box shows on the widest screen. */
const THINKING_KEPT = 600;
/** A line of thinking longer than this is cut inside itself. */
const THINKING_MOST = 4000;

/** The end of the model's thinking. It starts at a line's start, so as more streams in, what is shown keeps its line
 * breaks and only moves up. */
export function thinkingTail(thinking: string): string {
	const text = thinking.trim();
	if (text.length <= THINKING_KEPT) return text;
	let start = text.lastIndexOf("\n", text.length - THINKING_KEPT - 1) + 1;
	if (text.length - start > THINKING_MOST) {
		// One very long line: the cut moves in large steps, not with every word.
		const step = THINKING_MOST / 2;
		start = (Math.floor(text.length / step) - 1) * step;
		// Never between the halves of a surrogate pair.
		if (/[\uDC00-\uDFFF]/.test(text[start]!)) start++;
	}
	return text.slice(start);
}

type BotName = (botId: string) => Said;

export function buildThread(entries: readonly Entry[], live: LiveState | undefined, hasEarlier: boolean, runStartedAt: number | undefined, botName: BotName = () => said("bot.another")): ThreadView {
	return withLive(threadRows(entries, live?.run !== undefined, botName), live, hasEarlier, runStartedAt);
}

/** `buildThread` for a Thread followed as it changes. While an answer streams only `live` moves, so the rows are built
 * again only when what they are made of changed: the entries (a new array with each one added), whether a run is going,
 * and the names of the bots in them. The same `items` array means the same rows. */
export class ThreadBuilder {
	private last?: { entries: readonly Entry[]; running: boolean; names: Map<string, string>; rows: Rows };

	build(entries: readonly Entry[], live: LiveState | undefined, hasEarlier: boolean, runStartedAt: number | undefined, botName: BotName): ThreadView {
		const running = live?.run !== undefined;
		let last = this.last;
		if (last === undefined || last.entries !== entries || last.running !== running || [...last.names].some(([id, name]) => JSON.stringify(botName(id)) !== name)) {
			const names = new Map<string, string>();
			const rows = threadRows(entries, running, (id) => {
				const name = botName(id);
				names.set(id, JSON.stringify(name));
				return name;
			});
			last = this.last = { entries, running, names, rows };
		}
		return withLive(last.rows, live, hasEarlier, runStartedAt);
	}
}

/** The rows of a Thread, and the run that is going, which shows as progress instead of an answer row. */
type Rows = { items: Item[]; going?: Group };

function threadRows(entries: readonly Entry[], running: boolean, botName: BotName): Rows {
	const items: Item[] = [];
	/** When the entry read now was written: one that says nothing about it came with what is before it. */
	let at: number | undefined;
	const timed = (time = at) => (time === undefined ? {} : { at: time });
	let group: Group | undefined;
	const stepsByCall = new Map<string, Step>();
	const flush = () => {
		if (group === undefined) return;
		const text = group.text.trim();
		if (!group.hidden && (text !== "" || group.steps.length > 0 || group.preamble)) {
			if (text === "NO_REPLY" && !group.preamble) {
				// A silent reply posts nothing.
			} else {
				items.push({ kind: "answer", id: group.id, preamble: group.preamble, preambleEntry: group.preambleEntry, steps: mergeSteps(group.steps), text: text === "NO_REPLY" ? "" : text, entry: group.entry, ...timed(group.at), ...(group.forBot && { forBot: true as const }) });
			}
		}
		group = undefined;
	};
	const start = (entry: Entry, forBot = false) => {
		flush();
		group = { id: `a${entry.id}`, steps: [], text: "", at, sawTool: false, firstEntry: entry.id, hidden: false, forBot };
	};

	for (const entry of entries) {
		const message = entry.model?.[0];
		at = message?.timestamp ?? at;
		if (entry.kind === "app.input" || entry.kind === "pi.user") {
			const data = (entry.data ?? {}) as { origin?: string; source?: string; text?: string; from?: string; roomId?: string; roomName?: string; citations?: Citation[]; attachments?: Attached[] };
			const origin = data.origin ?? "user";
			start(entry, origin === "bot");
			if (origin === "user") {
				const text = data.text ?? textOf(message?.content);
				items.push({ kind: "user", id: `u${entry.id}`, text, source: data.source ?? "typed", ...timed(), ...(data.citations?.length ? { citations: data.citations } : {}), ...(data.attachments?.length ? { attachments: data.attachments } : {}) });
			} else if (origin === "bot" && data.roomId !== undefined) {
				items.push({ kind: "handoff", id: `h${entry.id}`, from: "room", fromName: data.roomName ?? said("room.aRoom"), text: data.text ?? "", roomId: data.roomId, ...timed() });
			} else if (origin === "bot" && data.from !== undefined) {
				items.push({ kind: "handoff", id: `h${entry.id}`, from: data.from, fromName: botName(data.from), text: data.text ?? "", ...timed() });
			}
			continue;
		}
		if (entry.kind === "app.card") {
			// The run has answered: what is posted after (a reminder that came due, a task's report) comes after the answer.
			if (group?.entry !== undefined) flush();
			const card = currentCard(entry.data);
			if (card !== undefined) items.push({ kind: "card", id: `c${entry.id}`, card, ...timed((card as { at?: number } | null)?.at) });
			continue;
		}
		if (entry.kind === "pi.assistant" && message) {
			if (group === undefined) start(entry);
			const g = group!;
			const blocks = typeof message.content === "string" ? [{ type: "text", text: message.content }] : (message.content ?? []);
			const calls = blocks.filter((b) => b.type === "toolCall");
			for (const block of blocks) {
				if (block.type === "thinking" && (block.thinking ?? "").trim()) {
					g.steps.push({ id: `${entry.id}:think:${g.steps.length}`, kind: "thinking", label: said("step.thought"), icon: "sparkles", status: "done", detail: block.thinking!.trim() });
				} else if (block.type === "text" && (block.text ?? "").trim()) {
					if (calls.length > 0) {
						if (!g.sawTool && g.preamble === undefined) {
							g.preamble = block.text!.trim();
							g.preambleEntry = entry.id;
						}
						else g.steps.push({ id: `${entry.id}:note:${g.steps.length}`, kind: "note", label: block.text!.trim(), icon: "message-square", status: "done" });
					} else {
						g.text = block.text!;
						g.entry = entry.id;
						g.at = at;
					}
				} else if (block.type === "toolCall") {
					g.sawTool = true;
					const { label, icon } = stepLabel(block.name ?? "", block.arguments ?? {});
					const step: Step = { id: block.id ?? `${entry.id}:${g.steps.length}`, kind: "tool", label, icon, status: "running" };
					g.steps.push(step);
					if (block.id) stepsByCall.set(block.id, step);
				}
			}
			if (message.stopReason === "error" && message.errorMessage && calls.length === 0 && !g.text) {
				g.text = "";
			}
			continue;
		}
		if (entry.kind === "pi.tool-result" && message) {
			const step = message.toolCallId ? stepsByCall.get(message.toolCallId) : undefined;
			if (step) {
				const detail = resultText(message.content);
				const declined = message.isError && /declined|not approved|No answer in time|Only the user can confirm/.test(detail);
				step.status = declined ? "declined" : message.isError ? "error" : "done";
				if (message.isError) step.detail = detail;
			}
		}
	}

	if (running) return { items, going: group };
	flush();
	return { items };
}

/** The view of `rows` with what `live` says now. `rows` may be used again, so nothing in them changes here. */
function withLive({ items, going: g }: Rows, live: LiveState | undefined, hasEarlier: boolean, runStartedAt: number | undefined): ThreadView {
	let liveView: Live | undefined;
	if (live?.run !== undefined && g !== undefined) {
		const running = new Set((live.tools ?? []).filter((slot) => slot.status !== "done").map((slot) => slot.callId));
		const steps = g.steps.map((step): Step => {
			if (step.kind !== "tool") return step;
			return running.has(step.id) ? { ...step, status: "running" } : step.status === "running" ? { ...step, status: "done" } : step;
		});
		const message = live.generation?.message as { content?: Block[] } | undefined;
		const blocks = message?.content ?? [];
		const thinking = blocks.filter((b) => b.type === "thinking").map((b) => b.thinking ?? "").join("");
		const streamText = blocks.filter((b) => b.type === "text").map((b) => b.text ?? "").join("");
		const streamingCalls = blocks.some((b) => b.type === "toolCall");
		const runningStep = steps.findLast((s) => s.status === "running");
		let preamble = g.preamble;
		let text: string | undefined;
		if (streamText.trim()) {
			if (!g.sawTool && !streamingCalls && preamble === undefined) text = streamText;
			else if (!g.sawTool && streamingCalls) preamble = streamText;
			else if (!streamingCalls) text = streamText;
		}
		const retry = live.generation?.retry;
		// Between two stretches of thinking the last one stays, so the box neither goes nor comes back.
		const shownThinking = thinkingTail(thinking) || thinkingTail(steps.findLast((s) => s.kind === "thinking")?.detail ?? "");
		liveView = {
			startedAt: runStartedAt ?? Date.now(),
			label: retry ? said("live.waiting") : runningStep ? runningStep.label : thinking && !text ? said("live.thinking") : text ? said("live.answering") : said("live.working"),
			steps: mergeSteps(steps),
			thinking: shownThinking || undefined,
			text: text === "NO_REPLY" ? undefined : text,
			preamble,
			waiting: retry ? retry.error : undefined,
		};
	}

	let failure: ThreadView["failure"];
	if (live?.run === undefined && live?.runFailure !== undefined && live.runFailure.reason !== "aborted") {
		failure = { reason: live.runFailure.reason, detail: live.runFailure.detail };
	}
	return { items, live: liveView, busy: live?.run !== undefined, failure, hasEarlier };
}

/** What a bot's row in the list shows of its Thread: the last thing said there, by the user or to them. */
export type LastSaid = { at: number; text: Said; mine: boolean };

/** The last thing said in a Thread, and the entry of the last one that came to the user (0 for none), which tells
 * whether they have seen it. What passed between bots counts for neither. `cardText`: a card in a line, if it has one. */
export function lastSaid(items: readonly Item[], entries: readonly Entry[], cardText: (card: unknown) => Said | undefined): { last?: LastSaid; arrived: number } {
	const written = new Map<number, number>();
	let at = 0;
	// A card posted before cards kept their time came with what is before it.
	for (const entry of entries) written.set(entry.id, (at = entry.model?.[0]?.timestamp ?? at));
	let last: LastSaid | undefined;
	let arrived = 0;
	const said = (id: number, text: Said | undefined, mine: boolean, time?: number) => {
		if (!mine) arrived = Math.max(arrived, id);
		if (text) last = { at: time ?? written.get(id) ?? at, text: typeof text === "string" ? text.slice(0, 400) : text, mine };
	};
	for (const item of items) {
		const id = Number(item.id.slice(1));
		if (item.kind === "user") said(id, unmarked(item.text, item.citations?.length ?? 0) || item.attachments?.map((a) => a.name).join(", ") || item.citations?.[0]?.text, true);
		else if (item.kind === "answer" && item.text && !item.forBot) said(item.entry ?? id, item.text, false);
		else if (item.kind === "card" && (item.card as { type?: string }).type !== "handoff") said(id, cardText(item.card), false, (item.card as { at?: number }).at);
	}
	return { last, arrived };
}
