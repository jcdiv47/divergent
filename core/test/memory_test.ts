// Memory: the flush and stow formats, applying them to Facts, and the compaction hook on a real Harness with a faux
// model (docs/architecture/memory.md).
import { expect, test } from "bun:test";
import { BACKGROUND_CONTEXT } from "@earendil-works/chord/context";
import type { AssistantMessage } from "@earendil-works/pi-ai";
import { createModels } from "@earendil-works/pi-ai/models";
import { fauxAssistantMessage, fauxProvider } from "@earendil-works/pi-ai/providers/faux";
import { CompactionEntry, createRegistry, defineExtension, Harness, MemoryStorage } from "@earendil-works/pi-durable";
import {
	applyFlush,
	applyStow,
	compacted,
	compactionHooks,
	dropExpired,
	type Flush,
	newSuggestions,
	parseFlush,
	parseStow,
	serializeTranscript,
	SUMMARY_MARK,
} from "../src/agent/memory.ts";
import type { Fact } from "../src/agent/vault.ts";

const today = "2026-12-22";
let n = 0;
const newId = () => `n${++n}`;

const facts: Fact[] = [
	{ id: "a1", tag: "pinned", date: "2026-01-02", text: "The user's daughter is called Mei" },
	{ id: "b2", tag: "aging", date: "2026-03-04", text: "The user works at Acme" },
	{ id: "c3", tag: "perishable", until: "2026-12-01", date: "2026-11-01", text: "The user is in Tokyo until December" },
];

test("the flush reads facts, fixes and the open threads, and ignores the rest", () => {
	const flush = parseFlush(
		[
			"Here is what I found:",
			"- FACT aging The user is learning the cello",
			"FACT perishable 2027-01-10 The user has a dentist appointment on 10 January",
			"FACT perishable The user is busy this week",
			"FIX ^b2 aging The user now works at Globex",
			"OPEN Find a cello teacher near home",
			"OPEN Find a cello teacher near home",
		].join("\n"),
	);
	expect(flush.facts).toEqual([
		{ tag: "aging", text: "The user is learning the cello" },
		{ tag: "perishable", until: "2027-01-10", text: "The user has a dentist appointment on 10 January" },
	]);
	expect(flush.fixes).toEqual([{ id: "b2", tag: "aging", text: "The user now works at Globex" }]);
	expect(flush.open).toEqual(["Find a cello teacher near home"]);
});

test("a garbled flush keeps the open threads; NONE clears them", () => {
	expect(parseFlush("I could not find anything.").open).toBeUndefined();
	expect(parseFlush("NONE").open).toEqual([]);
});

test("applying a flush fixes by id, skips what is saved, expired or secret", () => {
	const flush: Flush = {
		facts: [
			{ tag: "pinned", text: "the user's daughter is called Mei." },
			{ tag: "aging", text: "The user is learning the cello" },
			{ tag: "perishable", until: "2026-12-01", text: "The user had a cold" },
			{ tag: "aging", text: "The user's key is sk-abcdefghijklmnopqrstuvwxyz123456" },
		],
		fixes: [
			{ id: "b2", tag: "aging", text: "The user now works at Globex" },
			{ id: "zz", tag: "aging", text: "Unknown fact" },
		],
		open: [],
	};
	const result = applyFlush(facts, flush, today, newId);
	expect(result.changed).toBe(true);
	expect(result.facts.map((f) => f.text)).toEqual(["The user's daughter is called Mei", "The user now works at Globex", "The user is in Tokyo until December", "The user is learning the cello"]);
	expect(result.facts[1]).toMatchObject({ id: "b2", date: today });
	expect(applyFlush(facts, { facts: [], fixes: [] }, today, newId).changed).toBe(false);
});

test("stow drops expired facts in code, then applies merges, edits and drops", () => {
	expect(dropExpired(facts, today).map((f) => f.id)).toEqual(["a1", "b2"]);
	const list: Fact[] = [
		{ id: "a1", tag: "aging", date: "2026-01-02", text: "The user likes jazz" },
		{ id: "b2", tag: "aging", date: "2026-05-01", text: "The user likes Coltrane" },
		{ id: "c3", tag: "aging", date: "2026-02-01", text: "The user drives a Golf" },
		{ id: "d4", tag: "aging", date: "2026-02-01", text: "Old fact" },
	];
	const stow = parseStow(
		[
			"MERGE ^a1, ^b2 aging The user likes jazz, Coltrane above all",
			"EDIT ^c3 perishable 2027-01-31 The user drives a Golf until they sell it in January",
			"DROP ^d4",
			"DROP ^nope",
			"SUGGEST Always answer in metric units.",
			"SUGGEST Always answer in metric units.",
		].join("\n"),
	);
	expect(stow.suggestions).toEqual(["Always answer in metric units."]);
	const result = applyStow(list, stow, today);
	expect(result.changed).toBe(true);
	expect(result.facts).toEqual([
		{ id: "a1", tag: "aging", until: undefined, date: "2026-05-01", text: "The user likes jazz, Coltrane above all" },
		{ id: "c3", tag: "perishable", until: "2027-01-31", date: "2026-02-01", text: "The user drives a Golf until they sell it in January" },
	]);
	expect(applyStow(list, parseStow("NONE"), today).changed).toBe(false);
});

test("suggestions the Directions already hold are left out", () => {
	expect(newSuggestions(["Use metric units.", "Never email my boss without asking"], "# Directions\n\n- use metric units\n")).toEqual(["Never email my boss without asking"]);
});

test("the transcript leaves out thinking and shortens tool results", () => {
	const text = serializeTranscript([
		{ role: "user", content: "Hi", timestamp: 0 },
		{ role: "assistant", content: [{ type: "thinking", thinking: "secret plan" }, { type: "text", text: "Hello" }, { type: "toolCall", id: "1", name: "weather", arguments: { place: "Oslo" } }], timestamp: 0 } as never,
		{ role: "toolResult", toolCallId: "1", toolName: "weather", content: [{ type: "text", text: "x".repeat(2000) }], isError: false, timestamp: 0 },
	]);
	expect(text).not.toContain("secret plan");
	expect(text).toContain('[Assistant tool calls]: weather(place="Oslo")');
	expect(text).toContain("500 more characters");
});

test("a Thread's compaction flushes memory once and summarizes on the cheap model; a worker's is left alone", async () => {
	const context = BACKGROUND_CONTEXT;
	const faux = fauxProvider({ provider: "faux", models: [{ id: "fast", contextWindow: 200_000 }, { id: "cheap", contextWindow: 200_000 }] });
	const models = createModels();
	models.setProvider(faux.provider);
	const prompts: string[] = [];
	faux.setResponses(
		Array.from({ length: 12 }, () => (ctx: { messages: { role: string; content: unknown }[] }, _options: unknown, _state: unknown, model: { id: string }): AssistantMessage => {
			const last = ctx.messages[ctx.messages.length - 1]!;
			const text = typeof last.content === "string" ? last.content : (last.content as { text?: string }[]).map((c) => c.text ?? "").join("");
			if (model.id === "fast") return fauxAssistantMessage(`Noted: ${text.slice(0, 40)}`);
			prompts.push(text);
			if (text.includes("Find what must not be lost")) return fauxAssistantMessage("FACT pinned The user is allergic to peanuts\nOPEN Book the dentist");
			return fauxAssistantMessage("## The user's own words\n- Allergic to peanuts.");
		}) as never,
	);
	const saved: { botId: string; flush: Flush }[] = [];
	const charged: number[] = [];
	let thread = -1;
	const registry = createRegistry();
	registry.install(
		defineExtension({
			name: "memory-test",
			hooks: [
				compactionHooks({
					models,
					cheap: () => ({ ref: { provider: "faux", modelId: "cheap" }, thinking: "off" }),
					threadBot: async (id) => (id === thread ? "jarvis" : undefined),
					facts: async () => [],
					open: async () => [],
					saveFlush: async (botId, flush) => void saved.push({ botId, flush }),
					charge: async (id) => void charged.push(id),
					today: () => today,
					log: () => {},
				}),
			],
		}),
	);
	const harness = await Harness.open(new MemoryStorage(), { models, registry }, context);
	const root = await harness.root(context, { agent: { model: { provider: "faux", modelId: "fast" } } });
	thread = root.id as number;
	await root.configure({ compaction: { keepRecentTokens: 1 } }, context);
	for (const text of ["I'm allergic to peanuts.", "Remind me to book the dentist.", "What's new?"]) {
		await (await root.submit({ type: "input", content: text }, context)).wait(context);
	}
	const task = await root.compact(undefined, context);
	await harness.waitForTask(task, context);
	await root.waitForIdle(context);
	const view = await root.context(context);
	const summary = view.entries.find((e) => e.kind === CompactionEntry.kind);
	expect(summary).toBeDefined();
	const summaryText = JSON.stringify(summary!.model);
	expect(summaryText).toContain("Allergic to peanuts");
	expect(summaryText).toContain(SUMMARY_MARK);
	expect(compacted(view.entries.flatMap((e) => e.model ?? []) as never)).toBe(true);
	expect(prompts.length).toBe(2);
	expect(prompts[0]).toContain("[User]: I'm allergic to peanuts.");
	expect(saved).toEqual([{ botId: "jarvis", flush: { facts: [{ tag: "pinned", text: "The user is allergic to peanuts" }], fixes: [], open: ["Book the dentist"] } }]);
	expect(charged).toEqual([thread, thread]);

	// A worker's conversation compacts with Pi Durable's own summary on its own model.
	const worker = await harness.commit((tx) => tx.createConversation({ ownership: { kind: "ownerless" } } as never), context);
	const handle = (await harness.conversation(worker.id, context))!;
	await handle.configure({ model: { provider: "faux", modelId: "fast" }, compaction: { keepRecentTokens: 1 } } as never, context);
	for (const text of ["one", "two"]) await (await handle.submit({ type: "input", content: text }, context)).wait(context);
	await harness.waitForTask(await handle.compact(undefined, context), context);
	expect(prompts.length).toBe(2);
	await harness.close(context);
});
