// Recall: what enters the archive index, which entries a search may return, and the excerpts and zoom.
import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { excerpt, Recall, type RecallDb, type RecallEntry, recallTerms } from "../src/agent/recall.ts";

function db(): RecallDb {
	const d = new Database(":memory:");
	return {
		exec: (sql) => d.exec(sql),
		run: (sql, params) => void d.prepare(sql).run(...(params as never[])),
		all: (sql, params) => d.prepare(sql).all(...(params as never[])) as Record<string, unknown>[],
	};
}

const user = (id: number, text: string, origin = "user"): RecallEntry => ({ id, kind: "app.input", data: { origin, text }, model: [{ role: "user", content: text, timestamp: id * 1000 }] });
const answer = (id: number, text: string): RecallEntry => ({ id, kind: "pi.assistant", model: [{ role: "assistant", content: [{ type: "text", text }], timestamp: id * 1000 }] });

test("terms skip short and common words, and split CJK text into trigrams", () => {
	expect(recallTerms("What was the name of that ramen place in Osaka?")).toEqual(["name", "ramen", "place", "osaka"]);
	expect(recallTerms("上次说的拉面店")).toEqual(["上次说", "次说的", "说的拉", "的拉面", "拉面店"]);
});

test("search finds only what compaction moved out of context, best match first", () => {
	const recall = new Recall(db());
	const thread = 1;
	recall.add(thread, [
		user(1, "We loved the ramen place Ichiran in Osaka last spring."),
		answer(2, "Noted: Ichiran in Osaka, a ramen place you loved."),
		user(3, "Book a table for Friday.", "routine"),
		answer(4, "NO_REPLY"),
		user(5, "My car is a blue Golf."),
	]);
	// Nothing has left the context yet.
	expect(recall.search(thread, "the ramen place in Osaka")).toEqual([]);
	recall.add(thread, [{ id: 6, kind: "pi.compaction", head: 5 }, user(7, "Which ramen place did we like in Osaka?")]);
	const hits = recall.search(thread, "Which ramen place did we like in Osaka?");
	expect(hits.map((h) => h.id).sort()).toEqual(["r1", "r2"]);
	expect(hits[0]!.text).toContain("Ichiran");
	expect(recall.search(thread, "blue Golf")).toEqual([]);
	expect(recall.search(2, "ramen Osaka")).toEqual([]);
	// Adding the same entries again changes nothing.
	recall.add(thread, [user(1, "We loved the ramen place Ichiran in Osaka last spring.")]);
	expect(recall.search(thread, "ramen Osaka").length).toBe(2);
});

test("CJK text is found by its trigrams", () => {
	const recall = new Recall(db());
	recall.add(1, [user(1, "我们上次在大阪吃的拉面店叫一兰"), { id: 2, kind: "pi.compaction", head: 2 }]);
	expect(recall.search(1, "上次的拉面店叫什么？").map((h) => h.id)).toEqual(["r1"]);
});

test("zoom returns the original with its neighbours; reset empties the index", () => {
	const recall = new Recall(db());
	recall.add(1, [user(1, "First"), answer(2, "Second"), user(4, "Third"), { id: 5, kind: "pi.compaction", head: 5 }]);
	const z = recall.zoom(1, "r2");
	expect(z?.doc).toEqual({ entry: 2, who: "assistant", at: 2000, text: "Second" });
	expect(z?.before?.text).toBe("First");
	expect(z?.after?.text).toBe("Third");
	expect(recall.zoom(1, "r3")).toBeUndefined();
	expect(recall.zoom(1, "nonsense")).toBeUndefined();
	recall.reset();
	expect(recall.progress(1)).toEqual({ last: 0, head: 0 });
	expect(recall.zoom(1, "r2")).toBeUndefined();
});

test("an earlier recall schema is replaced cleanly and holding returns latest first", () => {
	const d = db();
	d.exec("CREATE VIRTUAL TABLE recall USING fts5(text, conversation UNINDEXED, entry UNINDEXED, who UNINDEXED, at UNINDEXED, tokenize = 'trigram'); CREATE TABLE recall_progress (conversation INTEGER PRIMARY KEY, last INTEGER NOT NULL, head INTEGER NOT NULL);");
	d.run("INSERT INTO recall VALUES (?, ?, ?, ?, ?)", ["stale", 1, 1, "you", 1000]);
	d.run("INSERT INTO recall_progress VALUES (?, ?, ?)", [1, 1, 0]);
	const recall = new Recall(d);
	expect(recall.progress(1)).toEqual({ last: 0, head: 0 });
	recall.add(1, [user(1, "Kyoto ramen"), answer(2, "Osaka ramen"), user(5, "Tokyo ramen")]);
	expect(recall.holding(1, "ramen", 2).map((r) => r.entry)).toEqual([5, 2]);
});

test("a word shorter than a trigram is found too, whatever its case, and a search goes on before an entry", () => {
	const recall = new Recall(db());
	recall.add(1, [user(1, "明天的渡轮几点？"), answer(2, "渡轮 at 9, 100% sure."), user(3, "Été or été?"), answer(4, "No ferry_x."), user(5, "渡轮取消了")]);
	recall.add(2, [user(6, "渡轮")]);
	const found = (part: string, before?: number, limit = 10) => recall.holding(1, part, limit, before).map((r) => r.entry);
	expect(found("渡轮")).toEqual([5, 2, 1]);
	expect(found("渡轮", undefined, 2)).toEqual([5, 2]);
	expect(found("渡轮", 2)).toEqual([1]);
	expect(found("AT")).toEqual([2]);
	expect(found("é")).toEqual([3]);
	// What LIKE reads as a pattern is only text here.
	expect(found("0%")).toEqual([2]);
	expect(found("%")).toEqual([2]);
	expect(found("y_")).toEqual([4]);
	expect(found("ferry", 4)).toEqual([]);
	expect(found("ferry", 5)).toEqual([4]);
});

test("an excerpt is cut around the first match", () => {
	const text = `${"a ".repeat(200)}the Ichiran ramen place ${"b ".repeat(200)}`;
	const cut = excerpt(text, ["ichiran"], 60);
	expect(cut.startsWith("…")).toBe(true);
	expect(cut.endsWith("…")).toBe(true);
	expect(cut).toContain("Ichiran");
});

test("a real Thread's entries index, and a compaction makes them recallable", async () => {
	const { BACKGROUND_CONTEXT: context } = await import("@earendil-works/chord/context");
	const { createModels } = await import("@earendil-works/pi-ai/models");
	const { fauxAssistantMessage, fauxProvider } = await import("@earendil-works/pi-ai/providers/faux");
	const { createRegistry, Harness, MemoryStorage } = await import("@earendil-works/pi-durable");
	const faux = fauxProvider({ provider: "faux", models: [{ id: "m", contextWindow: 100_000 }] });
	const models = createModels();
	models.setProvider(faux.provider);
	faux.setResponses([fauxAssistantMessage("Ichiran it is."), fauxAssistantMessage("Fine."), fauxAssistantMessage("summary"), fauxAssistantMessage("Ok.")]);
	const harness = await Harness.open(new MemoryStorage(), { models, registry: createRegistry() }, context);
	const root = await harness.root(context, { agent: { model: { provider: "faux", modelId: "m" } } });
	await root.configure({ compaction: { keepRecentTokens: 1 } }, context);
	for (const text of ["The ramen place in Osaka was Ichiran.", "Thanks."]) {
		const entry = { kind: "app.input", data: { origin: "user", source: "typed", text } };
		await (await root.submit({ type: "input", content: text, entry } as never, context)).wait(context);
	}
	await harness.waitForTask(await root.compact(undefined, context), context);
	await (await root.submit({ type: "input", content: "Next" }, context)).wait(context);
	const recall = new Recall(db());
	const id = root.id as number;
	const from = recall.progress(id).last + 1;
	let cursor: unknown;
	do {
		const page = await root.entries({ minEntryId: from as never, order: "ascending" }, 2, cursor as never, context);
		recall.add(id, page.items as unknown as RecallEntry[]);
		cursor = page.next;
	} while (cursor !== undefined);
	const hits = recall.search(id, "ramen Osaka");
	expect(hits.map((h) => h.who).sort()).toEqual(["you"]);
	expect(hits[0]!.text).toBe("The ramen place in Osaka was Ichiran.");
	expect(hits[0]!.at).toBeGreaterThan(0);
	expect(recall.search(id, "Ichiran").map((h) => h.who).sort()).toEqual(["assistant", "you"]);
	await harness.close(context);
});
