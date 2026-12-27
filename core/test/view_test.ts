// The live run's thinking in the Thread view (app.md "Live progress").
import { expect, test } from "bun:test";
import { buildThread, thinkingTail, ThreadBuilder } from "../src/agent/view.ts";
import { said } from "../src/agent/said.ts";

test("the tail of the thinking starts at a line's start and moves only by whole lines", () => {
	const line = "Comparing the ferries again, hour by hour.";
	const text = Array.from({ length: 60 }, (_, i) => `${i} ${line}`).join("\n");
	const starts = new Set<number>();
	for (let end = 1; end <= text.length; end++) {
		const so = text.slice(0, end).trim();
		const tail = thinkingTail(so);
		expect(so.endsWith(tail)).toBe(true);
		expect(tail.length >= Math.min(so.length, 600)).toBe(true);
		const start = so.length - tail.length;
		expect(start === 0 || so[start - 1] === "\n").toBe(true);
		starts.add(start);
	}
	expect(starts.size <= 60).toBe(true);
});

test("one very long line is cut in large steps, never inside an emoji", () => {
	const starts = new Set<number>();
	for (const text of ["word ".repeat(4000), `a${"🚢".repeat(10000)}`]) {
		starts.clear();
		for (let end = 1000; end <= text.length; end += 100) {
			const so = text.slice(0, end).trim();
			const tail = thinkingTail(so);
			expect(tail.length <= 4000).toBe(true);
			expect(/^[\uDC00-\uDFFF]/.test(tail)).toBe(false);
			starts.add(so.length - tail.length);
		}
		expect(starts.size <= 11).toBe(true);
	}
});

test("while a tool runs, the last thinking stays", () => {
	const entries = [
		{ id: 1, kind: "pi.user", data: { text: "Plan a trip" } },
		{ id: 2, kind: "pi.assistant", model: [{ role: "assistant", content: [{ type: "thinking", thinking: "Ferries first." }, { type: "toolCall", id: "a", name: "search_notes", arguments: {} }] }] },
	];
	const live = (state: object) => buildThread(entries, { run: {}, ...state } as never, false, 0).live;
	expect(live({ tools: [{ callId: "a", status: "running" }] })?.thinking).toBe("Ferries first.");
	expect(live({ generation: { message: { content: [{ type: "thinking", thinking: "Then trains." }] } } })?.thinking).toBe("Then trains.");
});

test("a Thread followed as it streams has the view a new build gives, and builds its rows only when they changed", () => {
	const ask = { id: 1, kind: "app.input", data: { origin: "bot", from: "chef", text: "What's on?" } };
	const hello = { id: 2, kind: "pi.assistant", model: [{ role: "assistant", content: "A play." }] };
	const next = { id: 3, kind: "pi.user", data: { text: "Book it" } };
	const calls = { id: 4, kind: "pi.assistant", model: [{ role: "assistant", content: [{ type: "text", text: "One moment." }, ...["a", "b"].map((id) => ({ type: "toolCall", id, name: "web_search", arguments: { query: id } }))] }] };
	const result = { id: 5, kind: "pi.tool-result", model: [{ role: "toolResult", toolCallId: "a", content: "Found" }] };
	const streaming = (text: string) => ({ run: {}, generation: { message: { content: [{ type: "text", text }] } } });
	const tools = (...ids: string[]) => ({ run: {}, tools: ids.map((callId) => ({ callId, status: "running" })) });
	const builder = new ThreadBuilder();
	let chef = "Chef";
	const name = (id: string) => (id === "chef" ? chef : said("bot.another"));
	const first = [ask, hello, next];
	const second = [...first, calls];
	const third = [...second, result];
	const view = (entries: object[], live: object | undefined) => {
		const built = builder.build(entries as never, live as never, true, 7, name);
		expect(built).toEqual(buildThread(entries as never, live as never, true, 7, name));
		return built;
	};
	const start = view(first, streaming("O"));
	expect(view(first, streaming("One mom")).items).toBe(start.items);
	const both = view(second, tools("a", "b"));
	expect(both.items).not.toBe(start.items);
	// A call's step goes on and off with the live part, and leaves no trace in what is kept.
	for (const live of [tools("a"), tools(), tools("a", "b"), tools("b")]) expect(view(second, live).items).toBe(both.items);
	expect(view(third, tools("b")).live!.steps.map((s) => s.status)).toEqual(["done", "running"]);
	// The same entries after the run: its answer is a row now.
	expect(view(third, {}).items.length).toBe(both.items.length + 1);
	const before = view(third, {});
	expect(view(third, {}).items).toBe(before.items);
	chef = "Cook";
	expect(view(third, {}).items[0]).toMatchObject({ kind: "handoff", fromName: "Cook" });
});

test("each row says when it was sent or came: an answer by its last words, a card by its own time", () => {
	const entries = [
		{ id: 1, kind: "app.input", data: { origin: "user", text: "Remind me" }, model: [{ role: "user", content: "Remind me", timestamp: 1000 }] },
		{ id: 2, kind: "pi.assistant", model: [{ role: "assistant", timestamp: 2000, content: [{ type: "toolCall", id: "a", name: "routine_create", arguments: {} }] }] },
		{ id: 3, kind: "pi.assistant", model: [{ role: "assistant", timestamp: 3000, content: "Done." }] },
		{ id: 4, kind: "app.card", data: { type: "notice", at: 9000 } },
		{ id: 5, kind: "app.card", data: { type: "notice" } },
	];
	const at = (from: object[]) => buildThread(from as never, undefined, false, undefined).items.map((item) => item.at);
	expect(at(entries)).toEqual([1000, 3000, 9000, 3000]);
	expect("at" in buildThread([{ id: 1, kind: "pi.user", data: { text: "Hi" } }], undefined, false, undefined).items[0]!).toBe(false);
});
