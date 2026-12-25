// The live run's thinking in the Thread view (app.md "Live progress").
import { expect, test } from "bun:test";
import { buildThread, thinkingTail } from "../src/agent/view.ts";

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
