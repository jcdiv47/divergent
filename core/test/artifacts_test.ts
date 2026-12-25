// HTML pages (docs/architecture/artifacts.md "HTML pages"): what is kept, and edits in place.
import { expect, test } from "bun:test";
import { runInNewContext } from "node:vm";
import "./support/host.ts";
import { actionNames, artifactView, editHtml, htmlError, prepare } from "../src/agent/artifacts.ts";
import type { ArtifactRecord } from "../src/agent/state.ts";

const logic = "export function derive(d) { return { ...d, summary: `${d.ideas.length} ideas` }; }\nexport const actions = { add: (d, { value }) => ({ ideas: [...d.ideas, value] }), clear: () => ({ ideas: [] }) };";
const page = (html: string) => ({ title: "Ideas", schema: { type: "object" }, data: { ideas: ["Tea"] }, logic, views: { card: { Text: "$.summary" } }, html });

/** Logic runs for real here, where the shared host answers null. In a context of its own: it sets the clock. */
function withLogic(run: () => void) {
	const before = globalThis.__native.logicRun;
	globalThis.__native.logicRun = (program: string) => runInNewContext(program) as string;
	try {
		run();
	} finally {
		globalThis.__native.logicRun = before;
	}
}

function record(html?: string): ArtifactRecord {
	const { title, schema, data, views } = page("");
	return { id: "a_1", botId: "jarvis", title, schema, data, logic, views, html, status: "active", rev: 1, createdAt: 1, updatedAt: 1, createdBy: "user" } as ArtifactRecord;
}

test("a page is kept within its size and only when it loads nothing from outside", () => {
	expect(htmlError("<p>Hi</p><script>const img = `<img src=\"${url}\">`;</script><a href=\"https://example.com\">x</a><img src='data:image/png;base64,AA'>")).toBeUndefined();
	expect(htmlError('<script src="https://cdn.example.com/d3.js"></script>')).toContain("https://cdn.example.com/d3.js");
	expect(htmlError("<link rel=stylesheet href=style.css>")).toContain("style.css");
	expect(htmlError("<style>@import url('https://fonts.example.com/a');</style>")).toContain("no network");
	expect(htmlError("é".repeat(64_000))).toBeUndefined();
	expect(htmlError("é".repeat(64_001))).toContain("128002 bytes");
	// A page made to be slow to check isn't.
	const from = performance.now();
	htmlError("<script ".repeat(16_000));
	htmlError(`<img ${" src".repeat(30_000)}`);
	expect(performance.now() - from).toBeLessThan(1000);
});

test("edits land exactly once, or not at all", () => {
	expect(editHtml("<h1>Tea</h1><p>Tea</p>", [{ find: "<h1>Tea", replace: "<h1>$& Milk" }, { find: "Milk", replace: "Oat" }])).toBe("<h1>$& Oat</h1><p>Tea</p>");
	expect(() => editHtml("<h1>Tea</h1><p>Tea</p>", [{ find: "Tea", replace: "x" }])).toThrow("2 times");
	expect(() => editHtml("<p>Tea</p>", [{ find: "Milk", replace: "x" }])).toThrow("0 times");
	expect(() => editHtml("<p>Tea</p>", [{ find: "", replace: "x" }])).toThrow("0 times");
});

test("the UI is told of a page and its actions, not sent it with every state", () => withLogic(() => {
	expect(prepare(page("<p>Hi</p>")).html).toBe("<p>Hi</p>");
	expect(prepare(page("")).html).toBeUndefined();
	expect(() => prepare({ ...page("<p>Hi</p>"), views: undefined })).toThrow("views.card is required");
	expect(() => prepare({ ...page("<p>Hi</p>"), views: { card: { type: "text", text: "$.summary" } } })).toThrow('views.card: a view is a node named by its key, like { "Text"');
	const view = artifactView(record("<p>secret source</p>"));
	expect(view).toMatchObject({ htmlRev: 1, summary: "1 ideas" });
	expect(JSON.stringify(view)).not.toContain("secret source");
	expect(artifactView(record()).htmlRev).toBeUndefined();
	expect(actionNames(record())).toEqual(["add", "clear"]);
}));
