// HTML pages (docs/architecture/artifacts.md "HTML pages"): what is kept, and edits in place.
import { expect, test } from "bun:test";
import { runInNewContext } from "node:vm";
import "./support/host.ts";
import { actionNames, ArtifactViews, artifactView, editHtml, htmlError, logicContext, prepare } from "../src/agent/artifacts.ts";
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

// ---- what a state keeps of each artifact ----

const DAY = 86_400_000;
const NOON = Date.UTC(2026, 11, 26, 12);
/** `summary` is what `expression` says of the data `d` and the context `ctx`. */
const telling = (expression: string) => `export function derive(d, ctx) { return { items: d.ideas, summary: String(${expression}) }; }`;

/** An artifact whose logic is `logic`, and how often logic ran since the last look. */
function counted(logic: string) {
	let runs = 0;
	const run = globalThis.__native.logicRun;
	globalThis.__native.logicRun = (program: string) => (runs++, run(program));
	return { artifact: { ...record(), logic }, ran: () => [runs, (runs = 0)][0] };
}

test("a view model is kept until the artifact or the day, zone or locale changes", () => withLogic(() => {
	const { artifact, ran } = counted(telling("`${d.ideas.length} on ${ctx.today} in ${ctx.tz}, ${ctx.locale}`"));
	const views = new ArtifactViews();
	const at = (now: number, more = {}) => ({ ...logicContext(now), ...more });
	const first = views.view(artifact, at(NOON));
	expect(first).toEqual(artifactView(artifact, at(NOON)));
	ran();
	expect(views.view(artifact, at(NOON + 60_000))).toEqual(first);
	expect(ran()).toBe(0);
	// What changes without a new revision shows at once, and runs nothing.
	expect(views.view({ ...artifact, title: "Plans", tainted: true, pin: { order: 0, size: "large" }, status: "archived" }, at(NOON))).toMatchObject({ title: "Plans", tainted: true, pin: { size: "large" }, status: "archived" });
	expect(ran()).toBe(0);

	expect(views.view(artifact, at(NOON + DAY)).summary).toBe("1 on 2026-12-27 in UTC, en-US");
	expect(views.view(artifact, at(NOON + DAY, { tz: "Asia/Tokyo" })).summary).toBe("1 on 2026-12-27 in Asia/Tokyo, en-US");
	expect(views.view(artifact, at(NOON + DAY, { locale: "zh-CN" })).summary).toBe("1 on 2026-12-27 in UTC, zh-CN");
	expect(ran()).toBe(3);

	expect(views.view({ ...artifact, rev: 2, data: { ideas: ["Tea", "Milk"] } }, at(NOON)).summary).toBe("2 on 2026-12-26 in UTC, en-US");
	// Nor does an edit that forgot its revision show what was before.
	expect(views.view({ ...artifact, rev: 2, data: { ideas: [] } }, at(NOON)).summary).toBe("0 on 2026-12-26 in UTC, en-US");
	expect(views.view({ ...artifact, rev: 2, logic: telling("'new logic'") }, at(NOON)).summary).toBe("new logic");
	expect(views.view({ ...artifact, rev: 3, views: { card: { Use: "Tile" }, components: { Tile: { Text: "Hi" } } } }, at(NOON)).views.card).toEqual({ Text: "Hi" });
}));

test("logic that reads the time or a random number runs each time, and so does logic that failed", () => withLogic(() => {
	for (const reads of ["ctx.now", "JSON.stringify(ctx)", "Date.now()", "new Date().getTime()", "new (new Date(0).constructor)().getTime()", "Date()", "Math.random()", "std.id()"]) {
		const { artifact, ran } = counted(telling(reads));
		const views = new ArtifactViews();
		const said = [NOON, NOON + 5000].map((now) => views.view(artifact, logicContext(now)).summary);
		expect([reads, ran()]).toEqual([reads, 2]);
		expect(said[0]).not.toBe(said[1]!);
	}
	// A date made from the data is not the time.
	for (const fixed of ["new Date(0).toISOString()", "new Date('2026-12-26').getTime()", "Date.UTC(2026, 0, 1)", "new Date(5) instanceof Date", "std.dates.week().join()", "std.fmt.relative('2026-12-25')"]) {
		const { artifact, ran } = counted(telling(fixed));
		const views = new ArtifactViews();
		const said = [NOON, NOON + 5000].map((now) => views.view(artifact, logicContext(now)).summary);
		expect([fixed, ran()]).toEqual([fixed, 1]);
		expect(said[0]).toBe(said[1]!);
	}
	const { artifact, ran } = counted("export function derive() { throw new Error('No data yet'); }");
	const views = new ArtifactViews();
	for (let n = 0; n < 2; n++) expect(views.view(artifact)).toMatchObject({ summary: "", error: expect.stringContaining("No data yet") });
	expect(ran()).toBe(2);
}));

test("what is kept can't be changed by who reads it, never freezes the store's own, and goes with its artifact", () => withLogic(() => {
	const { artifact, ran } = counted(telling("'kept'"));
	artifact.views = { card: { Use: "Tile", when: { "$ui.view": "board" } }, components: { Tile: { Text: { text: "Hi" } } } };
	const views = new ArtifactViews();
	const seen = views.view(artifact);
	expect(() => (seen.model.items as string[]).push("Mine")).toThrow();
	expect(() => ((seen.views.card as { Text: { text: string } }).Text.text = "Mine")).toThrow();
	expect(views.view(artifact)).toEqual(artifactView(artifact));
	expect(Object.isFrozen(artifact.views.card.when)).toBe(false);
	const plain = { ...artifact, id: "a_2", logic: undefined };
	views.view(plain);
	expect(Object.isFrozen(plain.data.ideas)).toBe(false);

	ran();
	views.retain({ a_1: artifact });
	views.view(artifact);
	expect(ran()).toBe(0);
	views.retain({});
	views.view(artifact);
	expect(ran()).toBe(1);
}));
