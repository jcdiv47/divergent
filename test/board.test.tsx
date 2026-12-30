// The Board and its pages.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

test("an artifact's screen controls work in any language: a search narrows as you type, a title sorts, a step ticks", async () => {
	const page = { Stack: [
		{ Search: { name: "q", placeholder: "查找" } },
		{ List: { each: "$.items", row: { Text: "$.title" }, filter: { text: "$ui.q", fields: ["$.title"] } } },
		{ Table: { each: "$.fares", columns: [{ label: "航空", value: "$.name" }, { label: "票价", value: "$.cost", align: "end" }] } },
		{ Timeline: { each: "$.steps", title: "$.title", done: "$.done", action: { run: "toggle", args: { id: "$.id" } } } },
	] };
	const model = { items: [{ id: "1", title: "护照" }, { id: "2", title: "相机" }], fares: [{ id: "a", name: "甲", cost: "€1,410" }, { id: "b", name: "乙", cost: "€335" }], steps: [{ id: "s1", title: "登机", done: false }] };
	const artifact = { id: "p1", botId: "jarvis", title: "旅行", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1, summary: "", model, pin: { order: 1, size: "small" }, views: { card: { Text: "" }, page } };
	const a = agent({ deepseek: true }, [{ ...state, artifacts: [artifact] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "act" ? null : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", locale: "zh-Hans-CN", width: 1180, height: 1200, modules: a.modules });
	await app.press("id:sidebar >> 旅行");
	await app.waitFor("相机");
	await app.type("label:查找", "护");
	await app.waitFor("相机", { state: "gone" });
	await app.waitFor("护照");
	const order = () => app.texts().filter((text) => text === "甲" || text === "乙").join("");
	expect(order()).toBe("甲乙");
	await app.press("label:按票价排序");
	await app.waitUntil(() => order() === "乙甲");
	await app.press("label:登机");
	expect(a.sent.some((m) => m.includes('"type":"act"') && m.includes('"action":"toggle"') && m.includes('"id":"s1"'))).toBe(true);
	a.close();
});

/** Pinned pages in order, then one that isn't pinned and one that is archived; `more` adds others. */
function boardPages(more: unknown[] = []) {
	const base = { botId: "jarvis", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1 };
	const list = { ...base, id: "list", title: "Groceries", summary: "2 left", pin: { order: 0, size: "small" }, model: { items: [{ id: "i1", text: "Oat milk", done: false }] }, views: { card: { List: { each: "$.items", row: { Check: { value: "$.done", label: "$.text", action: { run: "toggle", args: { id: "$.id" } } } } } } } };
	const water = { ...base, id: "water", title: "Water", summary: "Water: 0 ml today", pin: { order: 1, size: "medium" }, model: { latest: "0 ml", chart: [0, 200, 0] }, views: { card: { Stack: [{ Metric: { value: "$.latest" } }, { Chart: { kind: "line", values: "$.chart" } }] } } };
	const trip = { ...base, id: "trip", title: "Lisbon", summary: "In 9 days", pin: { order: 2, size: "medium" }, model: {}, views: { card: { Text: "Flights booked" } } };
	return [list, water, trip, { ...trip, id: "loose", title: "Gift ideas", summary: "3 ideas", pin: undefined }, { ...trip, id: "old", title: "Old packing", summary: "Empty", status: "archived", pin: undefined }, ...more];
}

async function openBoard(pages: unknown[], platform: "ios" | "macos" = "macos") {
	const a = agent({ deepseek: true }, [{ ...state, artifacts: pages }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "act" || m.type === "artifact" ? null : undefined), platform === "macos" ? "mac" : "phone");
	const app = await open("../App.tsx", platform === "macos" ? { platform, width: 1180, height: 1200, modules: a.modules } : { modules: a.modules });
	if (platform === "macos") await app.press("id:nav-board");
	else {
		await app.press("id:about-bot");
		await app.press("id:place-board");
	}
	await app.waitFor("id:board");
	return { a, app, sent: (type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).map((m) => (m.command ?? m) as Record<string, unknown>).filter((m) => m.type === type) };
}

test("the Board says each thing once: a summary only where the view doesn't, pinned pages only as tiles", async () => {
	const { a, app } = await openBoard(boardPages(), "ios");
	await app.waitFor("2 left");
	await app.waitFor("0 ml");
	expect(app.texts()).not.toContain("Water: 0 ml today");
	expect(app.texts().filter((text) => text === "Water").length).toBe(1);
	await app.waitFor("Gift ideas");
	expect(app.texts()).not.toContain("Old packing");
	await app.press("id:board-archived");
	await app.waitFor("Old packing");
	// Few pages need no search.
	expect(app.count("label:Search pages")).toBe(0);
	a.close();
});

test("a tap on a tile opens its page, and one on a control in it only works the control", async () => {
	const { a, app, sent } = await openBoard(boardPages(), "ios");
	await app.press("label:Oat milk");
	expect(sent("act").length).toBe(1);
	await app.waitFor("id:board-grid");
	expect(app.count("id:artifact-page")).toBe(0);
	await app.press("Flights booked");
	await app.waitFor("id:artifact-page");
	a.close();
});

test("the Mac's Board: a tile's menu, a drag to another's place, and a pin for the others", async () => {
	const { a, app, sent } = await openBoard(boardPages());
	await app.rightClick("id:tile-water");
	await app.press("Large");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "water", op: "resize", size: "large" });
	await app.drag("id:tile-trip", "id:tile-list");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "trip", op: "move", delta: -2 });
	await app.press("id:pin-loose");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "loose", op: "pin" });
	a.close();
});

test("Edit arranges the Board as a list: sizes, a grip, a minus and a plus", async () => {
	const { a, app, sent } = await openBoard(boardPages());
	await app.press("id:board-edit-toggle");
	await app.waitFor("id:board-edit");
	expect(app.count("id:board-grid")).toBe(0);
	await app.press("id:edit-water >> label:Small");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "water", op: "resize", size: "small" });
	await app.drag("id:grip-list", "id:edit-trip");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "list", op: "move", delta: 1 });
	await app.press("id:unpin-trip");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "trip", op: "unpin" });
	await app.press("id:add-loose");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "loose", op: "pin" });
	await app.press("id:board-edit-toggle");
	await app.waitFor("id:board-grid");
	a.close();
});

test("from eight pages on the Board has a search, which finds pinned and archived pages too", async () => {
	const loose = (n: number) => ({ ...(boardPages()[3] as object), id: `n${n}`, title: `Page ${n}`, summary: "" });
	const { a, app } = await openBoard(boardPages([loose(1), loose(2), loose(3)]));
	await app.type("label:Search pages", "gro");
	await app.waitFor("id:board-grid", { state: "gone" });
	await app.waitFor("id:page-list");
	await app.clear("label:Search pages");
	await app.type("label:Search pages", "old");
	await app.waitFor("Archived · Empty");
	await app.type("label:Search pages", "zzz");
	await app.waitFor("No matching pages");
	a.close();
});

for (const platform of ["ios", "macos"] as const)
	test(`an empty Board offers kinds of page, which begin the request in the composer (${platform})`, async () => {
		const { a, app } = await openBoard([], platform);
		await app.press("id:begin-checklist");
		await app.waitFor("id:composer");
		await app.waitUntil(() => app.texts().some((text) => text.includes("Make me a checklist for")));
		a.close();
	});

test("a page's list, number and day are chosen in place: a name from the list, a step or a typed number, a day of the calendar", async () => {
	const page = { Stack: [
		{ Picker: { label: "Airline", value: "$.airline", options: ["TAP", "Iberia", "KLM", "Delta"].map((name) => ({ label: name, value: name })), action: { run: "airline" } } },
		{ Stepper: { label: "Bags", value: "$.bags", min: 0, max: 9, action: { run: "bags" } } },
		{ Form: { fields: [{ name: "day", label: "Day", kind: "date", value: "2026-03-12" }], submit: "Book", action: { run: "book" } } },
	] };
	const artifact = { id: "p1", botId: "jarvis", title: "Trip", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1, summary: "", model: { airline: "TAP", bags: 2 }, pin: { order: 1, size: "small" }, views: { card: { Text: "" }, page } };
	const a = agent({ deepseek: true }, [{ ...state, artifacts: [artifact] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "act" ? null : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 1200, modules: a.modules });
	const acted = (action: string, value: string) => app.waitUntil(() => a.sent.some((m) => m.includes(`"action":"${action}"`) && m.includes(value)));
	await app.press("id:sidebar >> Trip");
	await app.press("label:Airline");
	await app.press("KLM");
	await acted("airline", '"value":"KLM"');
	// After the 2 that is there: 27, held to the most it takes. Nothing goes out while it is typed.
	await app.type("label:Bags", "7");
	expect(a.sent.some((m) => m.includes('"action":"bags"'))).toBe(false);
	await app.submit("label:Bags");
	await acted("bags", '"value":9');
	await app.press("label:Day: Thu, Mar 12, 2026");
	await app.press("20");
	await app.press("Book");
	await acted("book", '"day":"2026-03-20"');
	// Return sent the number, and leaving the field didn't again.
	expect(a.sent.filter((m) => m.includes('"action":"bags"')).length).toBe(1);
	a.close();
});
