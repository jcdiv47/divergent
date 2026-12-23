// The phone's Places drawer, and going back.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

test("a mouse's back button leaves a page on the Mac, as Back does", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "Look up the ferries", status: "done", reports: [], createdAt: 1, updatedAt: 2 }] },
		{ type: "thread", items: [], hasEarlier: false },
	], (m) => (m.type === "task-transcript" ? [] : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-tasks");
	await app.press("Find ferries");
	await app.waitFor("id:task-detail");
	await app.press("id:task-detail", { button: "back" });
	await app.waitFor("id:task-detail", { state: "gone" });
	await app.waitFor("id:tasks");
	a.close();
});

test("a swipe to the right opens Places, one to the left closes it, and one let go halfway changes nothing", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello");
	expect(app.count("id:places")).toBe(0);
	// Let go at rest before halfway, it goes back; the same way with speed is a flick, and opens.
	await app.dragAndHold("id:thread", { x: 60 });
	await app.wait(100);
	await app.drop();
	await app.waitFor("id:places", { state: "gone" });
	await app.drag("id:thread", { x: -200 });
	expect(app.count("id:places")).toBe(0);
	await app.drag("id:thread", { x: 260 });
	await app.waitFor("id:place-board");
	await app.drag("id:places", { x: -220 });
	await app.waitFor("id:places", { state: "gone" });
});

test("a tap on the Thread beside the drawer closes it, and only that", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:open-places");
	await app.press("id:places-drawer-close", { position: { x: 20, y: 400 } });
	await app.waitFor("id:places", { state: "gone" });
	await app.waitFor("Hello");
});

test("a place chosen in the drawer opens as the drawer closes, and a swipe to the right there opens the drawer again", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:open-places");
	// Each page the drawer opens, Search and Settings too: what was chosen there goes back there.
	for (const [choice, page] of [["place-tasks", "tasks"], ["place-board", "board"], ["places-settings", "settings"], ["places-search", "search"], ["place-notes", "notes"]] as const) {
		await app.press(`id:${choice}`);
		await app.waitFor(`id:${page}`);
		await app.waitFor("id:places", { state: "gone" });
		await app.drag(`id:${page}`, { x: 260 });
		await app.waitFor("id:places");
		expect(app.count(`id:${page}`)).toBe(1);
	}
	// The place that shows already: the drawer only closes over it.
	await app.press("id:place-notes");
	await app.waitFor("id:places", { state: "gone" });
	expect(app.count("id:notes")).toBe(1);
	await app.press("id:open-places");
	await app.press("id:place-thread");
	await app.waitFor("id:places", { state: "gone" });
	await app.waitFor("id:notes", { state: "gone" });
});

test("a page opened from another page keeps Back, and a swipe to the right there never opens the drawer", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:open-search");
	await app.waitFor("id:search");
	expect(app.count("id:open-thread")).toBe(0);
	await app.drag("id:search", { x: 260 });
	expect(app.count("id:places")).toBe(0);
	await app.back();
	await app.waitFor("id:search", { state: "gone" });
	// Above a place too: a page of Settings goes back to Settings, and only there does a swipe open the drawer.
	await app.press("id:open-places");
	await app.press("id:places-settings");
	await app.waitFor("id:settings");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("Appearance");
	await app.waitFor("Language");
	await app.drag("Language", { x: 260 });
	expect(app.count("id:places")).toBe(0);
	await app.back();
	await app.waitFor("Language", { state: "gone" });
	await app.drag("id:settings", { x: 260 });
	await app.waitFor("id:places");
});

test("Search takes the keys once its page stands still, from the header and from the drawer", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules, clock: {} });
	const typed = () => app.value("label:Search this Thread");
	await app.press("id:open-search");
	await app.clock!.runFor(1500);
	await app.keyboard.press("a");
	expect(typed()).toBe("a");
	await app.back();
	await app.clock!.runFor(1500);
	await app.press("id:open-places");
	await app.clock!.runFor(1500);
	app.clock!.pause();
	await app.press("id:places-search");
	// The page stands under the drawer, which has yet to close over it.
	await app.clock!.runFor(200);
	expect(app.count("id:places")).toBe(1);
	await app.keyboard.press("b");
	expect(typed()).toBe("");
	await app.clock!.runFor(800);
	expect(app.count("id:places")).toBe(0);
	await app.keyboard.press("c");
	expect(typed()).toBe("c");
});

test("a place's header has the Thread one tap away, and the Thread is as it was left", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.type("id:composer", "Half a thought");
	await app.press("id:open-places");
	await app.press("id:place-board");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("id:open-thread");
	await app.waitFor("id:board", { state: "gone" });
	expect(app.value("id:composer")).toBe("Half a thought");
	// Android's back button leaves a place for the Thread as well.
	await app.press("id:open-places");
	await app.press("id:place-tasks");
	await app.waitFor("id:places", { state: "gone" });
	await app.back();
	await app.waitFor("id:tasks", { state: "gone" });
	expect(app.count("id:places")).toBe(0);
});

test("the Thread keeps the reading position through a trip to a place", async () => {
	const items = Array.from({ length: 40 }, (_, i) => ({ kind: "user", id: `u${i}`, text: `Message number ${i}`, source: "typed" }));
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Message number 39");
	await app.scroll("id:thread", -900);
	const at = () => app.layout("Message number 25")?.y;
	const before = at();
	expect(before !== undefined).toBe(true);
	await app.press("id:open-places");
	await app.press("id:place-board");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("id:open-thread");
	await app.waitFor("id:board", { state: "gone" });
	expect(at()).toBe(before);
});

test("the drawer opens and closes with less motion too", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules, reducedMotion: true });
	await app.press("id:open-places");
	await app.press("id:place-routines");
	await app.waitFor("id:routines");
	await app.waitFor("id:places", { state: "gone" });
});
