// Getting around the phone: the list of bots, a Thread above it, the bot's page above that with its places, and back.
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

const hello = { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false };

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

test("the app opens in a Thread, Back leads to the bots, and a bot chosen there opens its Thread", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots, hello, { type: "thread", botId: "homelab", items: [{ kind: "answer", id: "a2", steps: [], text: "Homelab here." }], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello");
	await app.back();
	await app.waitFor("id:thread", { state: "gone" });
	await app.press("id:bot-homelab");
	await app.waitFor("Homelab here.");
	expect(app.accessibility("id:about-bot")?.label).toBe("About Homelab");
});

test("every place is on the bot's page, one page above it, and Back leads to that page and on to the Thread", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, hello]);
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.press("id:about-bot");
	for (const place of ["library", "board", "tasks", "notes", "routines"]) {
		await app.press(`id:place-${place}`);
		await app.waitFor(`id:${place}`);
		await app.back();
		await app.waitFor(`id:${place}`, { state: "gone" });
		await app.waitFor("id:bot-page");
	}
	// The Thread is under its bot's page: Back is the way there, and no button says it again.
	expect(app.count("id:bot-message")).toBe(0);
	await app.back();
	await app.waitFor("id:bot-page", { state: "gone" });
	await app.waitFor("Hello");
});

test("a bot's page says what its places hold: pinned pages, tasks that run or wait on you, routines that are on", async () => {
	const pinned = { id: "a1", botId: "jarvis", title: "Backups", icon: "list", status: "active", rev: 1, updatedAt: 1, summary: "", model: {}, views: {}, pin: { order: 1, size: "small" } };
	const task = (id: string, botId: string, status: string) => ({ id, botId, role: "worker", tier: "fast", title: id, brief: "", status, reports: [], createdAt: 1, updatedAt: 2 });
	const shown = { ...twoBots, artifacts: [pinned], tasks: [task("t1", "jarvis", "running"), task("t2", "homelab", "running")] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, shown, hello], () => undefined);
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.press("id:about-bot");
	await app.waitFor("1 pinned");
	await app.waitFor("1 running");
	await app.waitFor("0 on");
	a.push({ ...shown, tasks: [...shown.tasks, task("t3", "jarvis", "needs_decision")] });
	await app.waitFor("1 waiting on you");
	a.close();
});

test("Search takes the keys once its page stands still", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules, clock: {} });
	await app.press("id:open-search");
	await app.clock!.runFor(1500);
	await app.keyboard.press("a");
	expect(app.value("label:Search this Thread")).toBe("a");
	await app.back();
	await app.clock!.runFor(1500);
	await app.back();
	await app.clock!.runFor(1500);
	await app.press("id:search-all");
	await app.clock!.runFor(1500);
	await app.keyboard.press("c");
	expect(app.value("label:Search all bots")).toBe("c");
});

test("what is written to a bot and not sent waits in its Thread, also through the list and another bot's", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots, hello]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.type("id:composer-input", "Half a thought");
	await app.press("id:about-bot");
	await app.back();
	expect(app.value("id:composer-input")).toBe("Half a thought");
	await app.back();
	await app.press("id:bot-homelab");
	await app.waitFor("id:composer");
	expect(app.value("id:composer-input")).toBe("");
	await app.back();
	await app.press("id:bot-jarvis");
	await app.waitFor("Half a thought");
	// It can be sent at once, and then it is gone.
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes("Half a thought") && m.includes('"botId":"jarvis"')));
	await app.back();
	await app.press("id:bot-jarvis");
	await app.waitFor("id:composer");
	expect(app.value("id:composer-input")).toBe("");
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
	await app.press("id:about-bot");
	await app.press("id:place-board");
	await app.waitFor("id:board");
	await app.back();
	await app.back();
	await app.waitFor("id:bot-page", { state: "gone" });
	expect(at()).toBe(before);
});

test("a page asked for from the Board of a bot whose Thread isn't open begins in that bot's composer", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots, hello]);
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.press("id:about-bot");
	await app.press("id:place-board");
	await app.press("id:begin-checklist");
	await app.waitFor("id:board", { state: "gone" });
	await app.waitUntil(() => (app.value("id:composer-input") ?? "").startsWith("Make me a checklist for"));
});

test("Search over all bots finds them by name and by what was said, and opens a match in its own bot", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots, hello], (m) => {
		const asked = a.sent.map((text) => JSON.parse(text) as { botId?: string; command?: { type: string } }).findLast((x) => x.command?.type === m.type);
		if (m.type === "search") return asked?.botId === "homelab" ? Array.from({ length: 5 }, (_, i) => ({ entryId: 20 + i, text: `The jar of backups ${i}`, role: "assistant" })) : [];
		if (m.type === "thread-history") return asked?.botId === "homelab" ? [{ kind: "answer", id: "a20", entry: 20, steps: [], text: "The jar of backups 0" }] : [];
		return undefined;
	});
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.waitFor("Hello");
	await app.back();
	await app.press("id:search-all");
	await app.type("label:Search all bots", "jar");
	await app.waitFor("id:found-bot-jarvis");
	await app.waitFor("id:result-homelab-20");
	// Three of a bot's, and the rest when asked for.
	expect(app.count("id:result-homelab-23")).toBe(0);
	await app.press("id:more-homelab");
	await app.waitFor("id:result-homelab-24");
	await app.press("id:result-homelab-20");
	await app.waitFor("id:search-match");
	await app.back();
	await app.waitFor("id:result-homelab-20");
	await app.press("id:found-bot-jarvis");
	await app.waitFor("Hello");
	await app.back();
	await app.waitFor("id:bots-page");
	a.close();
});
