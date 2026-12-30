// The search over everything: one list of all bots, the newest first, and each kind opening where it lives.
import { expect, open, test } from "nsh/test";
import { around } from "../src/format";
import { agent, state, twoBots } from "./agent";

const MINUTE = 60_000;
const DAY = 24 * 60 * MINUTE;
const now = Date.now();
const hello = { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false };

type Asked = { type: string; query?: string; before?: number; id?: string; around?: number };
type Message = { entryId: number; text: string; role: string; at?: number };

/** An agent whose bots each answer for themselves; what `answer` leaves undefined never comes. */
function bots(view: unknown, answer: (botId: string, m: Asked) => unknown, kind = "phone") {
	const a = agent({ deepseek: true }, [view, hello], (m) => {
		const { botId } = JSON.parse(a.sent.at(-1)!) as { botId?: string };
		return answer(botId ?? "", m as Asked);
	}, kind);
	return a;
}

const full = {
	...twoBots,
	rooms: [{ id: "r1", name: "Ferry club", members: [{ id: "jarvis", name: "Jarvis" }, { id: "homelab", name: "Homelab" }], rev: 1, discussion: null }],
	routines: [
		{ id: "r7", botId: "homelab", name: "Ferry check", schedule: "Every day at 1:30 PM", status: "enabled", action: { kind: "run", instruction: "Look" }, delivery: "direct", runs: 3, lastAt: now - 10 * MINUTE, trigger: { kind: "every" } },
		{ id: "r8", botId: "jarvis", name: "Water", schedule: "Mondays", status: "enabled", action: { kind: "notify", text: "Before the ferry leaves" }, delivery: "direct", runs: 0, trigger: { kind: "every" } },
	],
	tasks: [{ id: "t1", botId: "homelab", role: "researcher", tier: "fast", title: "Timetables", brief: "Every ferry from the harbor", status: "done", reports: [], createdAt: 1, updatedAt: now - 40 * MINUTE }],
	artifacts: [{ id: "a1", botId: "homelab", title: "Ferry prices", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: now - 20 * MINUTE, summary: "Three of them", model: {}, views: { card: {} } }],
};
const messages: Record<string, Message[]> = {
	jarvis: [{ entryId: 9, text: "Which ferry is the first one?", role: "user", at: now - 30 * MINUTE }, { entryId: 4, text: "The **ferry** left.", role: "assistant", at: now - 3 * DAY }],
	homelab: [{ entryId: 6, text: "Your ferry is at nine.", role: "assistant", at: now - 5 * MINUTE }],
};
const everything = (botId: string, m: Asked) => {
	if (m.type === "search") return messages[botId];
	if (m.type === "notes") return botId === "homelab" ? [{ id: "n1", title: "Trip", tags: [], mtime: now - 25 * MINUTE, excerpt: "Take the early ferry", version: "1" }] : [];
	if (m.type === "note") return { title: "Trip", body: "Take the early ferry", tags: [], version: "1" };
	if (m.type === "thread-history") return botId === "homelab" ? [{ kind: "answer", id: "a6", entry: 6, steps: [], text: "Your ferry is at nine." }] : [{ kind: "user", id: "u9", text: "Which ferry is the first one?", source: "typed" }];
	if (m.type === "task-transcript") return [];
	if (m.type === "room") return { messages: [], hasEarlier: false };
	return undefined;
};

type App = Awaited<ReturnType<typeof open>>;
/** The results from the top down. A cell the list keeps for another row is in the tree still, and not on screen. */
const shown = (app: App) => {
	type Node = ReturnType<App["layoutTree"]>[number];
	const all = (nodes: Node[]): Node[] => nodes.flatMap((node) => [node, ...all(node.children)]);
	return all(app.layoutTree()).filter((node) => node.testID?.startsWith("result-") && app.count(`id:${node.testID}`) > 0).sort((a, b) => a.frame.y - b.frame.y).map((node) => node.testID!.slice("result-".length));
};

test("Search finds everything of every bot in one list, the newest first", async () => {
	const a = bots(full, everything);
	const app = await open("../App.tsx", { height: 1400, modules: a.modules });
	await app.waitFor("Hello");
	// The Thread's header has none: Search is with the list of bots.
	expect(app.count("label:Search")).toBe(0);
	await app.back();
	await app.press("id:open-search");
	await app.waitFor("Recent");
	await app.type("id:search-field", "ferry");
	await app.waitFor("id:result-message-jarvis-4");
	// What has no time stands first: names, then a routine still to run.
	expect(shown(app)).toEqual(["room-r1", "routine-r8", "message-homelab-6", "routine-r7", "page-a1", "note-homelab-n1", "message-jarvis-9", "task-t1", "message-jarvis-4"]);
	const label = (key: string) => app.accessibility(`id:result-${key}`)?.label ?? "";
	expect(label("message-homelab-6")).toContain("Homelab to you, Your ferry is at nine.");
	expect(label("message-jarvis-9")).toContain("You to Jarvis, Which ferry is the first one?");
	expect(label("message-jarvis-4")).toContain("The ferry left.");
	expect(label("routine-r7")).toContain("Routine, Ferry check, Every day at 1:30 PM · Homelab");
	expect(label("routine-r8")).toContain("Jarvis · Before the ferry leaves");
	expect(label("task-t1")).toContain("Task, Timetables, Homelab · Every ferry from the harbor");
	// The match is marked in the line, or in the name that held it.
	expect(app.spanStyle("id:result-message-homelab-6 >> text:ferry").fontWeight).toBe(600);
	expect(app.spanStyle("id:result-page-a1 >> text:Ferry").fontWeight).toBe(600);
	// A bot by its name.
	await app.clear("id:search-field");
	await app.type("id:search-field", "homel");
	await app.waitFor("id:result-bot-homelab");
	a.close();
});

for (const [where, platform, kind] of [["a phone", "ios", "phone"], ["the Mac", "macos", "mac"]] as const)
	test(`each kind opens where it lives on ${where}, and Back leads to the results`, async () => {
		const a = bots(full, everything, kind);
		const app = await open("../App.tsx", { platform, height: 1400, ...(kind === "mac" && { width: 1180 }), modules: a.modules });
		await app.waitFor("Hello");
		if (kind === "phone") {
			await app.back();
			await app.press("id:open-search");
		} else await app.press("id:nav-search");
		await app.type("id:search-field", "ferry");
		for (const [key, page] of [["message-homelab-6", "id:search-match"], ["message-jarvis-9", "id:search-match"], ["routine-r7", "id:routine-r7"], ["task-t1", "id:task-detail"], ["note-homelab-n1", "id:note-reader"], ["page-a1", "id:artifact-page"], ["room-r1", "id:room"]] as const) {
			await app.waitFor(`id:result-${key}`);
			await app.press(`id:result-${key}`);
			await app.waitFor(page);
			if (kind === "phone") await app.back();
			else await app.press("label:Back");
			await app.waitFor(`id:result-${key}`);
			expect(app.value("id:search-field")).toBe("ferry");
		}
		await app.clear("id:search-field");
		await app.type("id:search-field", "homel");
		await app.waitFor("id:result-bot-homelab");
		await app.press("id:result-bot-homelab");
		await app.waitFor("id:composer");
		expect(app.accessibility("id:about-bot")?.label).toBe("About Homelab");
		if (kind === "phone") await app.back();
		else await app.press("label:Back");
		await app.waitFor("id:result-bot-homelab");
		a.close();
	});

test("a phone offers the bots of late until something is typed, and each letter narrows the results at once", async () => {
	const view = { ...full, bots: full.bots.map((b) => ({ ...b, at: b.id === "homelab" ? now : now - DAY })) };
	const a = bots(view, (botId, m) => (m.type === "search" && m.query !== "ferry" ? undefined : everything(botId, m)));
	const app = await open("../App.tsx", { height: 1400, modules: a.modules });
	await app.waitFor("Hello");
	await app.back();
	// Settings is under the list, at the left.
	expect(app.layout("id:open-settings")!.y > app.layout("id:bot-homelab")!.y).toBe(true);
	expect(app.layout("id:open-settings")!.x < 40).toBe(true);
	// Its icon alone, still named for screen readers, and round.
	expect(app.texts()).not.toContain("Settings");
	expect(app.accessibility("id:open-settings")?.label).toBe("Settings");
	const settings = app.layout("id:open-settings")!;
	expect(settings.width).toBe(settings.height);
	expect(settings.height >= 44).toBe(true);
	await app.press("id:open-search");
	await app.waitFor("Recent");
	expect(shown(app)).toEqual(["bot-homelab", "bot-jarvis"]);
	await app.type("id:search-field", "ferry");
	await app.waitFor("id:result-message-jarvis-4");
	expect(app.count("Recent")).toBe(0);
	// No bot answers the longer words: what was found and still holds them stays, and the rest is gone.
	await app.type("id:search-field", " is");
	await app.waitUntil(() => !shown(app).includes("task-t1"));
	expect(shown(app)).toEqual(["message-homelab-6", "message-jarvis-9"]);
	await app.clear("id:search-field");
	await app.waitFor("Recent");
	await app.press("id:result-bot-homelab");
	await app.waitFor("id:composer");
	await app.back();
	await app.waitFor("Recent");
	a.close();
});

test("on the Mac Search is the sidebar's first row, over the bots, and asking for it again takes the words", async () => {
	const a = bots(full, everything, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 900, modules: a.modules });
	await app.waitFor("id:bot-jarvis");
	expect(app.layout("id:nav-search")!.y < app.layout("id:bot-jarvis")!.y).toBe(true);
	const selected = (id: string) => app.accessibility(id)?.selected === true;
	await app.keyboard.press("mod+f");
	await app.waitFor("id:search-field");
	expect([selected("id:nav-search"), selected("id:bot-jarvis")]).toEqual([true, false]);
	for (const key of "ferry") await app.keyboard.press(key);
	await app.waitFor("id:result-task-t1");
	await app.press("id:result-task-t1");
	await app.waitFor("id:task-detail");
	// Back to the results, with the words there to be typed over.
	await app.keyboard.press("mod+f");
	await app.waitFor("id:result-task-t1");
	expect(app.value("id:search-field")).toBe("ferry");
	for (const key of "trip") await app.keyboard.press(key);
	await app.waitFor("id:result-note-homelab-n1");
	expect(app.value("id:search-field")).toBe("trip");
	a.close();
});

test("older results follow the ones that show, as far back as every Thread was looked through", async () => {
	const long = (from: number, count: number): Message[] => Array.from({ length: count }, (_, i) => ({ entryId: from - i, text: `ferry ${from - i}`, role: "user", at: now - (200 - (from - i)) * DAY }));
	const asked: unknown[] = [];
	const a = bots(twoBots, (botId, m) => {
		if (m.type === "notes") return [];
		if (m.type !== "search") return undefined;
		if (m.before !== undefined) asked.push([botId, m.before]);
		if (botId === "homelab") return [{ entryId: 3, text: "An old ferry", role: "assistant", at: now - 180 * DAY }];
		return m.before === undefined ? long(100, 30) : long(m.before - 1, 5);
	});
	const app = await open("../App.tsx", { height: 4000, modules: a.modules });
	await app.back();
	await app.press("id:open-search");
	await app.type("id:search-field", "ferry");
	await app.waitFor("id:search-older");
	const first = shown(app);
	expect(first.length).toBe(30);
	// Homelab's is from before what Jarvis's Thread was looked through for.
	expect(app.count("id:result-message-homelab-3")).toBe(0);
	await app.press("id:search-older");
	await app.waitFor("id:result-message-homelab-3");
	expect(asked).toEqual([["jarvis", 71]]);
	const all = shown(app);
	expect(all.slice(0, 30)).toEqual(first);
	expect(all.slice(30)).toEqual([...[70, 69, 68, 67, 66].map((n) => `message-jarvis-${n}`), "message-homelab-3"]);
	expect(app.count("id:search-older")).toBe(0);
	a.close();
});

test("an answer to earlier words is dropped, a slow bot doesn't hold the others up, and its results wait to be asked for", async () => {
	const a = bots(twoBots, (botId, m) => (m.type === "notes" ? [] : m.type === "search" && botId === "jarvis" ? [{ entryId: 1, text: `On ${m.query}`, role: "user", at: now - DAY }] : undefined));
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.back();
	await app.press("id:open-search");
	const homelabs = (query: string) => (a.sent.map((m) => JSON.parse(m) as { botId?: string; requestId: string; command?: Asked }).find((m) => m.botId === "homelab" && m.command?.type === "search" && m.command.query === query));
	const answers = (query: string) => a.push({ type: "reply", requestId: homelabs(query)!.requestId, ok: true, result: [{ entryId: 2, text: `Homelab on ${query}`, role: "assistant", at: now }] });
	await app.type("id:search-field", "tea");
	await app.waitUntil(() => homelabs("tea") !== undefined);
	await app.clear("id:search-field");
	await app.type("id:search-field", "oats");
	await app.waitUntil(() => homelabs("oats") !== undefined);
	answers("tea");
	await app.waitFor("Still searching: Homelab");
	expect(shown(app)).toEqual(["message-jarvis-1"]);
	expect(app.count("text:/on tea/")).toBe(0);
	answers("oats");
	await app.waitFor("id:search-late");
	expect(shown(app)).toEqual(["message-jarvis-1"]);
	await app.press("id:search-late");
	await app.waitFor("id:result-message-homelab-2");
	expect(shown(app)).toEqual(["message-homelab-2", "message-jarvis-1"]);
	a.close();
});

test("a server that doesn't say when a match was said keeps each Thread's order, and nothing found says so", async () => {
	const view = { ...state, bots: [{ ...state.bots[0], at: now }] };
	const a = bots(view, (_, m) => (m.type === "notes" ? [] : m.type === "search" ? (m.query === "ferry" ? [{ entryId: 9, text: "ferry two", role: "user" }, { entryId: 4, text: "ferry one", role: "assistant" }] : []) : undefined));
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.back();
	await app.press("id:open-search");
	await app.type("id:search-field", "ferry");
	await app.waitFor("id:result-message-jarvis-4");
	expect(shown(app)).toEqual(["message-jarvis-9", "message-jarvis-4"]);
	expect(app.accessibility("id:result-message-jarvis-9")?.label).toBe("You to Jarvis, ferry two");
	await app.type("id:search-field", "boat");
	await app.waitFor("No matches");
	await app.press("id:close-search");
	await app.waitFor("id:bots-page");
	a.close();
});

test("a row's line starts a little before the match", () => {
	expect(around("The ferry is late", "ferry")).toBe("The ferry is late");
	expect(around("I looked at every timetable there is and the ferry is late", "FERRY")).toBe("…there is and the ferry is late");
	expect(around("我查了一下所有的时刻表然后发现明天的渡轮取消了", "渡轮")).toBe("…时刻表然后发现明天的渡轮取消了");
	expect(around("nothing", "ferry")).toBe("nothing");
});
