// A bot's Library: its pages, its notes and the links said in its Thread, and their stars.
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

const DAY = 86_400_000;
const page = (id: string, botId: string, title: string, more: Record<string, unknown> = {}) => ({ id, botId, title, icon: "list", status: "active", rev: 1, updatedAt: Date.now() - DAY, summary: "", model: {}, views: {}, history: [], ...more });
const NOTE = { id: "n1", title: "Ferry plan", tags: ["travel"], mtime: Date.now() - 10 * DAY, excerpt: "Friday, two of us.", version: "1" };
const LINKS = [
	{ url: "https://www.ferries.example/times?day=friday", title: "Ferry times", at: Date.now() - 2 * DAY, entry: 7, mine: false },
	{ url: "https://harbor.example/map", at: Date.now() - 60 * DAY, entry: 3, mine: true },
];

/** An agent whose Jarvis has two pages, a note and two links; Homelab has none of them. */
const library = (kind = "phone", answers: { links?: unknown[]; starred?: string[] } = {}) => {
	const shown = { ...twoBots, artifacts: [page("a1", "jarvis", "Packing list"), page("a2", "jarvis", "Old list", { status: "archived" })] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, shown, { type: "thread", items: [{ kind: "answer", id: "a1", steps: [], text: "Jarvis here." }], hasEarlier: false }], (m) => {
		const asked = a.sent.map((text) => JSON.parse(text) as { botId?: string; command?: { type: string } }).findLast((x) => x.command?.type === m.type);
		const own = asked?.botId === "jarvis";
		if (m.type === "notes") return own ? [NOTE] : [];
		if (m.type === "library") return own ? { links: answers.links ?? LINKS, starred: answers.starred ?? [] } : { links: [], starred: [] };
		if (m.type === "library-star") return null;
		if (m.type === "thread-history") return [{ kind: "answer", id: "a7", entry: 7, steps: [], text: "See [Ferry times](https://www.ferries.example/times?day=friday)." }];
		return undefined;
	}, kind);
	return a;
};
const toLibrary = async (a: ReturnType<typeof agent>) => {
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.press("id:about-bot");
	await app.press("id:place-library");
	await app.waitFor("id:library");
	return app;
};

test("the Library has a bot's pages, notes and links by when, and shows one kind at a time", async () => {
	const a = library();
	const app = await toLibrary(a);
	await app.waitFor("Ferry times");
	const top = (text: string) => app.layout(text)!.y;
	// This week, this month, earlier. An archived page stays on the Board.
	expect(top("This Week") < top("Packing list") && top("Packing list") < top("Ferry times") && top("Ferry times") < top("This Month")).toBe(true);
	expect(top("This Month") < top("Ferry plan") && top("Ferry plan") < top("Earlier") && top("Earlier") < top("harbor.example/map")).toBe(true);
	expect(app.count("Old list")).toBe(0);
	await app.press("id:library-kind-link");
	await app.waitFor("Packing list", { state: "gone" });
	expect(app.count("Ferry plan")).toBe(0);
	await app.waitFor("text:/^ferries\\.example · /");
	await app.press("id:library-kind-all");
	await app.type("id:library-search", "friday");
	// A note by its words, a link by its address.
	await app.waitFor("Packing list", { state: "gone" });
	expect([app.count("Ferry plan"), app.count("Ferry times")]).toEqual([1, 1]);
	a.close();
});

test("a star is kept by the agent, lists what has one, and goes back when it isn't saved", async () => {
	const a = library("phone", { starred: ["note:n1"] });
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const send = native["Agent.send"] as (message: string) => void;
	let refuses = false;
	native["Agent.send"] = (message: string) => {
		const m = JSON.parse(message) as { requestId?: string; command?: { type: string } };
		if (refuses && m.command?.type === "library-star") return a.push({ type: "reply", requestId: m.requestId, ok: false, error: "No" });
		return send(message);
	};
	const app = await toLibrary(a);
	await app.waitFor("label:Remove the star from Ferry plan");
	await app.press("label:Star Ferry times");
	await app.waitFor("label:Remove the star from Ferry times");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"library-star"') && m.includes('"botId":"jarvis"') && m.includes('"item":"link:https://www.ferries.example/times?day=friday","on":true')));
	await app.press("id:library-kind-starred");
	await app.waitFor("Packing list", { state: "gone" });
	expect([app.count("Ferry plan"), app.count("Ferry times")]).toEqual([1, 1]);
	await app.press("label:Remove the star from Ferry plan");
	await app.waitFor("Ferry plan", { state: "gone" });
	// Refused, as by a Mac that doesn't know stars yet: the mark goes back.
	refuses = true;
	await app.press("label:Remove the star from Ferry times");
	await app.waitFor("The star wasn't saved");
	await app.waitFor("label:Remove the star from Ferry times");
	a.close();
});

test("a link opens outside the app, and a page and a note open here", async () => {
	const a = library();
	const app = await toLibrary(a);
	await app.press("Ferry times");
	await app.waitUntil(() => app.openedUrls().length === 1);
	expect(app.openedUrls()).toEqual(["https://www.ferries.example/times?day=friday"]);
	await app.press("Packing list");
	await app.waitFor("id:artifact-page");
	await app.back();
	await app.press("Ferry plan");
	await app.waitFor("id:note-page");
	a.close();
});

test("on the Mac the Library is in the sidebar, turns to another bot's, and leads from a link to where it was said", async () => {
	const a = library("mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-library");
	await app.waitFor("Ferry times");
	await app.rightClick("Ferry times");
	await app.press("id:menu-thread");
	await app.waitFor("id:search-match");
	await app.press("label:Back");
	await app.press("id:switch-bot");
	await app.press("id:switch-homelab");
	await app.waitFor("Nothing here yet");
	expect(app.count("Ferry times")).toBe(0);
	a.close();
});

test("links that can't be loaded leave the pages and notes in the list, and can be tried again", async () => {
	const a = library();
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const send = native["Agent.send"] as (message: string) => void;
	let down = true;
	native["Agent.send"] = (message: string) => {
		const m = JSON.parse(message) as { requestId?: string; command?: { type: string } };
		if (down && m.command?.type === "library") return a.push({ type: "reply", requestId: m.requestId, ok: false, error: { key: "error.linksUnavailable" } });
		return send(message);
	};
	const app = await toLibrary(a);
	await app.waitFor("Couldn't load the links");
	await app.waitFor("The links in this Thread can't be read right now.");
	expect([app.count("Packing list"), app.count("Ferry plan")]).toEqual([1, 1]);
	down = false;
	await app.press("id:library-retry");
	await app.waitFor("Ferry times");
	expect(app.count("Couldn't load the links")).toBe(0);
	a.close();
});

test("a Mac that went away while its Library loads leaves no spinner, and the Library loads once it is back", async () => {
	const a = library();
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	let reach = "connecting";
	let answers = false;
	let asked = 0;
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach, lastSeen: 1, joining: null });
	native["Agent.hubConnect"] = () => {
		if (reach !== "connecting") return;
		reach = "connected";
		fromHub({ ...state, bots: [{ ...state.bots[0], id: "mini", name: "Mini" }] });
		fromHub({ type: "thread", botId: "mini", items: [], hasEarlier: false });
	};
	native["Agent.hubSend"] = (text: string) => {
		const m = JSON.parse(text) as { requestId?: string; command?: { type: string } };
		if (m.command?.type === "library") asked += 1;
		if (answers && m.requestId) fromHub({ type: "reply", client: "device:d1", requestId: m.requestId, ok: true, result: m.command?.type === "library" ? { links: LINKS, starred: [] } : [] });
	};
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.waitFor("Jarvis here.");
	await app.back();
	await app.press("id:hub-bot-mini");
	await app.press("id:about-bot");
	await app.press("id:place-library");
	await app.waitUntil(() => asked === 1);
	expect(app.count("id:library-missing")).toBe(0);
	// The tunnel ended: what waited says so at once, not when the link is next looked at.
	reach = "unreachable";
	a.push({ type: "hub-gone" });
	await app.waitFor("id:library-missing", { timeout: 1000 });
	await app.waitFor("text:Studio can't be reached.");
	answers = true;
	reach = "connecting";
	await app.waitFor("Ferry times", { timeout: 10000 });
	expect(app.count("id:library-missing")).toBe(0);
	a.close();
});
