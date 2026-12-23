// A bot's details beside its Thread on the Mac, and what isn't saved there yet.
import { expect, open, test } from "nsh/test";
import { agent, twoBots } from "./agent";

/** The Mac's window at a width with room for a bot's details beside its Thread, and an agent with two bots. */
const besideThread = async (width = 1180) => {
	let bots: Record<string, unknown>[] = twoBots.bots.map((b) => ({ ...b, at: 1 }));
	let facts = 1;
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...twoBots, bots }, ...bots.map((b) => ({ type: "thread", botId: b.id, items: [{ kind: "answer", id: `a-${b.id}`, steps: [], text: `${b.name} here.` }], hasEarlier: false }))], (m) => {
		if (m.type === "memory") return { facts: Array.from({ length: facts }, (_, i) => ({ id: `f${i}`, tag: "aging", date: "2026-12-01", text: `Fact ${i}` })), directions: "", revision: "1" };
		if (m.type !== "bot-save") return undefined;
		const { op, botId, type, requestId, ...change } = m as Record<string, unknown>;
		bots = op === "remove" ? bots.filter((b) => b.id !== botId) : bots.map((b) => (b.id === botId ? { ...b, ...change } : b));
		a.push({ ...twoBots, bots });
		return op === "remove" ? { name: "Homelab", folder: "Homelab", where: "trash" } : {};
	}, "mac");
	const app = await open("../App.tsx", { platform: "macos", width, height: 1600, modules: a.modules });
	const remembers = () => {
		facts++;
		bots = bots.map((b) => ({ ...b, at: 2 }));
		a.push({ ...twoBots, bots });
	};
	return { a, app, remembers };
};

const expandedTitle = (app: Awaited<ReturnType<typeof open>>) => app.accessibility("id:about-bot")?.expanded;

test("on the Mac a bot's details open beside its Thread, which goes on working", async () => {
	const { a, app, remembers } = await besideThread();
	const full = app.layout("id:thread")!.width;
	expect(expandedTitle(app)).toBe(false);
	await app.press("id:about-bot");
	await app.waitFor("id:bot-details");
	expect(expandedTitle(app)).toBe(true);
	await app.waitUntil(() => app.layout("id:thread")!.width === full - 320);
	const panel = app.layout("id:bot-details")!;
	expect([panel.x + panel.width, panel.y]).toEqual([1180, 0]);
	// Its Thread is right there: nothing to go to, and nothing lost of it.
	await app.waitFor("id:bot-message", { state: "gone" });
	await app.waitFor("Jarvis here.");
	await app.type("id:composer-input", "Remember the ferry");
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes("Remember the ferry") && m.includes('"botId":"jarvis"')));
	const attends = () => a.sent.map((m) => JSON.parse(m) as { type: string; botId?: string }).filter((m) => m.type === "attend").at(-1);
	expect(attends()?.botId).toBe("jarvis");
	// What it remembered meanwhile shows.
	await app.waitFor("1 fact");
	remembers();
	await app.waitFor("2 facts");
	// Memory opens inside the panel, with Back.
	await app.press("id:bot-memory");
	await app.waitFor("Fact 1");
	await app.waitFor("Jarvis here.");
	await app.press("Back");
	await app.waitFor("id:bot-details");
	// The title closes it, and so does its own button.
	await app.press("id:about-bot");
	await app.waitFor("id:bot-details", { state: "gone" });
	await app.waitUntil(() => app.layout("id:thread")!.width === full);
	await app.press("id:about-bot");
	await app.press("id:close-panel");
	await app.waitFor("id:bot-details", { state: "gone" });
	a.close();
});

test("the details are the shown bot's: they follow it, wait while a place shows, and go with a bot that is removed", async () => {
	const { a, app } = await besideThread();
	const about = () => app.accessibility("id:about-bot")?.label;
	// About, for a bot not shown, turns to it.
	await app.rightClick("id:bot-homelab");
	await app.press("id:menu-about");
	await app.waitFor("id:bot-details");
	await app.waitFor("Homelab here.");
	expect(about()).toBe("About Homelab");
	await app.press("id:bot-directions");
	await app.waitFor("id:details-directions");
	// Another bot's start at its own page, never at this one's Directions.
	await app.press("id:bot-jarvis");
	await app.waitFor("id:details-directions", { state: "gone" });
	await app.waitFor("id:bot-replace");
	await app.press("id:nav-board");
	await app.waitFor("id:bot-details", { state: "gone" });
	await app.press("id:bot-homelab");
	await app.waitFor("id:bot-details");
	app.onDialog(() => "Remove Bot");
	await app.press("id:remove-bot");
	await app.waitFor("Homelab was removed");
	// The primary bot's Thread and details take their place.
	await app.waitFor("Jarvis here.");
	await app.waitFor("id:remove-bot", { state: "gone" });
	await app.waitFor("id:bot-details");
	a.close();
});

test("closing the details from the keyboard puts the focus back on the title that opened them", async () => {
	const { a, app } = await besideThread();
	await app.press("id:about-bot");
	// From the field back over Replace and Edit to Close.
	await app.type("id:bot-persona", "B");
	for (const key of ["shift+tab", "shift+tab", "shift+tab", "enter"]) await app.keyboard.press(key);
	await app.waitFor("id:bot-details", { state: "gone" });
	await app.keyboard.press("enter");
	await app.waitFor("id:bot-details");
	a.close();
});

test("a page opened in the details from the keyboard has the focus on Back, and the one returned to on Close", async () => {
	const { a, app } = await besideThread();
	await app.press("id:about-bot");
	// From the field on past Save and Cancel to Directions.
	await app.type("id:bot-persona", "B");
	for (const key of ["tab", "tab", "tab", "enter"]) await app.keyboard.press(key);
	await app.waitFor("id:details-directions");
	await app.keyboard.press("enter");
	await app.waitFor("id:bot-details");
	await app.keyboard.press("enter");
	await app.waitFor("id:bot-details", { state: "gone" });
	a.close();
});

test("a Persona or Directions not saved yet stays with its bot, until it is canceled", async () => {
	const { a, app } = await besideThread();
	await app.press("id:about-bot");
	await app.type("id:bot-persona", "Be dry.");
	await app.press("id:bot-directions");
	await app.type("id:directions-text", "- Metric");
	await app.press("id:bot-homelab");
	await app.waitFor("id:remove-bot");
	expect(app.value("id:bot-persona")).toBe("");
	await app.press("id:bot-directions");
	await app.waitFor("id:directions-text");
	expect(app.value("id:directions-text")).toBe("");
	await app.press("id:bot-jarvis");
	await app.waitFor("id:bot-persona-save");
	expect(app.value("id:bot-persona")).toBe("Be dry.");
	await app.press("id:bot-persona-cancel");
	await app.waitFor("id:bot-persona-save", { state: "gone" });
	expect(app.value("id:bot-persona")).toBe("");
	await app.press("id:bot-directions");
	await app.waitUntil(() => app.value("id:directions-text") === "- Metric");
	await app.press("id:directions-cancel");
	expect(app.value("id:directions-text")).toBe("");
	expect(a.sent.some((m) => m.includes("Be dry.") || m.includes("- Metric"))).toBe(false);
	a.close();
});

test("with no room beside the Thread a bot's details are a page above it, and open ones make way", async () => {
	const { a, app } = await besideThread();
	await app.press("id:about-bot");
	await app.waitFor("id:bot-details");
	// One point short of room for both.
	await app.setViewport(959, 800);
	await app.waitFor("id:bot-details", { state: "gone" });
	await app.waitFor("Jarvis here.");
	await app.press("id:about-bot");
	await app.waitFor("id:bot-page");
	await app.back();
	await app.waitFor("id:bot-page", { state: "gone" });
	await app.setViewport(960, 800);
	await app.waitFor("id:bot-details");
	expect(app.layout("id:thread")!.width).toBe(400);
	a.close();
});
