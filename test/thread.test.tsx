// The Thread: its messages, cards and composer.
import { expect, open, test } from "nsh/test";
import { plainExcerpt, plainStart } from "../src/format";
import { agent, state } from "./agent";

test("with a key, the Thread shows its rows and the composer sends", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		state,
		{
			type: "thread",
			items: [
				{ kind: "user", id: "u1", text: "Hello there", source: "typed" },
				{ kind: "answer", id: "a1", steps: [{ id: "s1", kind: "tool", label: "Checking the weather", icon: "cloud-sun", status: "done" }], text: "It's sunny." },
			],
			hasEarlier: false,
		},
		{ type: "live", live: null, busy: false, failure: null },
	]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Hello there");
	await app.waitFor("It's sunny.");
	await app.waitFor("1 step");
	await app.type("id:composer-input", "What's next?");
	await app.press("id:send");
	expect(a.sent.some((m) => m.includes('"type":"submit"') && m.includes("What's next?"))).toBe(true);
});

test("an approval waiting on the user floats above the composer", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, approvals: [{ id: "p1", botId: "jarvis", tool: "remember", title: "Add to the Persona", detail: "Use metric units.", admin: true, canAlways: false, origin: "user", until: Date.now() + 1000, createdAt: Date.now() }] },
		{ type: "thread", items: [{ kind: "card", id: "c1", card: { type: "approval", approvalId: "p1" } }], hasEarlier: false },
		{ type: "live", live: null, busy: true, failure: null },
	]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Confirm a change");
	await app.press("id:approval-deny");
	expect(a.sent.some((m) => m.includes('"type":"approval"') && m.includes('"allow":false'))).toBe(true);
});

test("a rule suggested for the Persona is added only after authentication, and then shows it was answered", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, proposals: { d1: "open" } },
		{ type: "thread", items: [{ kind: "card", id: "c1", card: { type: "persona-suggested", proposalId: "d1", text: "Use metric units." } }], hasEarlier: false },
		{ type: "live", live: null, busy: false, failure: null },
	], (m) => (m.type === "proposal" ? null : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Use metric units.");
	await app.press("id:suggestion-add");
	expect(a.sent.some((m) => m.includes('"type":"proposal"') && m.includes('"accept":true') && m.includes('"authenticated":true'))).toBe(true);
	a.push({ ...state, proposals: { d1: "added" } });
	await app.waitFor("Answered");
	await app.waitFor("id:suggestion-add", { state: "gone" });
	a.close();
});

const longThread = (count: number) =>
	Array.from({ length: count }, (_, i) => ({ kind: "answer", id: `a${i}`, steps: [], text: `Answer number ${i}` }));

test("the Thread waits for the agent: no greeting before it is known to be empty, and no card before what it draws from", async () => {
	const task = { id: "t1", botId: "jarvis", role: "worker", title: "Compare the ferries", brief: "", status: "done", tier: "fast", reports: [{ status: "done", summary: "Two sail on Friday.", at: 1 }], createdAt: 1, updatedAt: 1 };
	const items = [{ kind: "user", id: "u1", text: "Compare the ferries for me", source: "typed" }, { kind: "card", id: "c2", card: { type: "task", taskId: "t1" } }];
	for (const [thread, shows] of [[items, "Two sail on Friday."], [[], "text:/^Ask anything/"]] as const) {
		const a = agent({ deepseek: true }, [], () => undefined);
		const app = await open("../App.tsx", { modules: a.modules });
		await app.waitFor("id:composer");
		expect(app.count("id:empty-thread")).toBe(0);
		// The host sends each bot's Thread before the state its cards draw from.
		a.push({ type: "ready" });
		a.push({ type: "thread", items: thread, hasEarlier: false });
		await app.wait(120);
		expect(app.count("Compare the ferries for me")).toBe(0);
		expect(app.count("id:empty-thread")).toBe(0);
		a.push({ ...state, tasks: [task] });
		await app.waitFor(shows);
		expect(app.count("id:empty-thread")).toBe(thread.length ? 0 : 1);
		// The only bot, and new to you: with things to try.
		expect(app.count("What's the weather this weekend?")).toBe(thread.length ? 0 : 1);
		a.close();
	}
});

test("the Thread follows its end while you are there, and stays put once you scroll up", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: longThread(40), hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	/** Whether the reader sees all of it: a row below the fold is on screen, but clipped. */
	const inView = (text: string) => app.waitUntil(() => app.layout(`text:${text}`)?.clipped === false);
	await inView("Answer number 39");
	a.push({ type: "thread", items: longThread(44), hasEarlier: false });
	await inView("Answer number 43");
	const live = (text: string) => ({ type: "live", live: { id: "r1", label: "Writing", startedAt: Date.now(), steps: [], text }, busy: true, failure: null });
	a.push(live("First line"));
	await app.waitFor("First line");
	const long = Array.from({ length: 60 }, (_, i) => `Paragraph ${i}`).join("\n\n");
	a.push(live(`${long}\n\nThe newest line`));
	await inView("The newest line");
	await app.waitFor("id:jump-latest", { state: "gone" });
	// Scrolled up, new rows never move what you are reading.
	await app.scroll("id:thread", -900);
	await app.waitFor("id:jump-latest");
	const reading = app.texts().find((t) => t.startsWith("Paragraph "))!;
	const before = app.layout(`text:${reading}`)!;
	a.push(live("The answer, shorter now"));
	a.push(live(`${long}\n\nAnd more after it`));
	await app.waitUntil(() => app.texts().length > 0);
	expect(app.layout(`text:${reading}`)).toEqual(before);
	await app.press("id:jump-latest");
	await app.waitFor("id:jump-latest", { state: "gone" });
	a.close();
});

test("the thinking box has one height, however much the model thinks", async () => {
	const thinking = (text: string, steps: object[] = []) => ({ type: "live", live: { id: "r1", label: "Thinking", startedAt: Date.now(), steps, thinking: text }, busy: true, failure: null });
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		state,
		{ type: "thread", items: [{ kind: "user", id: "u1", text: "Plan a trip", source: "typed" }], hasEarlier: false },
		thinking("Good"),
	], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("id:live-thinking");
	const box = app.layout("id:live-thinking")!;
	const words = app.layout("text:Good")!;
	// The first word is on the bottom line.
	expect(words.y - box.y > box.height / 2).toBe(true);
	const long = "Comparing ferries. ".repeat(60).trim();
	a.push(thinking(long));
	await app.waitFor(long);
	expect(app.layout("id:live-thinking")).toEqual(box);
	// A finished thought is a row of its name only: the box has its words.
	a.push(thinking("Good again", [{ id: "s1", kind: "thinking", label: "Thought process", icon: "sparkles", status: "done", detail: "Ferries leave at noon." }]));
	await app.waitFor("Good again");
	await app.waitFor("Thought process");
	expect(app.texts().includes("Ferries leave at noon.")).toBe(false);
	expect(app.layout("id:live-thinking")!.height).toBe(box.height);
	a.close();
});

test("your message stays where it is when a short answer starts, and when it lands", async () => {
	const user = { kind: "user", id: "u99", text: "Is it far?", source: "typed" };
	const live = (more: object) => ({ type: "live", live: { id: "r1", label: "Thinking", startedAt: Date.now(), steps: [], ...more }, busy: true, failure: null });
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [...longThread(40), user], hasEarlier: false }, live({ thinking: "Good" })], () => undefined);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitUntil(() => app.layout("id:live-thinking")?.clipped === false);
	const at = () => app.layout("text:Is it far?")!.y;
	// Past the Thread's opening, when its end is followed at once.
	await new Promise((r) => setTimeout(r, 1200));
	const before = at();
	a.push(live({ text: "No." }));
	await app.waitFor("No.");
	await new Promise((r) => setTimeout(r, 600));
	expect(at()).toBe(before);
	const answer = { kind: "answer", id: "a99", steps: [{ id: "s1", kind: "thinking", label: "Thought process", icon: "sparkles", status: "done", detail: "Good" }], text: "No." };
	a.push({ type: "thread", items: [...longThread(40), user, answer], hasEarlier: false });
	a.push({ type: "live", live: null, busy: false, failure: null });
	await app.waitFor("id:live-progress", { state: "gone" });
	await new Promise((r) => setTimeout(r, 600));
	expect(at()).toBe(before);
	a.close();
});

test("a preview's plain words keep code, arithmetic and links as they read", () => {
	const cases: [string, string][] = [
		["**Bold** and *it* and _this_ and ***both***.", "Bold and it and this and both."],
		["Call `__init__` with `a | b` or snake_case_name", "Call __init__ with a | b or snake_case_name"],
		["Compute 2*x + 3*y, then a * b * c", "Compute 2*x + 3*y, then a * b * c"],
		["Run x || y, or cat a | grep b", "Run x || y, or cat a | grep b"],
		["| A | B |\n| - | :-: |\n| 1 | 2 |", "A · B 1 · 2"],
		["See [Python](https://en.wikipedia.org/wiki/Python_(lang)) now", "See Python now"],
		["## Title\n\n> > Quoted\n\n---\n\n- one\n2. two", "Title Quoted one two"],
		["```sh\ncat a | grep b\n```", "cat a | grep b"],
	];
	for (const [markdown, plain] of cases) expect(plainStart(markdown)).toBe(plain);
});

test("a found piece of an answer reads as plain words where it cuts the markup in two", () => {
	expect(plainExcerpt("…** — roasted within six weeks.\n- **Filtered water** — coffee is 98% water, **so i")).toBe("… — roasted within six weeks. Filtered water — coffee is 98% water, so i");
	expect(plainExcerpt("…use `2*x + 3*y` for the ra")).toBe("…use 2*x + 3*y for the ra");
});

test("a reminder for one time says Done once it came, and Removed once it was undone", async () => {
	const card = (id: string, routineId: string, name: string) => ({ kind: "card", id, card: { type: "routine-created", routineId, name, schedule: "Today at 6 PM", draft: false } });
	const items = [card("c1", "r1", "Stretch"), { kind: "card", id: "c2", card: { type: "reminder", routineId: "r1", text: "Time to stretch", at: 1 } }, card("c3", "r2", "Call Mum")];
	const a = agent({ deepseek: true }, [state, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.waitFor("Time to stretch");
	expect(app.texts().filter((text) => text === "Done" || text === "Removed")).toEqual(["Done", "Removed"]);
	a.close();
});

test("a card doesn't say when it came, and a routine's says when it runs only until it has", async () => {
	const at = new Date(2026, 0, 5, 19, 24).getTime();
	const made = (id: string, routineId: string, name: string, schedule: string) => ({ kind: "card", id, card: { type: "routine-created", routineId, name, schedule, draft: false } });
	const items = [
		made("c1", "r1", "Multiply once", "Mon, Jan 5, 7:36 PM"),
		{ kind: "card", id: "c2", card: { type: "routine-result", routineId: "r1", name: "Multiply once", text: "It is 399.", at }, at },
		{ kind: "card", id: "c3", card: { type: "reminder", routineId: "r9", text: "Time to stretch", at }, at },
		made("c4", "r2", "Later today", "Mon, Jan 5, 9:15 PM"),
		made("c5", "r3", "Briefing", "Every day at 8 AM"),
	];
	const routine = (id: string, name: string, kind: string) => ({ id, botId: "jarvis", name, schedule: "", status: "enabled", action: { kind: "run", instruction: "x" }, delivery: "always", runs: 0, trigger: { kind } });
	const a = agent({ deepseek: true }, [{ ...state, routines: [routine("r2", "Later today", "at"), routine("r3", "Briefing", "cron")] }, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 1600, modules: a.modules });
	await app.waitFor("Time to stretch");
	await app.waitFor("Every day at 8 AM");
	await app.waitFor("Mon, Jan 5, 9:15 PM");
	expect(app.texts().filter((text) => /7:(24|36)/.test(text))).toEqual([]);
	expect(app.count("id:routine-schedule")).toBe(2);
	a.close();
});

test("the phone's title is the bot's avatar and name alone", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: timed, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { platform: "ios", modules: a.modules });
	await app.waitFor("id:about-bot");
	const find = (node: { testID?: string | null; children: unknown[] }): { children: unknown[] } | undefined => (node.testID === "about-bot" ? node : (node.children as (typeof node)[]).map(find).find((n) => n !== undefined));
	expect([app.layoutTree()].flat().map((n) => find(n as never)).find((n) => n)?.children.length).toBe(2);
	a.close();
});

test("Load Earlier puts the messages before the live window above it, once each, and goes when there are no more", async () => {
	const live = [{ kind: "user", id: "u50", text: "Latest question", source: "typed" }, { kind: "answer", id: "a50", steps: [], text: "Latest answer", entry: 51 }];
	const asked: number[] = [];
	const older = (around: number) => (around >= 40 ? [{ kind: "user", id: "u40", text: "Older question", source: "typed" }, { kind: "answer", id: "a40", steps: [], text: "Older answer", entry: 41 }, live[0]] : []);
	const a = agent({ deepseek: true }, [state, { type: "thread", items: live, hasEarlier: true }, { type: "live", live: null, busy: false, failure: null }], (m) => {
		if (m.type !== "thread-history") return undefined;
		asked.push(Number(m.around));
		return older(Number(m.around));
	});
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.press("id:load-earlier");
	await app.waitFor("Older answer");
	expect(asked).toEqual([49]);
	expect(app.texts().filter((text) => text === "Latest question").length).toBe(1);
	await app.press("id:load-earlier");
	await app.waitFor("id:load-earlier", { state: "gone" });
	await app.waitFor("Older question");
	a.close();
});

test("a search result opens its message on a page of its own, marked", async () => {
	const history = [{ kind: "user", id: "u7", text: "When is Lisbon warm?", source: "typed" }, { kind: "answer", id: "a7", steps: [], text: "Lisbon is warm in March.", entry: 8 }];
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "search" ? [{ entryId: 8, text: "Lisbon is warm in March.", role: "assistant" }, { entryId: 7, text: "When is Lisbon warm?", role: "user" }] : m.type === "thread-history" ? history : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.press("id:nav-search");
	await app.type("label:Search this Thread", "lisbon");
	for (const [entry, words] of [[8, "Lisbon is warm in March."], [7, "When is Lisbon warm?"]] as const) {
		await app.waitFor(`id:result-${entry}`);
		await app.press(`id:result-${entry}`);
		await app.waitFor("id:search-match >> text:Match");
		expect(app.count(`id:search-match >> ${words}`)).toBe(1);
		await app.press("Back");
		await app.waitFor("id:result-8");
	}
	a.close();
});

/** A local time `days` ago. */
const at = (days: number, hour: number, minute: number) => {
	const d = new Date();
	d.setDate(d.getDate() - days);
	return d.setHours(hour, minute, 0, 0);
};
const timed = [
	{ kind: "user", id: "u1", text: "First", source: "typed", at: at(2, 9, 0) },
	{ kind: "answer", id: "a1", steps: [], text: "Answer one", at: at(2, 9, 1) },
	{ kind: "user", id: "u2", text: "Soon after", source: "typed", at: at(2, 9, 20) },
	{ kind: "user", id: "u3", text: "After a pause", source: "typed", at: at(2, 10, 20) },
	// A card came just before your first message of the next day.
	{ kind: "card", id: "c4", card: { type: "reminder", routineId: "r1", text: "Stretch", at: at(1, 19, 40) }, at: at(1, 19, 40) },
	{ kind: "user", id: "u5", text: "Next day", source: "typed", at: at(1, 19, 47) },
	{ kind: "answer", id: "a5", steps: [], text: "Answer two", at: at(1, 19, 48) },
	{ kind: "user", id: "u6", text: "No time known", source: "typed" },
];

test("the time shows above a message that starts a day or follows a pause, not above every one", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: timed, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { platform: "ios", width: 393, height: 1400, modules: a.modules });
	await app.waitFor("Next day");
	expect(app.count("id:time-above")).toBe(3);
	await app.waitFor("text:/^Yesterday, 7:47/");
	a.close();
});

test("on a phone, each row's time waits past the screen's edge, and a swipe for it scrolls and presses nothing", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: timed, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { platform: "ios", width: 393, height: 1400, modules: a.modules });
	await app.waitFor("Next day");
	// Layout leaves out transforms: where the swipe brings them shows only on a real platform.
	const waiting = () => {
		const box = app.layout("id:time-u5")!;
		return box.x >= 393 - 16 && box.x + box.width <= 393 + 76;
	};
	expect(waiting()).toBe(true);
	expect(app.count("id:time-a5")).toBe(1);
	expect(app.count("id:time-c4")).toBe(1);
	expect(app.count("id:time-u6")).toBe(0);
	const row = app.layout("text:Next day");
	await app.drag("id:thread-times", { x: -200, y: 0 });
	expect(app.layout("text:Next day")).toEqual(row);
	expect(app.count("id:thread")).toBe(1);
	a.close();
});

test("on the Mac, times show above messages and no swipe moves the rows", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: timed, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 1400, modules: a.modules });
	await app.waitFor("Next day");
	expect(app.count("id:time-above")).toBe(3);
	expect(app.count("id:time-u5")).toBe(0);
	a.close();
});
