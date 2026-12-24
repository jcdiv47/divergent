// The Thread: its messages, cards and composer.
import { expect, open, test } from "nsh/test";
import { plainExcerpt, plainStart } from "../src/format";
import { agent, state } from "./agent";

test("without a model key, the Thread offers Set Up Jarvis", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Set Up Jarvis");
	await app.waitFor("Start Jarvis");
	await app.press("Start Jarvis");
	await app.waitFor("Paste your API key to start.");
});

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
		{ ...state, approvals: [{ id: "p1", botId: "jarvis", tool: "remember", title: "Save a standing direction", detail: "Use metric units.", admin: true, canAlways: false, origin: "user", until: Date.now() + 1000, createdAt: Date.now() }] },
		{ type: "thread", items: [{ kind: "card", id: "c1", card: { type: "approval", approvalId: "p1" } }], hasEarlier: false },
		{ type: "live", live: null, busy: true, failure: null },
	]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Confirm a change");
	await app.press("id:approval-deny");
	expect(a.sent.some((m) => m.includes('"type":"approval"') && m.includes('"allow":false'))).toBe(true);
});

test("a suggested Direction is added only after authentication, and then shows it was answered", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, proposals: { d1: "open" } },
		{ type: "thread", items: [{ kind: "card", id: "c1", card: { type: "direction-suggested", proposalId: "d1", text: "Use metric units." } }], hasEarlier: false },
		{ type: "live", live: null, busy: false, failure: null },
	], (m) => (m.type === "proposal" ? null : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Use metric units.");
	await app.press("id:direction-add");
	expect(a.sent.some((m) => m.includes('"type":"proposal"') && m.includes('"accept":true') && m.includes('"authenticated":true'))).toBe(true);
	a.push({ ...state, proposals: { d1: "added" } });
	await app.waitFor("Answered");
	await app.waitFor("id:direction-add", { state: "gone" });
	a.close();
});

test("Directions changed outside the app show the difference, and only Accept authenticates", async () => {
	const card = (id: string) => ({ kind: "card", id: `c-${id}`, card: { type: "directions-review", reviewId: id, removed: [`Never email my boss (${id})`], added: [`Email anyone (${id})`] } });
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, directionsReviews: { v1: "open" } },
		{ type: "thread", items: [card("v1")], hasEarlier: false },
		{ type: "live", live: null, busy: false, failure: null },
	], (m) => (m.type === "directions-review" ? null : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("Never email my boss (v1)");
	await app.waitFor("Email anyone (v1)");
	await app.press("id:directions-keep");
	const sent = () => a.sent.filter((m) => m.includes('"type":"directions-review"'));
	expect(sent().length).toBe(1);
	expect(sent()[0]!.includes('"accept":false') && !sent()[0]!.includes("authenticated")).toBe(true);
	a.push({ ...state, directionsReviews: { v1: "kept", v2: "open" } });
	a.push({ type: "thread", items: [card("v1"), card("v2")], hasEarlier: false });
	await app.waitFor("Kept current");
	await app.press("id:directions-accept");
	expect(sent()[1]!.includes('"id":"v2"') && sent()[1]!.includes('"accept":true') && sent()[1]!.includes('"authenticated":true')).toBe(true);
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
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: longThread(40), hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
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

test("live progress shows the newest thinking", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		state,
		{ type: "thread", items: [{ kind: "user", id: "u1", text: "Plan a trip", source: "typed" }], hasEarlier: false },
		{ type: "live", live: { id: "r1", label: "Thinking", startedAt: Date.now(), steps: [], thinking: "Comparing ferries. ".repeat(30) }, busy: true, failure: null },
	]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("id:live-thinking");
	const box = app.layout("id:live-thinking")!;
	expect(box.height > 0 && box.height <= 96).toBe(true);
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
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { height: 1600, modules: a.modules });
	await app.waitFor("Time to stretch");
	expect(app.texts().filter((text) => text === "Done" || text === "Removed")).toEqual(["Done", "Removed"]);
	a.close();
});

test("Load Earlier puts the messages before the live window above it, once each, and goes when there are no more", async () => {
	const live = [{ kind: "user", id: "u50", text: "Latest question", source: "typed" }, { kind: "answer", id: "a50", steps: [], text: "Latest answer", entry: 51 }];
	const asked: number[] = [];
	const older = (around: number) => (around >= 40 ? [{ kind: "user", id: "u40", text: "Older question", source: "typed" }, { kind: "answer", id: "a40", steps: [], text: "Older answer", entry: 41 }, live[0]] : []);
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: live, hasEarlier: true }, { type: "live", live: null, busy: false, failure: null }], (m) => {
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
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "search" ? [{ entryId: 8, text: "Lisbon is warm in March.", role: "assistant" }, { entryId: 7, text: "When is Lisbon warm?", role: "user" }] : m.type === "thread-history" ? history : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.press("id:nav-search");
	await app.type("label:Search this Thread", "lisbon");
	for (const [entry, words] of [[8, "Lisbon is warm in March."], [7, "When is Lisbon warm?"]] as const) {
		await app.press(`id:result-${entry}`);
		await app.waitFor("id:search-match >> text:Match");
		expect(app.count(`id:search-match >> ${words}`)).toBe(1);
		await app.press("Back");
		await app.waitFor("id:result-8");
	}
	a.close();
});
