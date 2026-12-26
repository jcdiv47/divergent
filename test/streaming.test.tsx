// What the messages of a run wake: a streamed token only the live row, and what comes together one change.
import { expect, open, test } from "nsh/test";
import { agent, conversation, state, twoBots } from "./agent";

const STARTED = Date.now();
const step = (i: number) => ({ id: `s${i}`, kind: "tool", label: `Step ${i}`, icon: "search", status: "done" });
const live = (more: object, busy = true) => ({ type: "live", live: { startedAt: STARTED, label: "Writing", steps: [], ...more }, busy, failure: null });
const idle = { type: "live", live: null, busy: false, failure: null };
const thread = (items: unknown[]) => ({ type: "thread", items, hasEarlier: false });

async function opened(messages: unknown[]) {
	const a = agent({ deepseek: true }, [{ type: "ready" }, ...messages], () => undefined);
	const app = await open("./streaming.tsx", { modules: a.modules });
	await app.waitFor("id:thread");
	/** What ran since it was last asked. */
	const ran = async () => {
		await app.press("Count");
		const text = app.texts().find((t) => t.startsWith("rows "))!;
		return Object.fromEntries(text.split(", ").map((part) => part.split(" ")).map(([name, times]) => [name, Number(times)])) as Record<"rows" | "hold" | "live" | "keys" | "together" | "serialized", number>;
	};
	return { a, app, ran };
}

test("a streamed token reaches the live row, and neither the rows nor the room a landed answer keeps", async () => {
	const { a, app, ran } = await opened([twoBots, thread(conversation(3)), live({ text: "Word 0" })]);
	await app.waitFor("Word 0");
	await ran();
	for (let i = 1; i <= 10; i++) {
		a.push(live({ text: `Word ${i}` }));
		await app.waitFor(`Word ${i}`);
	}
	const ticks = await ran();
	expect([ticks.rows, ticks.hold, ticks.live]).toEqual([0, 0, 10]);
	// Another bot's run is nothing to this Thread.
	a.push({ ...live({ text: "Elsewhere" }), botId: "homelab" });
	await app.wait(150);
	expect((await ran()).live).toBe(0);
	// The run ends: its row goes.
	a.push(idle);
	await app.waitFor("id:live-progress", { state: "gone" });
	expect((await ran()).rows).toBe(1);
	a.close();
});

test("the live row is updated in place: opened steps stay open as it streams, and the next run starts folded", async () => {
	const steps = [1, 2, 3, 4, 5].map(step);
	const { a, app } = await opened([state, thread(conversation(1)), live({ steps })]);
	await app.press("2 more steps · Show All");
	await app.waitFor("Step 1");
	a.push(live({ steps, thinking: "Comparing" }));
	await app.waitFor("Comparing");
	expect(app.count("Step 1")).toBe(1);
	// One ends and the next starts in the same delivery.
	a.push(idle);
	a.push(live({ steps, startedAt: STARTED + 1, label: "Again" }));
	await app.waitFor("Again");
	await app.waitFor("2 more steps · Show All");
	expect(app.count("Step 1")).toBe(0);
	a.close();
});

test("text around an artifact streams in place", async () => {
	const { a, app } = await opened([state, thread(conversation(1)), live({ text: "Before it" })]);
	await app.waitFor("Before it");
	a.push(live({ text: "Before it\n\n![List](artifact:x1)\n\nAfter" }));
	await app.waitFor("After");
	a.push(live({ text: "Before it\n\n![List](artifact:x1)\n\nAfter it" }));
	await app.waitFor("After it");
	expect([app.count("Before it"), app.count("After it"), app.count("After")]).toEqual([1, 1, 0]);
	a.close();
});

test("messages that come together are one change, and one that fails stops no other", async () => {
	const { a, app, ran } = await opened([state, thread(conversation(1)), live({ text: "Word" })]);
	await app.waitFor("Word");
	await ran();
	a.push(live({ text: "Word by" }));
	a.push(thread(null as never));
	a.push(thread([...conversation(1), { kind: "answer", id: "a9", steps: [], text: "Word by word" }]));
	a.push(idle);
	a.push({ ...state, bots: [{ ...state.bots[0], at: 1 }] });
	await app.waitFor("Word by word");
	await app.waitFor("id:live-progress", { state: "gone" });
	const once = await ran();
	expect([once.together, once.rows]).toEqual([1, 1]);
	// And the next ones still come.
	a.push(live({ text: "Next" }));
	await app.waitFor("Next");
	a.close();
});

test("a Thread's history is serialized once as it comes, never again", async () => {
	const { a, app, ran } = await opened([state, thread(conversation(20)), idle]);
	await ran();
	for (let i = 0; i < 3; i++) {
		a.push(thread([...conversation(20), { kind: "answer", id: "a99", steps: [], text: `Take ${i}` }]));
		await app.waitFor(`Take ${i}`);
	}
	// 41 items come with each message; those held already have their JSON, but for the 40 first compared here.
	expect((await ran()).serialized).toBe(3 * 41 + 40);
	a.close();
});

test("a state with the same keys changes nothing, and a service's key the agent doesn't name shows with the next one", async () => {
	const { a, app, ran } = await opened([state, thread(conversation(1)), idle]);
	await ran();
	a.push(state);
	a.push({ ...state, inactivityDays: 8 });
	await app.wait(150);
	expect((await ran()).keys).toBe(0);
	await app.press("Add Brave");
	expect(app.count("No Brave")).toBe(1);
	a.push(state);
	await app.waitFor("Brave is there");
	a.close();
});

for (const [where, platform, kind, last] of [["a Mac", "macos", "mac", true], ["an Android phone", "android", "android", true], ["an iPhone", "ios", "phone", false]] as const) {
	test(`the link to a Mac is ${last ? "never" : "still"} watched on ${where}`, async () => {
		const a = agent({ deepseek: true }, [{ type: "ready" }, state, thread(conversation(1)), idle], () => undefined, kind);
		const native = a.modules["divergent-native"] as Record<string, unknown>;
		const status = native["Agent.hubLinkStatus"] as () => unknown;
		let asked = 0;
		native["Agent.hubLinkStatus"] = () => (asked++, status());
		// A Mac's bot remembered where nothing pairs: this device's own shows.
		const storage: Record<string, string> = last ? { "last-bot": JSON.stringify({ id: "far", name: "Far", hub: "h1", mac: "Studio" }) } : {};
		const app = await open("../App.tsx", { platform, modules: a.modules, storage });
		await app.waitFor("Question 0");
		await app.wait(200);
		expect(asked > 0).toBe(!last);
		a.close();
	});
}
