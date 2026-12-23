// The Mac's message rail, and the keys that step through your messages.
import { expect, open, test } from "nsh/test";
import { agent, chineseAgent, conversation, englishIn, inChinese, state } from "./agent";

const threadOf = (items: unknown[]) => [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];

test("on the Mac, the message rail previews a message and jumps to it", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(12)), () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	const tick = (i: number) => `id:message-rail >> label:Question ${i}`;
	expect(app.accessibility(tick(11))?.selected).toBe(true);
	await app.hover(tick(3));
	await app.waitFor("id:message-rail-card >> Question 3");
	expect(app.texts().some((t) => t.startsWith("Answer 3 begins here. A line"))).toBe(true);
	const at = app.layout(tick(3))!.y;
	await app.press(tick(3));
	await app.waitUntil(() => app.accessibility(tick(3))?.selected === true);
	await app.wait(600);
	// The message itself is at the top of the Thread.
	const top = app.layout("id:thread")!.y;
	const row = app.layout("id:thread >> Question 3")!;
	expect(row.y - top >= 0 && row.y - top < 40).toBe(true);
	// The ticks stay where they were when Jump to Latest arrives.
	await app.waitFor("id:jump-latest");
	expect(app.layout(tick(3))!.y).toBe(at);
	a.close();
});

test("on the Mac, the wheel over the message rail scrolls the Thread, and a drag along it scrubs", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(12)), () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	const selected = (i: number) => app.accessibility(`id:message-rail >> label:Question ${i}`)?.selected === true;
	await app.wheel("id:message-rail", { x: 0, y: -900 });
	await app.waitFor("id:jump-latest");
	await app.waitUntil(() => !selected(11));
	await app.wheel("id:message-rail", { x: 0, y: 5000 });
	await app.waitFor("id:jump-latest", { state: "gone" });
	await app.drag("id:message-rail >> label:Question 8", { x: 0, y: -45 });
	await app.waitUntil(() => selected(3));
	a.close();
});

test("on the Mac, ⌥⌘↑ and ⌥⌘↓ step through your messages", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(6)), () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	const read = (i: number) => app.waitUntil(() => app.accessibility(`id:message-rail >> label:Question ${i}`)?.selected === true);
	const atTop = (i: number) => app.waitUntil(() => {
		const row = app.layout(`id:thread >> Question ${i}`);
		const gap = row ? row.y - app.layout("id:thread")!.y : -1;
		return gap >= 0 && gap < 40;
	});
	await app.waitFor("id:message-rail");
	// From the end of the last answer, first to the message it answers.
	await app.keyboard.press("Meta+Alt+ArrowUp");
	await atTop(5);
	// Two quick presses go two messages back.
	await app.keyboard.press("Meta+Alt+ArrowUp");
	await app.keyboard.press("Meta+Alt+ArrowUp");
	await atTop(3);
	await read(3);
	await app.keyboard.press("Meta+Alt+ArrowDown");
	await atTop(4);
	await app.keyboard.press("Meta+Alt+ArrowDown");
	await app.keyboard.press("Meta+Alt+ArrowDown");
	await app.waitFor("id:jump-latest", { state: "gone" });
	a.close();
});

test("a message rail with more ticks than fit keeps the message being read in view", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(140)), () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 520, modules: a.modules });
	await app.waitFor("id:message-rail");
	const inside = (i: number) => {
		const rail = app.layout("id:message-rail")!;
		const tick = app.layout(`id:message-rail >> label:Question ${i}`);
		return tick !== null && tick.y >= rail.y - 1 && tick.y + tick.height <= rail.y + rail.height + 1;
	};
	await app.waitUntil(() => inside(139) && !inside(0));
	a.close();
});

test("the message rail is only the Mac's, with three messages and room beside the column", async () => {
	const rails = async (count: number, options: { platform?: "macos" | "ios"; width: number; height: number }) => {
		const a = agent({ deepseek: true }, threadOf(conversation(count)), () => undefined, options.platform === "macos" ? "mac" : "phone");
		const app = await open("../App.tsx", { ...options, modules: a.modules });
		// Laid out, so a rail that belongs there has had its chance to show.
		await app.waitUntil(() => (app.layout("id:thread")?.width ?? 0) > 0);
		await app.wait(300);
		const shown = app.count("id:message-rail");
		a.close();
		return shown;
	};
	expect(await rails(3, { platform: "macos", width: 1180, height: 800 })).toBe(1);
	expect(await rails(2, { platform: "macos", width: 1180, height: 800 })).toBe(0);
	expect(await rails(12, { platform: "macos", width: 900, height: 700 })).toBe(0);
	expect(await rails(12, { platform: "ios", width: 393, height: 852 })).toBe(0);
	// As wide as an iPad, which has the room: it is the platform that keeps the rail away.
	expect(await rails(12, { platform: "ios", width: 1366, height: 1024 })).toBe(0);
});

test("the message rail stays on the last message inside a long answer being written", async () => {
	const items = conversation(6).slice(0, -1);
	const live = { startedAt: Date.now(), label: "Answering", steps: [], text: "A streamed line that goes on for a while. ".repeat(300) };
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }, { type: "live", busy: true, failure: null, live }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	await app.wait(300);
	await app.wheel("id:thread", { x: 0, y: -300 });
	await app.waitFor("id:jump-latest");
	await app.wait(300);
	expect(app.accessibility("id:message-rail >> label:Question 5")?.selected).toBe(true);
	a.close();
});

test("the message rail in Chinese previews a message whose answer hasn't begun with its step", async () => {
	const items = Array.from({ length: 4 }, (_, i) => [
		{ kind: "user", id: `u${i}`, text: `问题 ${i}`, source: "typed" },
		{ kind: "answer", id: `a${i}`, steps: [], text: `回答 ${i}。` },
	]).flat().slice(0, -1);
	const a = chineseAgent({ items, live: { busy: true, live: { startedAt: Date.now(), label: { key: "step.search", values: { query: "天气" } }, steps: [] } } }, "mac");
	const app = await open("../App.tsx", { ...inChinese, platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	expect(app.accessibility("id:message-rail")?.label).toBe("你的消息");
	await app.hover("id:message-rail >> label:问题 3");
	await app.waitFor("id:message-rail-card >> 问题 3");
	await app.waitFor("id:message-rail-card >> 搜索“天气”");
	expect(englishIn(app)).toEqual([]);
	a.close();
});

test("⌥⌘↑ does nothing while another place covers the Thread", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(6)), () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	await app.press("id:nav-tasks");
	await app.waitFor("id:message-rail", { state: "gone" });
	await app.keyboard.press("mod+alt+up").catch(() => {});
	await app.press("id:nav-thread");
	await app.waitFor("id:message-rail");
	await app.wait(500);
	expect(app.count("id:jump-latest")).toBe(0);
	a.close();
});
