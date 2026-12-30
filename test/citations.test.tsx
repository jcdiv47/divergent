// Citing an answer: passages sit among the words of the draft, go with the message, and lead back to their answer.
import { expect, open, test } from "nsh/test";
import { canReply, cutPassage, messageParts, plainMessage, replyTo, shortMessage, splitReply, withReply } from "../src/citations";
import { agent as host, inSpace, twoBots } from "./agent";
import { locate, plainText, selectionMarkdown } from "../src/markdown";

const FLIGHTS = "Three worth a look:\n\n- **TAP**, direct on 12 March, €410\n- [Lufthansa](https://lufthansa.com) via Munich, €335\n\n| Airline | Fare |\n| --- | --- |\n| TAP | €410 |\n| Iberia | €298 |\n\nTAP is the `only` one before *noon*.";

/** The scripted agent: it answers a submit, and holds back what it is told to. */
function agent(history: unknown[] = [], refuse = false) {
	const queue = [
				{ type: "state", status: "running", bots: [{ id: "jarvis", name: "Jarvis" }], tasks: [], routines: [], artifacts: [], approvals: [], decisions: [], reminders: [], answeredApprovals: {}, answeredDecisions: {}, models: {}, tiers: {}, grants: [], keyed: ["deepseek"] },
		{
			type: "thread",
			botId: "jarvis",
			items: [
				{ kind: "user", id: "u11", text: "Flights to Lisbon?", source: "typed" },
				{ kind: "answer", id: "a11", steps: [], text: FLIGHTS, entry: 12 },
				{ kind: "user", id: "u13", text: "How long is [^1]? And [^9]?", source: "typed", citations: [{ entry: 12, text: "Lufthansa via Munich", comment: "the cheap one" }] },
				{ kind: "answer", id: "a13", steps: [], text: "1 h 50 min. You can change it once for €70.", entry: 14 },
			],
			hasEarlier: true,
		},
		{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
	].map((message) => JSON.stringify({ type: "space-message", message }));
	const sent: { type: string; requestId?: string; [key: string]: unknown }[] = [];
	return {
		sent,
		modules: {
			"divergent-native": {
				"Agent.spaceStatus": () => inSpace,
				"Agent.start": { kind: "phone", platform: "ios", simulator: true, dataDir: "/tmp/d", vaultDir: "/tmp/vault", defaultVault: "/tmp/vault" },
				"Agent.keys": { deepseek: true },
				"Agent.hubLinkStatus": () => ({ paired: false, joining: null }),
				"Agent.spaceSend": (message: string) => {
					const raw = JSON.parse(message);
					const m = raw.type === "bot-request" ? { ...raw.command, requestId: raw.requestId } : raw;
					sent.push(m);
					if (m.type === "submit") queue.push(JSON.stringify({ type: "space-message", message: { type: "reply", requestId: m.requestId, ok: !refuse, result: null, error: "No such luck" } }));
					if (m.type === "thread-history") queue.push(JSON.stringify({ type: "space-message", message: { type: "reply", requestId: m.requestId, ok: true, result: history } }));
				},
				"Agent.next": () => (queue.length > 0 ? queue.splice(0) : new Promise<string[]>((resolve) => setTimeout(() => resolve(queue.splice(0)), 40))),
			},
		},
	};
}

const submitted = (a: ReturnType<typeof agent>) => a.sent.find((m) => m.type === "submit");

test("citations sit in the draft where they were added, and go with the message", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.type("id:composer-input", "Can I change");
	await app.press("Cite TAP");
	await app.waitFor("id:composer-citation");
	await app.type("id:composer-input", "as in");
	await app.press("Cite Fee");
	await app.waitUntil(() => app.count("id:composer-citation") === 2);
	await app.type("id:composer-input", "?");
	await app.press("id:send");
	await app.waitUntil(() => submitted(a) !== undefined);
	expect(submitted(a)!.text).toBe("Can I change [^1] as in [^2] ?");
	expect(submitted(a)!.citations).toEqual([
		{ entry: 12, text: "TAP, direct on 12 March" },
		{ entry: 14, text: "change it once for €70" },
	]);
	await app.waitUntil(() => app.count("id:composer-citation") === 0);
	expect(app.enabled("id:send")).toBe(false);
});

test("Backspace deletes a citation whole, and a message that can't be sent keeps them", async () => {
	const a = agent([], true);
	const app = await open("./citations.tsx", { modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.press("Cite TAP");
	await app.press("Cite Fee");
	await app.waitUntil(() => app.count("id:composer-citation") === 2);
	await app.press("id:send");
	await app.waitFor("No such luck");
	expect(submitted(a)!.text).toBe("[^1] [^2]");
	await app.waitUntil(() => app.count("id:composer-citation") === 2);
	await app.type("id:composer-input", "x");
	for (let i = 0; i < 3; i++) await app.keyboard.press("backspace");
	await app.waitUntil(() => app.count("id:composer-citation") === 1);
});

test("on the Mac Return sends and Shift-Return breaks the line", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.type("id:composer-input", "First");
	await app.keyboard.press("shift+enter");
	await app.type("id:composer-input", "second");
	await app.press("Cite TAP");
	await app.waitFor("id:composer-citation");
	expect(submitted(a)).toBe(undefined);
	await app.keyboard.press("enter");
	await app.waitUntil(() => submitted(a) !== undefined);
	expect(submitted(a)!.text).toBe("First\nsecond [^1]");
});

test("a citation's sheet takes a comment, and removes it from the draft", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.press("Cite TAP");
	await app.press("id:composer-citation");
	await app.waitFor("id:citation-comment");
	await app.type("id:citation-comment", "in the morning");
	await app.press("id:citation-close");
	await app.waitUntil(() => !app.shows("id:citation-comment"));
	await app.press("id:send");
	await app.waitUntil(() => submitted(a) !== undefined);
	expect(submitted(a)!.citations).toEqual([{ entry: 12, text: "TAP, direct on 12 March", comment: "in the morning" }]);
	await app.press("Cite Fee");
	await app.press("id:composer-citation");
	await app.press("id:citation-remove");
	await app.waitUntil(() => app.count("id:composer-citation") === 0);
});

test("a draft's citation takes its comment in Chinese", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { locale: "zh-Hans-CN", modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.press("Cite TAP");
	await app.press("id:composer-citation");
	await app.waitFor("id:citation-comment");
	expect(app.accessibility("id:citation-comment")?.label).toBe("批注");
	for (const text of ["引用", "前往消息", "拷贝引文", "从消息中移除"]) await app.waitFor(text);
});

test("a sent citation opens read-only and goes to its answer", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { modules: a.modules });
	await app.waitFor("id:sent-citation");
	expect(app.count("id:sent-citation")).toBe(1);
	await app.press("id:sent-citation");
	await app.waitFor("the cheap one");
	expect(app.shows("id:citation-remove")).toBe(false);
	await app.press("id:citation-go");
	await app.waitUntil(() => !app.shows("id:citation-go"));
	expect(app.shows("id:message-page")).toBe(false);
});

test("an answer the Thread no longer holds opens on a page of its own", async () => {
	const a = agent([{ kind: "answer", id: "a2", steps: [], text: "Lisbon is warm in March.", entry: 3 }]);
	const app = await open("./citations.tsx", { modules: a.modules });
	await app.waitFor("id:sent-citation");
	await app.press("Cite Old");
	await app.press("id:composer-citation");
	await app.press("id:citation-go");
	await app.waitFor("id:message-page");
	await app.waitFor("Lisbon is warm in March.");
	expect(a.sent.find((m) => m.type === "thread-history")!.around).toBe(3);
});

test("a selection is found in its answer and cut out as Markdown", async () => {
	// As a platform copies it: one line break between blocks, the list's markers in.
	const cut = (copied: string, near = 0) => selectionMarkdown(FLIGHTS, copied, near);
	expect(cut("TAP, direct")).toBe("**TAP**, direct");
	expect(cut("• TAP, direct on 12 March, €410\n• Lufthansa via")).toBe("- **TAP**, direct on 12 March, €410\n- [Lufthansa](https://lufthansa.com) via");
	expect(cut("€335")).toBe("€335");
	expect(cut("only one before noon")).toBe("`only` one before *noon*");
	expect(cut("TAP\t€410\nIberia\t€298")).toBe("| TAP | €410 |\n| --- | --- |\n| Iberia | €298 |");
	expect(cut(plainText(FLIGHTS))).toBe(FLIGHTS);
	expect(cut("not in there")).toBe("not in there");
	// Repeated text is the one nearest where the selection starts.
	expect(locate("a cat, a dog, a cat", "a cat", 13)).toEqual({ start: 14, end: 19 });
	expect(selectionMarkdown("# Plan\n\n1. one\n   - two\n   - three\n2. four", "two\nthree\nfour")).toBe("1. - two\n   - three\n2. four");
	expect(messageParts("a [^1] b [^3]", 2)).toEqual(["a ", 0, " b ", "[^3]"]);
	expect(plainMessage("Why [^1]? And [^2]?", [{ entry: 12, text: "via Munich" }])).toBe("Why “via Munich”? And [^2]?");
});

/** The Thread on an iPhone, and the taps of its haptics. */
async function phone(a: ReturnType<typeof agent>) {
	const taps: string[] = [];
	const app = await open("./citations.tsx", { platform: "ios", width: 393, height: 1400, modules: { ...a.modules, "nsh/mobile": { "Haptics.impact": (style: string) => void taps.push(style) } } });
	await app.waitFor("id:sent-citation");
	return { app, taps };
}

test("Reply under an answer puts a reply to it in the composer, and it goes first in the message", async () => {
	const a = agent();
	const { app } = await phone(a);
	await app.type("id:composer-input", "Is that");
	await app.press("id:reply-a13");
	await app.waitFor("id:reply-strip");
	await app.waitFor("Replying to Jarvis: 1 h 50 min. You can change it once for €70.");
	// The field has the caret, after what was written.
	await app.keyboard.press("backspace");
	await app.type("id:composer-input", "s that right?");
	await app.press("id:send");
	await app.waitUntil(() => submitted(a) !== undefined);
	expect(submitted(a)!.text).toBe("[^1]\nIs thas that right?");
	expect(submitted(a)!.citations).toEqual([{ entry: 14, text: "1 h 50 min. You can change it once for €70." }]);
	await app.waitFor("id:reply-strip", { state: "gone" });
});

test("a swipe on your own message replies to it as yours, and one that stops short, goes left or scrolls doesn't", async () => {
	const a = agent();
	const { app, taps } = await phone(a);
	for (const by of [{ x: 40, y: 0 }, { x: -120, y: 0 }, { x: 0, y: 120 }]) await app.drag("id:swipe-u11", by);
	expect(app.count("id:reply-strip")).toBe(0);
	expect(taps).toEqual([]);
	await app.drag("id:swipe-u11", { x: 90, y: 0 });
	await app.waitFor("Replying to yourself: Flights to Lisbon?");
	expect(taps).toEqual(["light"]);
	// An answer takes no swipe.
	await app.drag("id:swipe-a11", { x: 90, y: 0 });
	await app.waitFor("Replying to yourself: Flights to Lisbon?");
	expect(taps).toEqual(["light"]);
	// Another takes its place, and cancelling leaves the draft without one.
	await app.press("id:reply-a11");
	await app.waitFor("text:/^Replying to Jarvis: Three worth a look/");
	expect(app.count("id:reply-strip")).toBe(1);
	await app.press("id:cancel-reply");
	await app.waitFor("id:reply-strip", { state: "gone" });
	expect(app.enabled("id:send")).toBe(false);
});

test("a table wider than the column scrolls under the finger, and only your messages take the swipe", async () => {
	const row = (cell: string) => `| ${Array.from({ length: 9 }, (_, i) => `${cell} number ${i} of nine`).join(" | ")} |`;
	const items = [
		{ kind: "answer", id: "a1", steps: [], text: `${row("Head")}\n|${" --- |".repeat(9)}\n${row("Cell")}`, entry: 2 },
		{ kind: "card", id: "c3", card: { type: "reminder", routineId: "r1", text: "Time to stretch", at: 1 } },
	];
	const a = host({ deepseek: true }, [twoBots, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: { reason: "error", text: "It failed" } }]);
	const app = await open("../App.tsx", { platform: "ios", width: 393, height: 1400, modules: a.modules });
	await app.waitFor("Time to stretch");
	const at = () => app.layout("text:Cell number 1 of nine")!.x;
	const before = at();
	await app.drag("text:Cell number 1 of nine", { x: -150, y: 0 });
	await app.waitUntil(() => at() < before);
	await app.drag("text:Cell number 2 of nine", { x: 90, y: 0 });
	for (const row of ["id:reminder-card", "id:run-failure"]) await app.drag(row, { x: 90, y: 0 });
	expect(app.count("id:reply-strip")).toBe(0);
	a.close();
});

test("a reply that can't be sent stays with its words, and counts among the ten citations", async () => {
	const a = agent([], true);
	const { app } = await phone(a);
	await app.press("id:reply-a13");
	await app.waitFor("id:reply-strip");
	for (let i = 0; i < 9; i++) await app.press("Cite TAP");
	await app.waitUntil(() => app.count("id:composer-citation") === 9);
	await app.press("Cite Fee");
	await app.waitFor("That's enough citations");
	expect(app.count("id:composer-citation")).toBe(9);
	await app.press("id:send");
	await app.waitFor("No such luck");
	expect((submitted(a)!.citations as unknown[]).length).toBe(10);
	await app.waitFor("id:reply-strip");
	await app.waitUntil(() => app.count("id:composer-citation") === 9);
});

test("what a draft replies to stays with its bot, waits without a connection, and is there again to edit", async () => {
	const items = [{ kind: "user", id: "u1", text: "Is it far?", source: "typed" }, { kind: "answer", id: "a1", steps: [], text: "Two hours.", entry: 2 }];
	const a = host({ deepseek: true }, [twoBots, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 900, modules: a.modules });
	await app.waitFor("Two hours.");
	await app.press("id:reply-a1");
	await app.waitFor("Replying to Jarvis: Two hours.");
	await app.type("id:composer-input", "By train?");
	await app.press("id:bot-homelab");
	await app.waitFor("id:reply-strip", { state: "gone" });
	await app.press("id:bot-jarvis");
	await app.waitFor("Replying to Jarvis: Two hours.");
	a.push({ type: "space-status", status: { ...inSpace, reach: "unreachable" } });
	await app.waitFor("text:/^Offline/");
	await app.press("id:send");
	await app.waitFor("id:queued-message");
	expect(app.count("id:reply-strip")).toBe(0);
	expect([...a.waiting.values()].map((m) => JSON.parse(m))).toMatchObject([{ bot: "jarvis", text: "[^1]\nBy train?", citations: [{ entry: 2, text: "Two hours." }] }]);
	await app.press("id:queued-message");
	await app.press("id:queued-edit");
	await app.waitFor("Replying to Jarvis: Two hours.");
	await app.waitFor("id:queued-message", { state: "gone" });
	expect(app.count("id:composer-citation")).toBe(0);
	a.close();
});

test("on the Mac a reply is a button under an answer and an item of your message's menu, with no swipe", async () => {
	const a = agent();
	const app = await open("./citations.tsx", { platform: "macos", width: 1000, height: 1400, modules: a.modules });
	await app.waitFor("id:sent-citation");
	expect(app.count("id:swipe-a13")).toBe(0);
	await app.press("id:reply-a13");
	await app.waitFor("text:/^Replying to Jarvis: 1 h/");
	await app.rightClick("text:Flights to Lisbon?");
	await app.press("id:menu-reply");
	await app.waitFor("Replying to yourself: Flights to Lisbon?");
});

test("a reply in Chinese", async () => {
	const app = await open("./citations.tsx", { locale: "zh-Hans-CN", modules: agent().modules });
	await app.waitFor("id:sent-citation");
	await app.drag("id:swipe-u11", { x: 90, y: 0 });
	await app.waitFor("回复自己：Flights to Lisbon?");
	expect(app.accessibility("id:cancel-reply")?.label).toBe("取消回复");
});

test("only messages can be replied to, and a long one is cut where it reads well", () => {
	const answer = { kind: "answer", id: "a1", steps: [], text: "**Yes**, it is.", entry: 2 };
	expect(replyTo(answer)).toEqual({ entry: 2, text: "Yes, it is." });
	expect(replyTo({ ...answer, text: "", preamble: "Looking.", preambleEntry: 3 } as never)).toEqual({ entry: 3, text: "Looking." });
	const mine = { kind: "user", id: "u7", text: "[^1]\nIs [^2] far?", source: "typed", citations: [{ entry: 2, text: "Yes" }, { entry: 4, text: "Porto" }] };
	// Someone else's words never go as yours.
	expect(replyTo(mine)).toEqual({ entry: 7, text: "Is “…” far?", own: true });
	expect(shortMessage(mine)).toBe("Is “Porto” far?");
	for (const row of [{ ...answer, entry: undefined }, { ...mine, text: "" }, { kind: "card", id: "c1" }, { kind: "failure", id: "failure" }, { kind: "live", id: "live" }, { kind: "queued", id: "q1", text: "Hi" }]) expect(canReply(row)).toBe(false);
	const sentence = "The ferry sails at noon. ";
	const cut = cutPassage(sentence.repeat(400));
	expect(cut.length <= 4000 && cut.endsWith("noon.…")).toBe(true);
	expect(cutPassage("字".repeat(5000)).length).toBe(4000);
	expect(cutPassage("Short.")).toBe("Short.");
	const message = { text: "And [^1]?", citations: [{ entry: 4, text: "Porto" }] };
	const reply = { entry: 2, text: "Yes" };
	expect(withReply(reply, message)).toEqual({ text: "[^1]\nAnd [^2]?", citations: [reply, ...message.citations] });
	expect(splitReply(withReply(reply, message))).toEqual({ reply, message });
	expect(splitReply(message)).toEqual({ message });
});
