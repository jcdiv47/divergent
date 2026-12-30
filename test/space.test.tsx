// A device's space on a server: joining, the recovery code, its devices, and its bots beside this device's own.
import { expect, open, test } from "nsh/test";
import { agent, chineseAgent, englishIn, inChinese, state } from "./agent";

const CODE = "A6DT-RB2H-A6DT-RB2H-A6DT-RB2H-A90N-M3YC";
const LINK = "divergent://pair#1.address.key.secret.first";
const phone = { id: "0101010101010101", name: "Ana's iPhone", platform: "ios", own: true };
const mac = { id: "0202020202020202", name: "Studio", platform: "macos", own: false };
const none = { member: false, devices: [], unsaved: false, joining: null, pairing: null };
const member = { member: true, reach: "connected", problem: null, lastSeen: 1, spaceId: "s1", deviceId: phone.id, devices: [phone, mac], unsaved: false, joining: null, pairing: null };
const bot = { ...state.bots[0], id: "house", name: "Alfred", folder: "Alfred" };
const approval = { id: "p1", key: "k1", botId: "house", tool: "reminders_add", title: "Add a reminder", detail: "Buy milk", admin: false, canAlways: false, origin: "user", until: Date.now() + 3_600_000, createdAt: Date.now() };

/** The scripted agent with a native side that can join a space. `status` is what it says of it. */
function inSpaceOf(a: ReturnType<typeof agent>, first: object = none) {
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const calls: { name: string; args: unknown[] }[] = [];
	const it = { status: { ...first } as Record<string, unknown>, calls, sent: [] as Record<string, never>[], set(next: object) {
		Object.assign(it.status, next);
		a.push({ type: "space-status", status: { ...it.status } });
	} };
	const call = (name: string, then?: (...args: never[]) => unknown) => {
		native[`Agent.${name}`] = (...args: unknown[]) => {
			calls.push({ name, args });
			return then?.(...(args as never[]));
		};
	};
	native["Agent.spaceStatus"] = () => ({ ...it.status });
	native["Agent.spaceWake"] = () => undefined;
	native["Agent.spaceSend"] = (message: string) => void it.sent.push(JSON.parse(message));
	call("spaceJoin", () => it.set({ joining: { state: "dialing" } }));
	call("spaceJoinCode");
	call("spaceJoinDone", () => it.set({ joining: null }));
	call("spacePairStart", async () => (it.set({ pairing: { state: "waiting", link: "divergent://pair#1.a.b.c.d" } }), true));
	call("spacePairAccept", async () => (it.set({ pairing: { state: "added", name: "Ana's iPad" } }), true));
	call("spacePairCancel", () => it.set({ pairing: null }));
	call("spaceRemove", async () => (it.set({ devices: [phone] }), true));
	call("spaceRecovery", async () => CODE);
	call("spaceCopyRecovery", async () => undefined);
	call("spaceRecoverySaved", () => it.set({ unsaved: false }));
	call("spaceNewRecovery", async () => (it.set({ unsaved: true }), true));
	call("spaceLock", async () => it.set({ reach: "locked" }));
	call("spaceUnlock", () => it.set({ reach: "connected" }));
	call("spaceLeave", async () => (it.set({ ...none }), true));
	call("spaceConfirm", async (message: string) => {
		const m = JSON.parse(message) as { requestId: string };
		a.push({ type: "reply", requestId: m.requestId, ok: true });
		return true;
	});
	return it;
}

const says = (a: ReturnType<typeof agent>, more: object = {}) => {
	for (const message of [{ ...state, bots: [bot], primary: "house", ...more }, { type: "thread", botId: "house", items: [], hasEarlier: false }, { type: "live", botId: "house", live: null, busy: false, failure: null }]) a.push(message);
};
const ready = [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];

test("the first device joins from the welcome screen, saves its recovery code and opens the space's bot", async () => {
	const a = agent({ deepseek: false }, []);
	const s = inSpaceOf(a);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:welcome-join");
	await app.type("id:join-link", LINK);
	await app.press("id:join-commit");
	await app.waitFor("Connecting to your server…");
	expect(s.calls.find((c) => c.name === "spaceJoin")?.args).toEqual([LINK]);
	s.set({ ...member, devices: [phone], unsaved: true, joining: { state: "joined" } });
	says(a);
	await app.waitFor("id:recovery-code");
	await app.waitFor("A6DT-RB2H");
	// The native side copies it, marked as a secret.
	await app.press("id:save-code-copy");
	await app.waitFor("Recovery code copied");
	expect(s.calls.some((c) => c.name === "spaceCopyRecovery")).toBe(true);
	await app.press("id:save-code-commit");
	await app.type("id:save-code-part-0", "XXXX");
	await app.type("id:save-code-part-1", "XXXX");
	await app.press("id:save-code-commit");
	await app.waitFor("id:save-code-wrong");
	expect(s.calls.some((c) => c.name === "spaceRecoverySaved")).toBe(false);
	// As somebody types it: small letters, and the letters taken for digits.
	await app.press("id:save-code-again");
	await app.press("id:save-code-commit");
	const label = async (i: number) => Number(/Part (\d) of 8/.exec(app.texts().filter((text) => /Part \d of 8/.test(text))[i]!)![1]) - 1;
	for (const i of [0, 1]) await app.type(`id:save-code-part-${i}`, CODE.split("-")[await label(i)]!.toLowerCase().replace("0", "o"));
	await app.press("id:save-code-commit");
	await app.waitFor("Recovery code saved");
	expect(s.calls.some((c) => c.name === "spaceRecoverySaved")).toBe(true);
	await app.waitFor("id:composer-input");
	await app.type("id:composer-input", "Hello");
	await app.press("id:send");
	await app.waitUntil(() => s.sent.some((m) => m.type === "bot-request" && (m as { botId?: string }).botId === "house"));
	a.close();
});

test("a link from another device shows the six digits, and a new-device link asks for the recovery code", async () => {
	const a = agent({ deepseek: true }, ready);
	const s = inSpaceOf(a);
	const app = await open("../App.tsx", { modules: a.modules, urlScheme: "divergent://recover#1.a.b.c.d" });
	await app.waitUntil(() => s.calls.some((c) => c.name === "spaceJoin"));
	s.set({ joining: { state: "confirm", digits: "271828" } });
	await app.waitFor("271828");
	s.set({ joining: { state: "code", error: null } });
	await app.waitFor("id:join-code");
	await app.type("id:join-code", "wrong");
	await app.press("id:join-commit");
	await app.waitUntil(() => s.calls.some((c) => c.name === "spaceJoinCode"));
	expect(s.calls.find((c) => c.name === "spaceJoinCode")?.args).toEqual(["wrong"]);
	s.set({ joining: { state: "code", error: "That code has a typing mistake." } });
	await app.waitFor("That code has a typing mistake.");
	s.set({ joining: { state: "failed", error: "The server can't be reached, or the link is no longer good." } });
	await app.waitFor("The server can't be reached, or the link is no longer good.");
	await app.press("id:join-commit");
	await app.waitFor("id:join-sheet", { state: "gone" });
	a.close();
});

test("Settings → Devices adds a device after both show the same digits, removes one, locks and unlocks", async () => {
	const a = agent({ deepseek: true }, ready, () => ({}), "mac");
	const s = inSpaceOf(a, member);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	says(a);
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.waitFor("Studio");
	await app.press("id:space-add");
	await app.waitFor("Waiting for the device…");
	s.set({ pairing: { state: "confirm", digits: "314159", name: "Ana's iPad", platform: "ios" } });
	await app.waitFor("314159");
	await app.press("id:add-commit");
	await app.waitFor("Ana's iPad was added");
	// The sheet is over these rows until it has closed.
	await app.waitFor("id:add-sheet", { state: "gone" });
	app.onDialog((dialog) => (dialog.title?.startsWith("Remove") ? "Remove" : null));
	await app.press(`id:space-remove-${mac.id}`);
	await app.waitFor("Studio was removed");
	expect(s.calls.find((c) => c.name === "spaceRemove")?.args).toEqual([mac.id]);
	// The toast sits over the rows below until it goes.
	await app.waitFor("Studio was removed", { state: "gone", timeout: 10000 });
	await app.press("id:space-lock");
	await app.waitFor("Your bots are locked");
	await app.press("id:space-unlock");
	await app.waitFor("id:space-lock");
	a.close();
});

test("on the Mac, what Settings opens is in its own window and closes with it", async () => {
	const a = agent({ deepseek: true }, ready, () => ({}), "mac");
	const s = inSpaceOf(a, { ...member, unsaved: true });
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	says(a);
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.press("id:space-add");
	await app.waitFor("Waiting for the device…");
	expect(s.calls.filter((c) => c.name === "spacePairStart").length).toBe(1);
	await app.window("settings").pressClose();
	await app.waitFor("id:add-sheet", { state: "gone" });
	// Its code is no longer good.
	expect(s.calls.filter((c) => c.name === "spacePairCancel").length).toBe(1);
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.press("id:space-save-code");
	await app.waitFor("id:recovery-code");
	await app.window("settings").pressClose();
	await app.waitFor("id:recovery-code", { state: "gone" });
	a.close();
});

test("Allow on a space's approval is signed, under an ID that begins with the time", async () => {
	const a = agent({ deepseek: false }, ready);
	const s = inSpaceOf(a, member);
	const app = await open("../App.tsx", { modules: a.modules });
	says(a, { approvals: [approval] });
	await app.waitFor("Add a reminder");
	await app.press("id:approval-allow");
	await app.waitUntil(() => s.calls.some((c) => c.name === "spaceConfirm"));
	const message = JSON.parse(String(s.calls.find((c) => c.name === "spaceConfirm")!.args[0]));
	expect(Math.abs(Number(message.requestId.split("-")[0]) - Date.now()) < 60_000).toBe(true);
	expect(message.command.allow).toBe(true);
	expect(message.command.key).toBe("k1");
	// The next one waits for an answer of its own, on a card that can be pressed.
	says(a, { approvals: [{ ...approval, id: "a2", key: "k2", title: "Move an event" }] });
	await app.waitFor("Move an event");
	await app.press("id:approval-allow");
	await app.waitUntil(() => s.calls.filter((c) => c.name === "spaceConfirm").length === 2);
	expect(JSON.parse(String(s.calls.filter((c) => c.name === "spaceConfirm")[1]!.args[0])).command.key).toBe("k2");
	a.close();
});

test("a locked space says so in place of its bot, and a removed device goes back to its own", async () => {
	const a = agent({ deepseek: true }, ready);
	const s = inSpaceOf(a, { ...member, joining: null });
	const app = await open("../App.tsx", { modules: a.modules });
	says(a);
	await app.back();
	await app.waitFor("Alfred");
	s.set({ ...none });
	a.push({ type: "space-removed" });
	await app.waitFor("This device was removed");
	await app.waitFor("Alfred", { state: "gone" });
	a.close();
});

test("Settings leads with what is left to set up, until all of it is done", async () => {
	const a = agent({ deepseek: false }, []);
	const s = inSpaceOf(a, { ...member, unsaved: true });
	const app = await open("../App.tsx", { modules: a.modules });
	says(a, { keyed: [] });
	await app.back();
	await app.press("id:open-settings");
	await app.waitFor("id:finish-setting-up");
	// One button, on the step that matters now.
	expect(app.count("id:finish-code-go")).toBe(1);
	expect(app.count("id:finish-ai-go")).toBe(0);
	s.set({ unsaved: false });
	await app.waitFor("id:finish-ai-go");
	says(a, { keyed: ["openai"] });
	await app.waitFor("id:finish-tools-go");
	await app.press("id:finish-tools-go");
	await app.waitFor("Built In");
	await app.back();
	await app.waitFor("id:finish-tools-go", { state: "gone" });
	a.close();
});

test("the space's pages are Chinese in Chinese", async () => {
	const a = chineseAgent({}, "phone");
	const s = inSpaceOf(a, { ...member, devices: [{ ...phone, name: "手机" }, { ...mac, name: "电脑" }], unsaved: true });
	const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-devices");
	await app.waitFor("id:space-save-code");
	expect(englishIn(app, ["divergent-relay token"])).toEqual([]);
	await app.press("id:space-save-code");
	await app.waitFor("id:recovery-code");
	expect(englishIn(app, [...CODE.split("-"), "divergent-relay token"])).toEqual([]);
	for (const reach of ["locked", "no-key", "replaced", "tampered", "app-old", "server-old", "unreachable"]) s.set({ reach });
	a.close();
});

test("without its space the app shows its copy, says how old it is, and searches it", async () => {
	const at = Math.floor(Date.now() / 1000) - 3600;
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, { ...member, reach: "unreachable", lastSeen: at });
	a.push({ ...state, bots: [bot], primary: "house", approvals: [approval] });
	a.push({ type: "thread", botId: "house", items: [{ kind: "user", id: "u1", text: "[^1]\nIs Kyoto far?", citations: [{ entry: 0, text: "Two ryokans have a room." }], source: "typed" }, { kind: "answer", id: "a2", steps: [], text: "In Kyoto, by the river.", entry: 2 }], hasEarlier: false });
	// The native side answers a read from the copy, with when the space gave it.
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceSend"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: { type: string } };
		if (!m.command) return;
		if (m.command.type !== "notes") throw new Error("Your server can't be reached.");
		a.push({ type: "reply", requestId: m.requestId, ok: true, result: [{ id: "n1", title: "Kyoto", excerpt: "Book it", tags: [], mtime: Date.now() }], copiedAt: at - 3 * 86_400 });
	};
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("In Kyoto, by the river.");
	const line = () => app.texts().find((text) => text.startsWith("Offline"));
	await app.waitUntil(() => line() !== undefined);
	const today = line();
	expect(today).toContain("Updated");
	// It opens without the space.
	await app.back();
	await app.press("id:open-search");
	await app.type("id:search-field", "kyoto");
	await app.waitFor("id:result-message-house-2");
	// A reply is found by its words, without the mark of what it replies to.
	await app.waitFor("id:result-message-house-1");
	expect(app.texts().some((text) => text.includes("[^"))).toBe(false);
	await app.waitFor("id:result-note-house-n1");
	await app.waitFor("id:search-copy");
	// Notes were read earlier than the space was last heard, so their page says the older time.
	await app.press("id:close-search");
	await app.press("id:bot-house");
	await app.press("id:about-bot");
	await app.press("Notes");
	await app.waitFor("Kyoto");
	await app.waitUntil(() => app.texts().some((text) => text.startsWith("Offline") && text !== today));
	s.set({ reach: "locked" });
	await app.waitFor("id:space-line-unlock");
	s.set({ reach: "connected" });
	await app.waitFor("id:space-line", { state: "gone" });
	a.close();
});

test("a copy that is a month old shows once its owner authenticated", async () => {
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, { ...member, reach: "unreachable", copyShut: true });
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceOpenCopy"] = async () => {
		says(a);
		s.set({ copyShut: false });
		return true;
	};
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:open-copy");
	await app.waitFor("id:composer-input");
	await app.waitFor("id:space-line");
	a.close();
});

test("Settings → Devices clears this device's copy", async () => {
	const a = agent({ deepseek: true }, ready, () => ({}), "mac");
	inSpaceOf(a, member);
	let cleared = 0;
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceClearCopy"] = async () => void cleared++;
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	app.onDialog(() => "Clear");
	says(a);
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.waitFor("2.0 KB");
	await app.press("id:space-clear-copy");
	await app.waitUntil(() => cleared === 1);
	a.close();
});

/** A space that can go away, and answers what is sent to it while it is there. */
function reachable(a: ReturnType<typeof agent>, s: ReturnType<typeof inSpaceOf>, refuse: (text: string) => string | undefined = () => undefined) {
	const got: { type: string; id: string; text?: string }[] = [];
	const items: object[] = [];
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceSend"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: { type: string; text?: string } };
		if (!m.command) return;
		if (s.status.reach !== "connected") throw new Error("Your server can't be reached.");
		got.push({ type: m.command.type, id: m.requestId, text: m.command.text });
		const error = m.command.type === "submit" ? refuse(m.command.text!) : undefined;
		if (m.command.type === "submit" && !error) a.push({ type: "thread", botId: "house", items: [...items, items.push({ kind: "user", id: `u${items.length + 1}`, text: m.command.text, source: "typed" }) && items.at(-1)!].slice(0, items.length), hasEarlier: false });
		a.push({ type: "reply", requestId: m.requestId, ok: !error, ...(error ? { error } : {}) });
	};
	return got;
}

test("what is written without a connection waits, can be changed, and goes in order", async () => {
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, { ...member, reach: "unreachable" });
	const got = reachable(a, s, (text) => (text === "Bad" ? "Too much" : undefined));
	const old = { kind: "queued", id: "submit-old", bot: "house", text: "Order lunch", citations: [], files: [], at: Date.now() - 2 * 86_400_000 };
	a.waiting.set(old.id, JSON.stringify(old));
	says(a);
	const app = await open("../App.tsx", { modules: a.modules });
	const write = async (text: string) => {
		await app.type("id:composer-input", text);
		await app.press("id:send");
		await app.waitFor(text);
	};
	await write("First");
	await write("Second");
	await write("Bad");
	await app.waitUntil(() => app.texts().filter((text) => text === "Waiting to Send").length === 3);
	expect([...a.waiting.values()].map((text) => JSON.parse(text).text)).toEqual(["Order lunch", "First", "Second", "Bad"]);
	expect(got).toEqual([]);

	// One is taken out to change it.
	await app.type("id:composer-input", "Fourth");
	await app.press("label:Second, Waiting to Send");
	await app.press("id:queued-edit");
	await app.waitUntil(() => app.value("id:composer-input") === "Second\nFourth");
	expect(a.waiting.size).toBe(3);
	// Reading the status again brings nothing back.
	s.set({ lastSeen: 2 });
	await app.type("id:composer-input", ", then third");
	await app.press("id:send");
	await app.waitUntil(() => a.waiting.size === 4);

	s.set({ reach: "connected" });
	await app.waitUntil(() => got.filter((m) => m.type === "submit").length === 3);
	expect(got.filter((m) => m.type === "submit").map((m) => m.text)).toEqual(["First", "Bad", "Second\nFourth, then third"]);
	// The refused one says why, and the old one asks first.
	await app.waitFor("Not sent: Too much");
	await app.waitUntil(() => a.waiting.size === 2 && !app.texts().includes("Waiting to Send"));
	expect(app.texts().some((text) => text.startsWith("Written"))).toBe(true);
	await app.press("id:queued-send >> nth=0");
	await app.waitUntil(() => got.some((m) => m.text === "Order lunch" && m.id === "submit-old"));
	a.close();
});

test("a message the connection ended on is sent again under its own ID", async () => {
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, member);
	says(a);
	const got = reachable(a, s);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const answers = native["Agent.spaceSend"];
	const lost: string[] = [];
	native["Agent.spaceSend"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: { type: string } };
		if (m.command?.type !== "submit" || lost.length > 0) return (answers as (message: string) => void)(message);
		lost.push(m.requestId);
	};
	const app = await open("../App.tsx", { modules: a.modules });
	await app.type("id:composer-input", "Are you there?");
	await app.press("id:send");
	await app.waitUntil(() => lost.length === 1);
	s.set({ reach: "unreachable" });
	a.push({ type: "space-gone" });
	await app.waitFor("Waiting to Send");
	s.set({ reach: "connected" });
	await app.waitUntil(() => got.length === 1);
	expect(got[0]!.id).toBe(lost[0]!);
	await app.waitUntil(() => a.waiting.size === 0 && !app.texts().includes("Waiting to Send"));
	// The Thread's own takes the place of the one that waited.
	await app.waitUntil(() => app.texts().filter((text) => text === "Are you there?").length === 1);
	a.close();
});

const list = { id: "p1", botId: "house", title: "Groceries", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1, summary: "2 left", pin: { order: 0, size: "medium" }, model: { items: [{ id: "i1", text: "Oat milk", done: false }, { id: "i2", text: "Rice", done: false }], loud: false }, views: { card: { Stack: [
	{ List: { each: "$.items", row: { Check: { value: "$.done", label: "$.text", action: { run: "toggle", args: { id: "$.id" } } } } } },
	{ Toggle: { value: "$.loud", label: "Loud", action: { run: "loud" } } },
	{ TextField: { placeholder: "Add an item", action: { run: "add" } } },
] } } };

test("taps on a page wait drawn as done, are taken back or replaced, and go with their time", async () => {
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, { ...member, reach: "unreachable" });
	const got: Record<string, unknown>[] = [];
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceSend"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: Record<string, unknown> };
		if (!m.command) return;
		if (s.status.reach !== "connected") throw new Error("Your server can't be reached.");
		if (m.command.type === "act") got.push(m.command);
		const refused = (m.command.args as { value?: string } | undefined)?.value === "Eggs";
		a.push({ type: "reply", requestId: m.requestId, ok: !refused, ...(refused ? { error: "That page is archived" } : {}) });
	};
	says(a, { artifacts: [list] });
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:about-bot");
	await app.press("id:place-board");
	const waits = () => [...a.waiting.values()].map((text) => JSON.parse(text) as { action: string; base: object; extra: object });
	await app.press("label:Oat milk");
	await app.waitFor("1 change waiting to send");
	expect(app.count("id:tap-waiting")).toBe(1);
	// Again takes it back.
	await app.press("label:Oat milk");
	await app.waitUntil(() => waits().length === 0 && app.count("id:tap-waiting") === 0);
	await app.press("label:Rice");
	await app.press("label:Loud");
	await app.press("label:Loud");
	await app.press("label:Loud");
	await app.type("label:Add an item", "Eggs");
	await app.keyboard.press("enter");
	await app.waitFor("3 changes waiting to send");
	expect(waits().map(({ action, base, extra }) => ({ action, base, extra }))).toEqual([
		{ action: "toggle", base: { id: "i2" }, extra: {} },
		{ action: "loud", base: {}, extra: { value: true } },
		{ action: "add", base: {}, extra: { value: "Eggs", text: "Eggs" } },
	]);
	s.set({ reach: "connected" });
	await app.waitUntil(() => got.length === 3 && a.waiting.size === 0, { timeout: 8000 });
	expect(got.map((m) => m.action)).toEqual(["toggle", "loud", "add"]);
	expect(got.every((m) => typeof m.at === "number")).toBe(true);
	await app.waitFor("That page is archived");
	a.close();
});

test("a note written and edited without a connection waits once, and is saved from the version it began from", async () => {
	const at = Math.floor(Date.now() / 1000) - 60;
	const a = agent({ deepseek: true }, []);
	const s = inSpaceOf(a, { ...member, reach: "unreachable" });
	const saves: Record<string, unknown>[] = [];
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceSend"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: Record<string, unknown> };
		if (!m.command) return;
		const { type } = m.command;
		const there = s.status.reach === "connected";
		if (!there && type !== "notes" && type !== "note") throw new Error("Your server can't be reached.");
		if (type === "note-save") saves.push(m.command);
		const result = type === "notes" ? [{ id: "n1", title: "Kyoto", excerpt: "Book it", tags: [], mtime: 1, version: "v1" }] : type === "note" ? { title: "Kyoto", body: "Book it", tags: [], version: "v1" } : { id: "n1", version: "v2" };
		a.push({ type: "reply", requestId: m.requestId, ok: true, result, ...(there ? {} : { copiedAt: at }) });
	};
	says(a);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:about-bot");
	await app.press("Notes");
	for (const more of [" now", " today"]) {
		await app.press("text:/^Kyoto$/");
		await app.waitFor("id:note-reader");
		await app.press("id:note-mode");
		await app.type("id:note-body", more);
		await app.press("id:save-note");
		await app.waitFor("text:/Waiting to Send/");
	}
	const kept = [...a.waiting.values()].map((text) => JSON.parse(text) as Record<string, unknown>);
	expect(kept.length).toBe(1);
	expect(kept[0]).toMatchObject({ kind: "note", note: "n1", body: "Book it now today", version: "v1", fresh: false });
	s.set({ reach: "connected" });
	await app.waitUntil(() => a.waiting.size === 0);
	expect(saves).toMatchObject([{ id: "n1", body: "Book it now today", version: "v1", waited: true }]);
	await app.waitFor("text:/Waiting to Send/", { state: "gone" });
	a.close();
});
