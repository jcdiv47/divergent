// Settings on the Mac: servers and hosts, the shell, webhooks, backups, Keep Running and Quick Ask.
import { expect, open, test } from "nsh/test";
import { inSpace, agent, state, twoBots } from "./agent";

const mcpState = {
	...state,
	mcp: [
		{ id: "memos01", name: "Memos", kind: "http", url: "http://192.168.1.2:9030/mcp", command: null, args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "online", error: null, toolCount: 2, tools: [{ name: "memo_list_memos", title: "List memos", readOnly: true }, { name: "memo_create_memo", title: null, readOnly: false }], hasToken: true, plainHttp: true },
		{ id: "files0001", name: "Files", kind: "stdio", url: null, command: "/opt/homebrew/bin/files-mcp", args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "offline", error: "The connection closed.", toolCount: 3, tools: [], hasToken: false, plainHttp: false },
	],
};

test("MCP Servers lists servers with their state, and an editor saves a policy with authentication", async () => {
	const a = agent({ deepseek: true }, [mcpState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "mcp-save" ? { id: "memos01" } : m.type === "mcp-reconnect" ? null : undefined));
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("MCP Servers");
	await app.waitFor("Memos");
	await app.waitFor("Offline");
	await app.press("id:mcp-reconnect");
	expect(a.sent.some((m) => m.includes('"type":"mcp-reconnect"'))).toBe(true);
	await app.press("id:mcp-memos01");
	await app.waitFor("Connected · 2 tools");
	await app.waitFor("Plain HTTP: the token travels unencrypted on your network.");
	await app.press("id:mcp-tools");
	await app.waitFor("List memos");
	await app.waitFor("Write");
	await app.press("Go Ahead");
	await app.press("id:mcp-save");
	await app.waitFor("id:mcp-editor", { state: "gone" });
	const save = a.sent.find((m) => m.includes('"type":"mcp-save"'));
	expect(save !== undefined && save.includes('"policy":"allow"') && save.includes('"authenticated":true')).toBe(true);
	await app.press("id:add-mcp");
	await app.waitFor("New MCP Server");
	await app.press("id:mcp-save");
	await app.waitFor("Give the server a name.");
	a.close();
});

test("a local server's editor names each of its fields, those of several lines too, and has one row for each way to ask", async () => {
	const a = agent({ deepseek: true }, [mcpState, { type: "thread", items: [], hasEarlier: false }], undefined, "mac");
	const app = await open("./everything.tsx", { width: 1180, height: 1600, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("MCP Servers");
	await app.press("id:mcp-files0001");
	for (const label of ["Program", "Arguments, one per line", "Key references, one per line", "Before Changing Anything"]) await app.waitFor(`text:${label}`);
	expect(app.accessibility("id:policy-ask")?.selected).toBe(true);
	await app.press("id:policy-review");
	expect(app.accessibility("id:policy-review")?.selected).toBe(true);
	expect(app.accessibility("id:policy-ask")?.selected).toBe(false);
	a.close();
});

test("SSH Hosts: a pasted destination splits into fields, Save trusts the fingerprint that was shown, Test Connection reports", async () => {
	const host = { id: "nas0000001", alias: "nas", user: "sam", port: 2222, fingerprint: "SHA256:nas", policy: "read", rev: 1 };
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [host] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) =>
		m.type === "ssh-save" ? { id: "x" } : m.type === "ssh-look" ? { publicKey: "ssh-ed25519 OURS divergent", hostKey: "ssh-ed25519 THEIRS", fingerprint: "SHA256:theirs" } : m.type === "ssh-test" ? { ok: false, message: "nas refused the login.", rev: 1 } : undefined, "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("SSH Hosts");
	await app.waitFor("sam@nas:2222 · Read Only");
	await app.press("id:ssh-nas0000001");
	await app.waitFor("SHA256:nas");
	await app.waitFor("ssh-ed25519 OURS divergent");
	await app.press("id:ssh-test");
	await app.waitFor("nas refused the login.");
	await app.press("Done");
	await app.press("id:add-ssh");
	await app.waitFor("New SSH Host");
	await app.type("id:ssh-alias", "pi@studio.local:2200");
	await app.press("id:ssh-save");
	await app.waitFor("Split the host into SSH fields first, then review them.");
	await app.press("id:ssh-split");
	await app.press("Go Ahead");
	// The first Save only shows whose key it would trust.
	await app.press("id:ssh-save");
	await app.waitFor("SHA256:theirs");
	await app.waitFor("Compare the fingerprint with the host's own, then save.");
	expect(a.sent.some((m) => m.includes('"type":"ssh-save"'))).toBe(false);
	await app.press("id:ssh-save");
	await app.waitFor("id:ssh-editor", { state: "gone" });
	const save = a.sent.find((m) => m.includes('"type":"ssh-save"'));
	expect(save !== undefined && save.includes('"alias":"studio.local"') && save.includes('"user":"pi"') && save.includes('"port":"2200"') && save.includes('"hostKey":"ssh-ed25519 THEIRS"') && save.includes('"policy":"allow"') && save.includes('"authenticated":true')).toBe(true);
	a.close();
});

test("Running on the Mac turns on Keep Running, which replaces Open at Login; Quick Ask asks the primary bot", async () => {
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Running");
	await app.waitFor("id:on-this-mac");
	await app.waitFor("Opens Divergent when you log in.");
	app.onDialog((dialog) => (dialog.title === "Turn on Keep Running?" ? "Turn On and Restart" : null));
	await app.press("id:keep-running");
	await app.waitFor("Keep Running already starts Divergent at login.");
	expect(app.quit()).toBe(false);
	await app.press("Quick Ask and Shortcuts");
	await app.waitFor("⌥⌘J opens Quick Ask from any app.");
	await app.press("id:open-quick-ask");
	await app.waitUntil(() => app.windowIds().includes("quick-ask"));
	await app.waitFor("Ask Jarvis");
	// The message of the window behind goes as this one opens.
	await app.waitUntil(() => !app.texts().includes("Keep Running is on"));
	await app.type("id:quick-ask-input", "What's on today?");
	await app.press("id:quick-ask-send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"submit"') && m.includes('"source":"quick-ask"') && m.includes("What's on today?")));
	await app.waitUntil(() => !app.windowIds().includes("quick-ask"));
	a.close();
});

test("a message leaves with the window it was shown in, and never covers Quick Ask's Send", async () => {
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules, clock: {} });
	await app.press("id:nav-settings");
	await app.press("Running");
	await app.waitFor("id:on-this-mac");
	app.onDialog((dialog) => (dialog.title === "Turn on Keep Running?" ? "Turn On and Restart" : null));
	await app.press("id:keep-running");
	await app.waitFor("Keep Running is on");
	await app.press("Quick Ask and Shortcuts");
	await app.waitFor("id:open-quick-ask");
	app.clock!.pause();
	await app.press("id:open-quick-ask");
	await app.type("id:quick-ask-input", "What's on today?");
	// Sooner than the message is gone.
	await app.clock!.runFor(50);
	expect(app.shows("Keep Running is on")).toBe(true);
	await app.press("id:quick-ask-send");
	await app.waitUntil(() => a.sent.some((m) => m.includes("What's on today?")));
	app.clock!.resume();
	await app.waitUntil(() => !app.shows("Keep Running is on"));
	a.close();
});

test("Quick Ask asks the primary bot, whichever one the window shows", async () => {
	const a = agent({ deepseek: true }, [twoBots], () => ({}), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:bot-homelab");
	await app.waitFor("text:/Message Homelab/");
	await app.press("id:nav-settings");
	await app.press("Quick Ask and Shortcuts");
	await app.press("id:open-quick-ask");
	await app.waitUntil(() => app.windowIds().includes("quick-ask"));
	await app.waitFor("Ask Jarvis");
	await app.type("id:quick-ask-input", "What's on today?");
	await app.press("id:quick-ask-send");
	const asked = () => a.sent.map((m) => JSON.parse(m) as { botId?: string }).find((m) => JSON.stringify(m).includes("What's on today?"));
	await app.waitUntil(() => asked() !== undefined);
	expect(asked()!.botId).toBe("jarvis");
	// Asking turned nothing in the window.
	await app.waitFor("text:/Message Homelab/");
	a.close();
});

test("a server is every bot's, or only the ones chosen in its editor; the lists say which", async () => {
	const limited = { ...mcpState.mcp[1]!, bots: ["homelab"] };
	const view = { ...twoBots, mcp: [mcpState.mcp[0], limited], ssh: [{ id: "nas0000001", alias: "nas", user: null, port: null, policy: "ask", bots: [], rev: 1 }] };
	const a = agent({ deepseek: true }, [view], (m) => (m.type === "mcp-save" ? { id: "memos01" } : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", height: 1600, modules: a.modules });
	const saved = () => a.sent.map((m) => JSON.parse(m) as { type: string; server?: { bots: unknown }; authenticated?: boolean }).filter((m) => m.type === "mcp-save");
	await app.press("id:nav-settings");
	await app.press("SSH Hosts");
	await app.waitFor("text:/no bots/");
	// The page of a bot left out names what it can't use.
	await app.press("id:about-bot");
	await app.waitFor("The same for every bot, except for Files, nas (limited to other bots)");
	await app.press("MCP Servers");
	await app.waitFor("text:/Homelab only/");
	await app.press("id:mcp-memos01");
	await app.waitFor("Every bot can use it, the ones you make later too.");
	// Limiting it starts from everyone, and is saved with the rest, after authentication.
	await app.press("Chosen Bots");
	await app.press("id:allowed-jarvis");
	await app.press("id:mcp-save");
	await app.waitFor("id:mcp-editor", { state: "gone" });
	expect(saved()).toMatchObject([{ authenticated: true, server: { bots: ["homelab"] } }]);
	await app.press("id:mcp-files0001");
	await app.press("id:allowed-homelab");
	await app.waitFor("No bot can use it until you choose one.");
	await app.press("All Bots");
	await app.press("id:mcp-save");
	await app.waitFor("id:mcp-editor", { state: "gone" });
	expect(saved()[1]!.server!.bots).toBe(null);
	a.close();
});

test("Webhooks: the page is there where they are available, and shows a new key once", async () => {
	const webhooks = { port: 8790, space: "s0123456789", on: false };
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [], webhooks }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "webhooks-set" ? (m.on ? { key: "c0ffee" } : {}) : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Webhooks");
	await app.press("id:webhooks-on");
	a.push({ ...state, mcp: [], ssh: [], webhooks: { ...webhooks, on: true } });
	await app.waitFor("text:http://127.0.0.1:8790/hooks/s0123456789/");
	await app.waitFor("c0ffee");
	await app.press("id:webhooks-copy-key");
	await app.waitUntil(() => a.system.some((call) => call.name === "copySecret" && call.args[0] === "c0ffee"));
	const sent = a.sent.map((m) => JSON.parse(m) as { type: string; on?: boolean; authenticated?: boolean }).filter((m) => m.type === "webhooks-set");
	expect(sent.length === 1 && sent[0]!.on === true && sent[0]!.authenticated === true).toBe(true);
	// Another look at the page doesn't bring the key back.
	await app.press("SSH Hosts");
	await app.press("Webhooks");
	await app.waitFor("id:webhooks-off");
	await app.waitFor("id:webhooks-key", { state: "gone" });
	// Where the administrator turned them off for everybody, there is no such page.
	a.push({ ...state, mcp: [], ssh: [], webhooks: null });
	await app.waitFor("id:webhooks-off", { state: "gone" });
	a.close();
});

test("While You're Away: a mandate starts with authentication, shows until when, and ends without", async () => {
	const shown = (away: object | null) => ({ ...state, mcp: [], ssh: [], away });
	const a = agent({ deepseek: true }, [shown(null), { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "away" || m.type === "away-end" ? {} : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("While You're Away");
	await app.type("id:away-text", "Handle bookings");
	await app.press("3 Hours");
	await app.press("$5");
	await app.press("id:away-start");
	const sent = () => a.sent.map((m) => JSON.parse(m) as { type: string; text?: string; until?: number; capUsd?: number; authenticated?: boolean });
	await app.waitUntil(() => sent().some((m) => m.type === "away"));
	const away = sent().find((m) => m.type === "away")!;
	expect(away.text === "Handle bookings" && away.capUsd === 5 && away.authenticated === true && Math.abs(away.until! - Date.now() - 3 * 3_600_000) < 60_000).toBe(true);
	a.push(shown({ text: "Handle bookings", until: away.until, capUsd: 5 }));
	await app.waitFor("id:away-mandate");
	await app.waitFor("Ends when your bots have spent $5.");
	await app.press("id:away-end");
	await app.waitUntil(() => sent().some((m) => m.type === "away-end" && m.authenticated !== true));
	a.push(shown(null));
	await app.waitFor("id:away-text");
	a.close();
});

test("Spending: a daily limit is chosen or typed, and a routine its limit paused is raised and resumed", async () => {
	const month = new Date().getFullYear() + "-" + String(new Date().getMonth() + 1).padStart(2, "0");
	const routine = (more: object) => ({ id: "r1", botId: "jarvis", name: "Brief", schedule: "Daily", status: "enabled", action: { kind: "run", instruction: "x" }, delivery: "direct", runs: 1, trigger: { kind: "every", every: "1d" }, ...more });
	const shown = (dailyUsd: number | null, today = 0.5) => ({ ...state, mcp: [], ssh: [], spending: { today, month: 12.345, dailyUsd, routineUsd: 5 }, routines: [routine({ id: "r2", name: "A brief", month: { key: month, usd: 1.5 } }), routine({ status: "paused", month: { key: month, usd: 5.1, reached: true } }), routine({ id: "r3", name: "Stretch", action: { kind: "notify", text: "x" } })] });
	const a = agent({ deepseek: true }, [shown(null), { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "limits-save" || m.type === "routine" ? {} : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	const sent = (type: string) => a.sent.map((m) => JSON.parse(m) as { type: string; command?: { type: string } }).map((m) => (m.command ?? m) as { type: string; [key: string]: unknown }).filter((m) => m.type === type);
	await app.press("id:nav-settings");
	await app.press("Spending");
	await app.waitFor("$12.35");
	await app.press("id:daily-limit");
	await app.waitUntil(() => sent("limits-save").at(-1)?.dailyUsd === 2);
	a.push(shown(2, 2.2));
	await app.waitFor("Reached. Routines are skipped until tomorrow");
	await app.press("Other…");
	await app.type("id:daily-other", "7.5");
	await app.press("id:daily-other-save");
	await app.waitUntil(() => sent("limits-save").at(-1)?.dailyUsd === 7.5);
	await app.waitFor("$1.50 of $5 this month");
	expect(app.count("text:Stretch")).toBe(0);
	await app.press("id:limit-r1");
	await app.type("id:limit-amount-r1", "10");
	await app.press("id:limit-amount-r1-save");
	await app.waitUntil(() => sent("routine").some((m) => m.op === "limit" && m.capUsd === 10 && m.id === "r1"));
	a.close();
});

test("Share for Routines: this device's switch authenticates, shares at once, and says when it last did", async () => {
	const tools = ["calendar_list", "location_current"];
	const shown = (more: object) => ({ ...state, mcp: [], ssh: [], served: { [inSpace.deviceId]: tools, other: ["reminders_list"] }, ...more });
	const a = agent({ deepseek: true }, [shown({}), { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "share-save" ? {} : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Tools");
	await app.waitFor("id:share-calendar");
	await app.waitFor("id:share-location");
	expect(app.count("id:share-reminders")).toBe(0);
	await app.press("id:share-calendar");
	await app.waitUntil(() => a.system.some((call) => call.name === "spaceShare"));
	const sent = a.sent.map((m) => JSON.parse(m) as { type: string; group?: string; on?: boolean; authenticated?: boolean }).find((m) => m.type === "share-save")!;
	expect(sent.group === "calendar" && sent.on === true && sent.authenticated === true).toBe(true);
	a.push(shown({ sharing: { [inSpace.deviceId]: ["calendar"] }, shared: { [inSpace.deviceId]: { calendar: new Date().setHours(9, 5) } } }));
	await app.waitFor("text:Last shared: Today, 9:05 AM");
	a.close();
});

test("Alarms: a phone's group is off until it is turned on, and has no choice of asking", async () => {
	const shown = (on: boolean) => ({ ...state, mcp: [], ssh: [], served: { [inSpace.deviceId]: ["alarms_list", "alarms_set", "alarms_cancel"] }, toolGroups: { calendar: true, reminders: true, alarms: on } });
	const a = agent({ deepseek: true }, [shown(false), { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "tools-save" ? {} : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Tools");
	await app.press("id:tools-alarms-on");
	const sent = () => a.sent.map((m) => JSON.parse(m) as { type: string; group?: string; on?: boolean; authenticated?: boolean }).find((m) => m.type === "tools-save");
	await app.waitUntil(() => sent() !== undefined);
	expect(sent()!.group === "alarms" && sent()!.on === true && sent()!.authenticated === true).toBe(true);
	a.push(shown(true));
	await app.waitFor("Bots set and cancel alarms on this phone or tablet. They always ask you first.");
	expect(app.count("text:Always Ask Me")).toBe(0);
	a.close();
});

test("what the administrator shares says so, and only what bots may do with it can be changed", async () => {
	const lab = { ...mcpState.mcp[1]!, id: "shared0123456789", name: "Lab", url: "https://lab.example.com/mcp", bots: null, shared: true };
	const nas = { id: "shared9876543210", alias: "nas", user: "bots", port: null, fingerprint: "SHA256:x", policy: "ask", bots: null, rev: 1, shared: { readOnly: false } };
	const a = agent({ deepseek: true }, [{ ...twoBots, mcp: [lab], ssh: [nas] }], (m) => (m.type === "mcp-save" || m.type === "ssh-save" ? { id: "x" } : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", height: 1600, modules: a.modules });
	const sent = (type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown> & { type: string }).filter((m) => m.type === type);
	await app.press("id:nav-settings");
	await app.press("MCP Servers");
	await app.waitFor("text:/Set by your administrator/");
	await app.press("id:mcp-shared0123456789");
	await app.waitFor("id:mcp-fixed");
	for (const id of ["mcp-url", "mcp-token", "mcp-remove"]) await app.waitFor(`id:${id}`, { state: "gone" });
	await app.press("Go Ahead");
	await app.press("id:mcp-save");
	await app.waitFor("id:mcp-editor", { state: "gone" });
	expect(sent("mcp-save")).toMatchObject([{ op: "edit", server: { id: lab.id, policy: "allow" } }]);
	expect("url" in (sent("mcp-save")[0]!.server as object)).toBe(false);
	await app.press("SSH Hosts");
	await app.press("id:ssh-shared9876543210");
	await app.waitFor("id:ssh-fixed");
	for (const id of ["ssh-alias", "ssh-key", "ssh-look", "ssh-remove"]) await app.waitFor(`id:${id}`, { state: "gone" });
	await app.press("Ask If Unsure");
	await app.press("id:ssh-save");
	await app.waitFor("id:ssh-editor", { state: "gone" });
	expect(sent("ssh-save")).toMatchObject([{ op: "edit", host: { id: nas.id, policy: "review" } }]);
	// A shared host's key isn't the space's, so that one isn't asked for.
	expect(sent("ssh-look")).toEqual([]);
	a.close();
});
