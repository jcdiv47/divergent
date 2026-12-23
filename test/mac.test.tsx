// What only the Mac has: servers and hosts, the shell, webhooks, backups, Keep Running and Quick Ask.
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

const mcpState = {
	...state,
	mcp: [
		{ id: "memos01", name: "Memos", kind: "http", url: "http://192.168.1.2:9030/mcp", command: null, args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "online", error: null, toolCount: 2, tools: [{ name: "memo_list_memos", title: "List memos", readOnly: true }, { name: "memo_create_memo", title: null, readOnly: false }], hasToken: true, plainHttp: true },
		{ id: "files0001", name: "Files", kind: "stdio", url: null, command: "/opt/homebrew/bin/files-mcp", args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "offline", error: "The connection closed.", toolCount: 3, tools: [], hasToken: false, plainHttp: false },
	],
};

test("MCP Servers lists servers with their state, and an editor saves a policy with authentication", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, mcpState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "mcp-save" ? { id: "memos01" } : m.type === "mcp-reconnect" ? null : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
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
	await app.press("Allow");
	await app.press("id:mcp-save");
	await app.waitFor("id:mcp-editor", { state: "gone" });
	const save = a.sent.find((m) => m.includes('"type":"mcp-save"'));
	expect(save !== undefined && save.includes('"policy":"allow"') && save.includes('"authenticated":true')).toBe(true);
	// The stand-in device is an iPhone, which adds remote servers only (a Mac offers Local Program too).
	await app.press("id:add-mcp");
	await app.waitFor("New MCP Server");
	await app.press("id:mcp-save");
	await app.waitFor("Give the server a name.");
	a.close();
});

test("SSH Hosts on the Mac: a pasted destination splits into fields, Save authenticates, Test Connection reports", async () => {
	const host = { id: "nas0000001", alias: "nas", user: "sam", port: 2222, policy: "read", rev: 1 };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [host] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) =>
		m.type === "ssh-save" ? { id: "x" } : m.type === "ssh-test" ? { ok: false, message: "The Mac doesn't trust nas's host key.", rev: 1 } : undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("SSH Hosts");
	await app.waitFor("sam@nas:2222 · Read Only");
	await app.press("id:ssh-nas0000001");
	await app.press("id:ssh-test");
	await app.waitFor("The Mac doesn't trust nas's host key.");
	await app.press("Done");
	await app.press("id:add-ssh");
	await app.waitFor("New SSH Host");
	await app.type("id:ssh-alias", "pi@studio.local:2200");
	await app.press("id:ssh-save");
	await app.waitFor("Split the host into SSH fields first, then review them.");
	await app.press("id:ssh-split");
	await app.press("Allow");
	await app.press("id:ssh-save");
	await app.waitFor("id:ssh-editor", { state: "gone" });
	const save = a.sent.find((m) => m.includes('"type":"ssh-save"'));
	expect(save !== undefined && save.includes('"alias":"studio.local"') && save.includes('"user":"pi"') && save.includes('"port":"2200"') && save.includes('"policy":"allow"') && save.includes('"authenticated":true')).toBe(true);
	expect(a.sent.some((m) => m.includes('"type":"approve-ssh-host"') && m.includes('"port":2200'))).toBe(true);
	a.close();
});

test("the Mac's local shell is set up with a dedicated account, shown the helper's command, then enabled and disabled", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: { enabled: false, user: null } }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("This Mac's Tools");
	await app.type("id:shell-user", "divergent");
	await app.press("id:shell-setup");
	await app.waitFor("./divergent-shell --app-uid 501");
	await app.press("id:shell-enable");
	await app.waitFor("On · divergent");
	await app.press("id:shell-disable");
	await app.waitFor("id:shell-setup");
	expect(a.sent.some((m) => m.includes('"type":"shell-setup"') && m.includes("divergent"))).toBe(true);
	a.close();
});

test("Mac webhooks show the signing key once; backups show the recovery code once, back up now, and stage a restore", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Webhooks");
	await app.press("id:webhooks-enable");
	await app.waitFor("a".repeat(64));
	await app.waitFor("text:http://127.0.0.1:8790/hooks/<source>");
	await app.press("Backups");
	await app.press("id:backups-enable");
	await app.waitFor("ABCD-EFGH-JKMN-PQRS");
	// By default apart from the vault, which is in the app's own directory.
	await app.waitUntil(() => app.texts().includes("/Users/ana/Divergent Backups"));
	await app.press("id:backups-saved");
	await app.waitFor("ABCD-EFGH-JKMN-PQRS", { state: "gone" });
	await app.press("id:backups-now");
	await app.waitFor("Last backup just now");
	await app.type("id:restore-file", "/tmp/b/x.divergentbackup");
	await app.type("id:restore-code", "ABCD-EFGH");
	await app.type("id:restore-vault", "/tmp/restored");
	app.onDialog((dialog) => (dialog.title === "Restore this backup?" ? "Restore" : null));
	await app.press("id:restore");
	await app.waitFor("A restore is ready");
	a.close();
});

test("Mac Running and Keys turns on Keep Running, which replaces Open at Login; Quick Ask asks the primary bot", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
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
	await app.type("id:quick-ask-input", "What's on today?");
	await app.press("id:quick-ask-send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"submit"') && m.includes('"source":"quick-ask"') && m.includes("What's on today?")));
	await app.waitUntil(() => !app.windowIds().includes("quick-ask"));
	a.close();
});

test("Quick Ask asks the primary bot, whichever one the window shows", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots], () => ({}), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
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
	const a = agent({ deepseek: true }, [{ type: "ready" }, view], (m) => (m.type === "mcp-save" ? { id: "memos01" } : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", height: 1600, modules: a.modules });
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
