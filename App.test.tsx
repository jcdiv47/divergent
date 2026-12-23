// The app's main flows headless, with the native module replaced by a scripted agent.
import { expect, open, test } from "nsh/test";
import { plainStart } from "./src/format";

const device = { kind: "phone", platform: "ios", simulator: true, dataDir: "/Users/ana/Library/Application Support/dev.divergent.app/tenants/me", vaultDir: "/tmp/vault", defaultVault: "/tmp/vault" };

function agent(keys: Record<string, boolean>, messages: unknown[], replies?: (message: { type: string; [key: string]: unknown }) => unknown, kind = "phone") {
	const queue: string[] = messages.map((m) => JSON.stringify(m));

	const sent: string[] = [];
	/** Each language the native side was told the app shows. */
	const languages: string[] = [];
	const shell: { enabled: boolean; user: string | null; uid: number | null } = { enabled: false, user: null, uid: null };
	const hooks: { enabled: boolean; port: number | null; listening: boolean; error: string | null } = { enabled: false, port: null, listening: false, error: null };
	const backup: Record<string, unknown> = { enabled: false, folder: null, lastAt: null, lastFile: null, lastError: null, running: false, restoreStaged: false };
	const loginState = { available: true, keepRunning: false, managed: true };
	let closed = false;
	/** What the kit calls received, to check that no key ever reaches the UI. */
	const kitCalls: { name: string; args: unknown[] }[] = [];
	const relay = { address: null as string | null, token: false };
	const hubState = { role: "hub", name: "Studio", tunnel: "running", error: null, paired: [{ id: "d1", name: "Old iPad", platform: "ios", pairedAt: 1, connected: true }] as { id: string; name: string; platform: string; pairedAt: number; connected: boolean }[] };
	const pairing = { state: "none", polls: 0 };
	const link = { paired: false, joining: "none", polls: 0, reachable: true };
	return {
		sent,
		languages,
		kitCalls,
		/** Delivers a message as if the native side sent it. */
		push(message: unknown) {
			queue.push(JSON.stringify(message));
		},
		/** Lets the test end: the channel stops waiting for replies. */
		close() {
			closed = true;
		},
		modules: {
			"divergent-native": {
				"Agent.start": { ...device, kind, platform: kind === "mac" ? "macos" : "ios" },
				"Agent.keys": keys,
				"Agent.setLanguage": (language: string) => void languages.push(language),
				"Agent.send": (message: string) => {
					sent.push(message);
					const m = JSON.parse(message) as { type: string; requestId?: string; command?: { type: string }; [key: string]: unknown };
					const result = replies?.(m.type === "bot-request" ? (m.command as never) : m);
					if (result !== undefined && m.requestId) {
						queue.push(JSON.stringify({ type: "reply", requestId: m.requestId, ok: true, result }));
					}
					return undefined;
				},
				"Agent.next": () => {
					if (queue.length > 0) return queue.splice(0);
					if (replies === undefined || closed) return new Promise(() => {});
					// Replies may still come: look again shortly (empty batches are fine).
					return new Promise<string[]>((resolve) => setTimeout(() => resolve(queue.splice(0)), 40));
				},
				// Authentication passes; the message goes as `send` would, marked authenticated.
				"Agent.confirm": async (message: string) => {
					const m = JSON.parse(message) as { type: string; requestId?: string; [key: string]: unknown };
					sent.push(JSON.stringify({ ...m, authenticated: true }));
					const result = replies?.(m.type === "bot-request" ? (m.command as never) : m);
					if (result !== undefined && m.requestId) queue.push(JSON.stringify({ type: "reply", requestId: m.requestId, ok: true, result }));
					return true;
				},
				"Agent.approveProgram": async () => undefined,
				"Agent.shellStatus": () => ({ ...shell }),
				"Agent.webhooksStatus": () => ({ ...hooks }),
				"Agent.webhooksEnable": async (port: number) => {
					Object.assign(hooks, { enabled: true, port, listening: true });
					return { key: "a".repeat(64), port };
				},
				"Agent.webhooksDisable": () => {
					Object.assign(hooks, { enabled: false, listening: false });
				},
				"Agent.backupsStatus": () => ({ ...backup }),
				"Agent.backupsEnable": async (folder: string) => {
					Object.assign(backup, { enabled: true, folder });
					return { code: "ABCD-EFGH-JKMN-PQRS", folder };
				},
				"Agent.backupsRun": async () => {
					Object.assign(backup, { lastAt: Date.now(), lastFile: "/tmp/b/Divergent 2026-12-20 0300.divergentbackup" });
					return "/tmp/b/Divergent 2026-12-20 0300.divergentbackup";
				},
				"Agent.backupsDisable": () => {
					backup.enabled = false;
				},
				"Agent.backupsRestore": async () => {
					backup.restoreStaged = true;
					return { vaultFiles: 12, datasets: 1 };
				},
				"Agent.shellSetup": (user: string) => {
					sent.push(JSON.stringify({ type: "shell-setup", user }));
					shell.user = user;
					return { user, uid: 502, appUid: 501 };
				},
				"Agent.shellEnable": async () => {
					shell.enabled = true;
					return { user: shell.user, workspace: null };
				},
				"Agent.shellDisable": () => {
					shell.enabled = false;
				},
				"Agent.approveSshHost": async (id: string, host: unknown) => {
					sent.push(JSON.stringify({ type: "approve-ssh-host", id, host }));
				},
				"Agent.loginStatus": () => ({ ...loginState }),
				// Launched by the job already, so turning Keep Running on needs no restart.
				"Agent.keepRunningEnable": () => {
					loginState.keepRunning = true;
					return false;
				},
				"Agent.keepRunningDisable": () => {
					loginState.keepRunning = false;
				},
				"Agent.bringToFront": () => undefined,
				"Agent.showInFinder": async (path: string) => {
					sent.push(JSON.stringify({ type: "show-in-finder", path }));
				},
				"Agent.relayStatus": () => ({ ...relay }),
				"Agent.relaySetAddress": async (address: string) => {
					kitCalls.push({ name: "relaySetAddress", args: [address] });
					relay.address = address || null;
					return { ...relay };
				},
				"Agent.kitDraftedKeys": () => [],
				"Agent.kitForgetDraft": () => undefined,
				"Agent.kitsMade": async () => [],
				"Agent.kitQr": () => "data:image/png;base64,iVBORw0KGgo=",
				"Agent.kitCreate": async (kit: string, days: number) => {
					kitCalls.push({ name: "kitCreate", args: [kit, days] });
					return { id: "AAAAAAAAAAAAAAAAAAAAAA", link: "https://relay.example.com/k/AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0", appLink: "divergent://kit?relay=relay.example.com&id=AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0", pin: "042917", expiresAt: 1_900_000_000, name: "Family setup" };
				},
				"Agent.kitClaim": async (link: string) => {
					kitCalls.push({ name: "kitClaim", args: [link] });
					return { needsPin: true };
				},
				// The native side returns the kit with its key replaced by the provider's name.
				"Agent.kitOpen": async (pin: string) => {
					kitCalls.push({ name: "kitOpen", args: [pin] });
					if (pin !== "042917") throw new Error("This setup link and PIN don't open the kit. Check the PIN, or ask for a new link.");
					return { kit: { format: "divergent.setup-kit", version: 1, name: "Family setup", models: { provider: "openrouter" }, keys: { openrouter: "openrouter" } }, digest: "d1g3st", keys: ["openrouter"] };
				},
				"Agent.kitApply": async (digest: string, id: string) => {
					kitCalls.push({ name: "kitApply", args: [digest, id] });
					queue.push(JSON.stringify({ type: "reply", requestId: id, ok: true, result: { set: ["Models", "Keys: OpenRouter"], waiting: [] } }));
					return { written: ["openrouter"], skipped: [] };
				},
				"Agent.kitDiscard": () => {
					kitCalls.push({ name: "kitDiscard", args: [] });
				},
				"Agent.devicesStatus": () => ({ ...hubState, paired: hubState.paired.map((d) => ({ ...d })) }),
				"Agent.pairStart": async () => {
					kitCalls.push({ name: "pairStart", args: [] });
					pairing.state = "waiting";
					return { link: "divergent://pair?relay=relay.example.com#c2VjcmV0", qr: "data:image/png;base64,iVBORw0KGgo=", expiresIn: 600 };
				},
				// The device arrives on the second poll.
				"Agent.pairStatus": () => {
					pairing.polls += 1;
					if (pairing.state === "waiting" && pairing.polls >= 2) pairing.state = "confirm";
					if (pairing.state === "confirm") return { state: "confirm", name: "Ana's iPhone", platform: "ios", code: "314159" };
					if (pairing.state === "paired") return { state: "paired", name: "Ana's iPhone" };
					return { state: pairing.state, expiresIn: 600 };
				},
				"Agent.pairAccept": async () => {
					kitCalls.push({ name: "pairAccept", args: [] });
					pairing.state = "paired";
					hubState.paired.push({ id: "d2", name: "Ana's iPhone", platform: "ios", pairedAt: 1, connected: false });
					return true;
				},
				"Agent.pairCancel": () => {
					kitCalls.push({ name: "pairCancel", args: [] });
				},
				"Agent.devicesUnpair": async (id: string) => {
					kitCalls.push({ name: "devicesUnpair", args: [id] });
					hubState.paired = hubState.paired.filter((d) => d.id !== id);
					return true;
				},
				"Agent.hubLinkStatus": () => {
					link.polls += 1;
					if (link.joining === "dialing" && link.polls >= 2) link.joining = "confirm";
					else if (link.joining === "confirm" && link.polls >= 4) {
						link.joining = "paired";
						link.paired = true;
					}
					const joining = link.joining === "none" ? null : link.joining === "confirm" ? { state: "confirm", code: "271828" } : link.joining === "paired" ? { state: "paired", hubName: "Studio" } : { state: link.joining };
					return link.paired ? { paired: true, hubName: "Studio", hubId: "h1", reach: "connected", joining } : { paired: false, joining };
				},
				"Agent.connectStart": (code: string) => {
					kitCalls.push({ name: "connectStart", args: [code] });
					link.joining = "dialing";
					link.polls = 0;
				},
				"Agent.connectDone": () => {
					link.joining = "none";
				},
				"Agent.hubConnect": () => undefined,
				"Agent.hubUnpair": async () => {
					kitCalls.push({ name: "hubUnpair", args: [] });
					link.paired = false;
					return { told: link.reachable };
				},
				"Agent.authenticate": async () => true,
				"Agent.removeKey": async () => undefined,
			},
		},
	};
}

const state = {
	type: "state",
	status: "running",
	bots: [{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: false, access: { web: true }, busy: false, folder: "Jarvis" }],
	accessGroups: [{ id: "web", title: "Web Search and Pages", detail: "Search the web and read pages" }],
	handoffs: {},
	keyed: ["deepseek"],
	tiers: { fast: null, smart: null, cheap: null, classifier: null },
	models: { fast: [], smart: [], cheap: [], classifier: [] },
	primaryProvider: "deepseek",
	homeArea: null,
	inactivityDays: 7,
	grants: [],
	tasks: [],
	routines: [],
	artifacts: [],
	approvals: [],
	answeredApprovals: {},
	decisions: [],
	answeredDecisions: {},
	reminders: [],
	vault: { location: "/tmp/vault" },
	blueprints: [],
};

test("without a model key, the Thread offers Set Up Jarvis", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("Set Up Jarvis");
	await app.waitFor("Start Jarvis");
	await app.press("Start Jarvis");
	await app.waitFor("Paste your API key to start.");
});

test("on a device in Simplified Chinese, the welcome screen is in Chinese", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }]);
	const app = await open("./App.tsx", { locale: "zh-Hans-CN", modules: a.modules });
	await app.waitFor("设置 Jarvis");
	await app.waitFor("Jarvis 在这台 iPhone 上运行。选择模型提供商并粘贴密钥。");
	await app.press("启动 Jarvis");
	await app.waitFor("请先粘贴 API 密钥。");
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
	const app = await open("./App.tsx", { modules: a.modules });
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
	const app = await open("./App.tsx", { modules: a.modules });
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
	const app = await open("./App.tsx", { modules: a.modules });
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
	const app = await open("./App.tsx", { modules: a.modules });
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

test("Settings → Vault lists each dataset, and says why one isn't being written", async () => {
	const datasetList = [
		{ name: "spending", title: "Spending", rows: 1204, bytes: 40960, tables: [{ name: "expenses", rows: 1204 }] },
		{ name: "weight", title: "Weight", rows: 0, bytes: 8192, tables: [], problem: "days has no kg column" },
	];
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "vault" ? { location: "/tmp/vault", datasets: "/tmp/data", datasetList, files: 3, bytes: 2048 } : undefined));
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("Places");
	await app.press("id:places-settings");
	await app.press("id:settings-vault");
	await app.waitFor("Spending");
	await app.waitFor("1,204 rows · 40.0 KB");
	await app.waitFor("Not being written: days has no kg column");
	a.close();
});

test("on the Mac, Settings opens in its own window with the categories", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("id:sidebar");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	expect(app.windowIds()).toContain("settings");
	await app.waitFor("Running and Keys");
	await app.press("Appearance");
	await app.waitFor("Automatic");
});

test("Settings → Appearance changes the language at once, with its dates, and keeps the choice", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const messages = [{ type: "ready" }, state, { type: "thread", items: [{ kind: "card", id: "c1", card: { type: "routine-result", routineId: "r1", name: "Brief", text: "All clear.", at } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const a = agent({ deepseek: true }, messages);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	await app.press("Appearance");
	await app.waitFor("Language");
	await app.press("简体中文");
	await app.waitFor("语言");
	await app.waitFor("浅色");
	await app.waitFor("1月5日周一 15:05");
	expect(app.storage().language).toBe("zh");
	await app.press("English");
	await app.waitFor("Light");
	expect(app.storage().language).toBe("en");

	// The next start shows the language chosen, whatever the device's.
	const b = agent({ deepseek: false }, [{ type: "ready" }]);
	const next = await open("./App.tsx", { locale: "en-US", storage: { language: "zh" }, modules: b.modules });
	await next.waitFor("设置 Jarvis");
	const c = agent({ deepseek: false }, [{ type: "ready" }]);
	const english = await open("./App.tsx", { locale: "zh-Hans-CN", storage: { language: "en" }, modules: c.modules });
	await english.waitFor("Set Up Jarvis");
});

/** What an app shown in Simplified Chinese still has in English, on screen or said by screen readers, once `names` (and
 * Apple's and Divergent's own) are taken out. */
function englishIn(app: Awaited<ReturnType<typeof open>>, names: string[] = []): string[] {
	const labels: string[] = [];
	const walk = (node: { label?: string | null; children: unknown[] } | null) => {
		if (node === null) return;
		if (node.label) labels.push(node.label);
		for (const child of node.children) walk(child as { label?: string | null; children: unknown[] });
	};
	walk(app.accessibility());
	const own = ["Jarvis", "Divergent", "iPhone", "iPad", "Mac", "macOS", "Markdown", "App", "MCP", "SSH", "API", "ID", "KB", "CSV", "JSON", "SQLite"];
	const bare = (text: string) => [...names, ...own].sort((a, b) => b.length - a.length).reduce((rest, name) => rest.split(name).join(""), text);
	return [...new Set([...app.texts(), ...labels])].filter((text) => /[A-Za-z]{2,}/.test(bare(text)));
}

/** Opens Settings on a Mac in Simplified Chinese, visits each page by its label, then opens what `then` names on the last
 * one, and fails with the English left on any of them. */
async function chineseSettings(pages: string[], then: { press: string; shows: string }[] = []) {
	const own = {
		mcp: [{ id: "ha", name: "Home Assistant", kind: "http", builtin: null, url: "https://ha.local/mcp", description: "", policy: "ask", enabled: true, status: "online", toolCount: 1, hasToken: true, tools: [{ name: "lights", title: null, readOnly: true }] }],
		ssh: [{ id: "studio", alias: "studio.local", user: "sam", policy: "read", rev: 1 }],
	};
	const vault = { location: "/tmp/vault", datasets: "/tmp/data", files: 3, bytes: 2048, datasetList: [{ name: "lunch", title: "Lunch", rows: 1, bytes: 512, tables: [] }] };
	const memory = { facts: [{ id: "f1", tag: "perishable", until: "2026-01-09", date: "2026-01-05", text: "Peanuts" }], directions: "", revision: "1", skills: [] };
	const answers: Record<string, unknown> = { vault, memory, usage: { models: { "deepseek-chat": { cost: { total: 0.01 }, input: 10, output: 5 } } } };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, ...own }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => answers[m.type], "mac");
	const app = await open("./App.tsx", { platform: "macos", locale: "zh-Hans-CN", modules: a.modules });
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	/** Names, addresses and what the user typed; and the tool groups, which the agent names (DESIGN.md "Language"). */
	const names = [...state.accessGroups.flatMap((g) => [g.title, g.detail]), "OpenAI", "OpenRouter", "DeepSeek", "deepseek-chat", "Brave Search", "Brave", "Amap", "Home Assistant", "lights", "Peanuts", "Lunch", "studio.local", "sam@", "Facts.md", "Directions.md", "Open-Meteo", "Import", "Finder", "divergent-relay token", "divergent-shell", "Webhook", "Shell", "known_hosts", "printf", "Bash", "Bearer <token>", "Token", "token", "Option-Command-J", "Control-C", "Touch ID", "Face ID", "TestFlight", "App Store", "SHA256", "/tmp/vault", "https://ha.local/mcp", "Studio", "Old iPad", "Android", "English"];
	const english = () => englishIn(app, names);
	const left: Record<string, string[]> = {};
	const look = (page: string) => {
		const found = english();
		if (found.length > 0) left[page] = found;
	};
	await app.waitFor("模型密钥");
	look("运行与密钥");
	for (const page of pages) {
		await app.press(`label:${page}`);
		look(page);
	}
	for (const { press, shows } of then) {
		await app.press(press);
		await app.waitFor(shows);
		look(press);
	}
	a.close();
	expect(left).toEqual({});
}

test("Settings in Chinese has no English left: the assistant", () => chineseSettings(["指令", "记忆", "用量与预算"]));
test("Settings in Chinese has no English left: bots", () => chineseSettings(["机器人"], [{ press: "id:new-room", shows: "创建讨论组" }, { press: "id:new-bot", shows: "创建机器人" }]));
test("Settings in Chinese has no English left: the Mac", () => chineseSettings(["资料库", "备份", "这台 Mac 的工具", "设备"], [{ press: "id:kit-make", shows: "制作配置包" }]));
test("Settings in Chinese has no English left: the app", () => chineseSettings(["始终允许", "外观", "通知", "快速提问与快捷键", "更新", "Webhook"]));
test("Settings in Chinese has no English left: Quick Ask and its window", () => chineseSettings(["快速提问与快捷键"], [{ press: "id:open-quick-ask", shows: "回答会显示在对话中。" }]));
test("Settings in Chinese has no English left: a model tier", () => chineseSettings(["个性与模型"], [{ press: "id:tier-fast", shows: "快速档位的模型" }]));
test("Settings in Chinese has no English left: an MCP server", () => chineseSettings(["MCP 服务器"], [{ press: "id:mcp-ha", shows: "写入策略" }]));
test("Settings in Chinese has no English left: an SSH host", () => chineseSettings(["SSH 主机"], [{ press: "id:ssh-studio", shows: "测试连接" }]));

/** The app in Simplified Chinese with everything it can show: what the agent and the user wrote is Chinese too, so any
 * English left is the UI's own. */
function chineseAgent(extra: { state?: Record<string, unknown>; items?: unknown[]; live?: Record<string, unknown> } = {}, kind = "phone", replies: (m: { type: string; [key: string]: unknown }) => unknown = () => undefined) {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const bots = [state.bots[0], { ...state.bots[0], id: "home", name: "管家", folder: "home" }];
	const task = (id: string, status: string, role: string, reports: unknown[] = []) => ({ id, botId: "jarvis", role, tier: "fast", title: `查渡轮${id}`, brief: "查一下渡轮", status, reports, createdAt: at, updatedAt: at + 65_000 });
	const routine = (id: string, status: string, kind: string) => ({ id, botId: "jarvis", name: `简报${id}`, schedule: "每天", status, action: kind === "notify" ? { kind, text: "喝水" } : { kind, instruction: "写简报" }, delivery: "always", nextAt: at, lastOutcome: "正常", runs: 1, trigger: { kind: "cron" } });
	const artifact = (id: string, more: Record<string, unknown> = {}) => ({ id, botId: "jarvis", title: `行李${id}`, icon: "list", status: "active", rev: 2, tainted: true, updatedAt: at, summary: "三件", model: { items: [] }, views: { card: { List: { each: "$.items" } } }, history: [{ rev: 1, at, by: "你", what: "新建" }, { rev: 2, at, by: "你", what: "更改" }], ...more });
	const full = {
		...state,
		bots,
		tasks: [task("1", "running", "researcher"), task("2", "done", "coder", [{ summary: "找到了", status: "done" }]), task("3", "needs_decision", "operator"), task("4", "blocked", "worker"), task("5", "failed", "reader"), task("6", "stopped", "worker"), task("7", "queued", "worker")],
		routines: [routine("1", "enabled", "run"), routine("2", "paused", "notify"), routine("3", "draft", "run")],
		artifacts: [artifact("1", { pin: { order: 1, size: "medium" } }), artifact("2", { status: "archived" }), artifact("3", { pin: { order: 2, size: "small" }, error: "出错" })],
		rooms: [{ id: "r1", name: "家务", members: [{ id: "jarvis", name: "Jarvis" }, { id: "home", name: "管家" }], rev: 1, discussion: { status: "running", round: 2, turns: 3, current: "home", currentName: "管家", endedReason: null } }],
		...extra.state,
	};
	return agent({ deepseek: true }, [{ type: "ready" }, full, { type: "thread", items: extra.items ?? [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null, ...extra.live }], replies, kind);
}
const inChinese = { locale: "zh-Hans-CN", height: 9000 } as const;

test("the Thread in Chinese has no English left: messages and cards", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const step = (id: string, status: string) => ({ id, kind: "tool", label: "查天气", icon: "cloud-sun", status });
	const cards = [
		{ type: "weather", place: "上海", source: "来源", sourceUrl: "", localTime: "2026-01-05T15:05", saved: true, current: { temp: 5, code: 1, label: "晴", wind: 3, feels: 2 }, days: [{ date: "2026-01-05", min: 1, max: 6, code: 1, label: "晴", rain: 10 }] },
		...["1", "2", "3", "4", "5", "6", "7"].map((taskId) => ({ type: "task", taskId })),
		...["1", "2", "3", "gone"].map((routineId) => ({ type: "routine-created", routineId, name: "简报", schedule: "每天", draft: routineId === "3" })),
		{ type: "reminder", routineId: "2", text: "喝水", at },
		{ type: "routine-result", routineId: "1", name: "简报", text: "没事", at },
		{ type: "approval", approvalId: "a1" },
		{ type: "approval", approvalId: "a2" },
		{ type: "approval", approvalId: "a3" },
		{ type: "decision", decisionId: "d1" },
		{ type: "decision", decisionId: "d2" },
		{ type: "direction-suggested", proposalId: "p1", text: "用公制" },
		{ type: "direction-suggested", proposalId: "p2", text: "用公制" },
		...["v1", "v2", "v3", "v4", "v5"].map((reviewId) => ({ type: "directions-review", reviewId, removed: reviewId === "v1" ? [] : ["旧"], added: reviewId === "v1" ? [] : ["新"] })),
		{ type: "vault-conflict", path: "旧文件", copy: "新文件" },
		{ type: "kit-applied", name: "家人", set: ["模型"], waiting: ["密钥"] },
		{ type: "memory", text: "花生", kind: "fact" },
		{ type: "memory", text: "公制", kind: "direction" },
		...["h1", "h2", "none"].flatMap((handoffId) => ["asked", "reply"].map((direction) => ({ type: "handoff", handoffId, direction }))),
	];
	const handoff = { from: "jarvis", to: "home", fromName: "Jarvis", toName: "管家", request: "帮忙", answer: null, at };
	const a = chineseAgent({
		state: {
			approvals: [{ id: "a1", botId: "jarvis", tool: "发信", title: "发一封信", detail: "内容", admin: false, canAlways: true, origin: "user", until: at, createdAt: at }],
			answeredApprovals: { a2: { title: "发信", detail: "", allowed: true }, a3: { title: "发信", detail: "", allowed: false } },
			decisions: [{ id: "d1", botId: "home", question: "哪天？", options: [{ id: "x", label: "周一" }], default: "x", until: at }],
			answeredDecisions: { d1: { question: "哪天？", options: [{ id: "x", label: "周一" }] }, d2: { question: "哪天？", options: [{ id: "x", label: "周一" }] } },
			proposals: { p1: "open", p2: "added" },
			directionsReviews: { v1: "open", v2: "accepted", v3: "kept", v4: "replaced", v5: "secret" },
			handoffs: { h1: { ...handoff, id: "h1", status: "answered" }, h2: { ...handoff, id: "h2", status: "unanswered" } },
		},
		items: [
			{ kind: "user", id: "u1", text: "你好", source: "typed" },
			{ kind: "handoff", id: "f1", from: "home", fromName: "管家", text: "请帮忙" },
			{ kind: "handoff", id: "f2", from: "home", fromName: "家务", text: "", roomId: "r1" },
			{ kind: "answer", id: "n1", steps: [step("1", "done"), step("2", "error"), step("3", "declined")], text: "好的\n\n![行李](artifact:gone)\n\n![行李](artifact:1)" },
			{ kind: "answer", id: "n2", steps: [{ ...step("4", "done"), kind: "thinking" }], text: "好" },
			...cards.map((card, i) => ({ kind: "card", id: `c${i}`, card })),
		],
	});
	const app = await open("./App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("你好");
	// The first row, above, and the last ones: every card is on screen.
	await app.waitFor("已保存指令：公制");
	await app.waitFor("另一个机器人的回复");
	await app.waitFor("管家 在等你处理");
	await app.press("text:3 个步骤 · 1 个失败 · 1 个被拒绝");
	expect(englishIn(app, ["km/h"])).toEqual([]);
	a.close();
});

test("what the agent says shows in the app's language: steps, approvals, schedules, notices and errors", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const say = (key: string, values?: Record<string, unknown>) => ({ key, values });
	const step = (id: string, label: unknown) => ({ id, kind: "tool", label, icon: "globe", status: "done" });
	const weekdays = say("schedule.weekdays", { time: { time: "08:00" } });
	const content = {
		state: {
			routines: [{ id: "1", botId: "jarvis", name: "简报", schedule: say("schedule.days", { days: { list: [{ weekday: 1 }, { weekday: 3 }] }, time: { time: "18:30" } }), status: "enabled", action: { kind: "run", instruction: "写" }, delivery: "direct", lastOutcome: say("outcome.nothing"), runs: 1, trigger: { kind: "cron" } }],
			approvals: [{ id: "a1", botId: "jarvis", tool: "vault_remove_rows", title: say("dataset.delete.other", { count: 12, title: "花费", table: "expenses" }), detail: { lines: ["2026-01-05 · 80", say("dataset.more", { count: 2 })] }, admin: false, canAlways: false, origin: "user", until: at, createdAt: at }],
			handoffs: { h1: { id: "h1", from: "jarvis", to: "gone", fromName: "Jarvis", toName: say("bot.removed"), request: "帮忙", answer: null, status: "unanswered", at } },
		},
		items: [
			{ kind: "user", id: "u1", text: "你好", source: "typed" },
			{ kind: "answer", id: "n1", steps: [step("1", say("step.search", { query: "渡轮" })), step("2", say("step.append", { dataset: say("step.aDataset") }))], text: "好" },
			...[
				{ type: "routine-created", routineId: "1", name: "简报", schedule: weekdays, draft: false },
				{ type: "routine-created", routineId: "gone", name: "旧", schedule: say("schedule.every", { interval: { interval: "2h" } }), draft: false },
				{ type: "weather", place: "上海", source: "来源", sourceUrl: "", localTime: "", current: { temp: 5, code: 61, label: "Light rain" }, days: [{ date: "2026-01-05", min: 1, max: 6, code: 0, label: "Clear" }] },
				{ type: "notice", title: say("notice.dataset", { dataset: "花费" }), text: "磁盘已满。", tone: "warning" },
				{ type: "kit-applied", name: say("kit.untitled"), set: [say("kit.set", { section: say("kit.bots"), items: { list: ["大厨", "管家"] } })], waiting: [say("kit.resume")] },
				{ type: "handoff", handoffId: "h1", direction: "reply" },
			].map((card, i) => ({ kind: "card", id: `c${i}`, card })),
		],
		live: { failure: { reason: "model_error", text: say("failure.model_error") } },
	};
	const a = chineseAgent(content);
	const app = await open("./App.tsx", { ...inChinese, modules: a.modules });
	await app.press("text:2 个步骤");
	for (const text of ["搜索“渡轮”", "添加到 数据集", "工作日 08:00", "每 2 小时", "小雨", "晴", "对“花费”的更改未保存", "机器人：大厨、管家", "已移除的机器人 没有回复", "从“花费”（expenses）删除 12 行", "2026-01-05 · 80\n以及另外 2 行", "模型无法回答"]) await app.waitFor(`text:${text}`);
	expect(englishIn(app, ["expenses"])).toEqual([]);
	a.close();

	// The same agent, shown in English: the words are the UI's, not the agent's.
	const b = chineseAgent(content);
	const other = await open("./App.tsx", { ...inChinese, storage: { language: "en" }, modules: b.modules });
	for (const text of ["Weekdays at 8:00 AM", "Every 2h", "Light rain", "The model couldn't answer"]) await other.waitFor(`text:${text}`);
	b.close();
});

test("a refusal from the agent shows in the app's language, and an old plain text as it was", async () => {
	const a = chineseAgent({ items: [{ kind: "card", id: "c1", card: { type: "routine-created", routineId: "gone", name: "旧", schedule: "Daily at 8:00 AM", draft: false } }] }, "phone");
	const app = await open("./App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("Daily at 8:00 AM");
	await app.type("id:composer-input", "你好");
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"submit"')));
	const { requestId } = JSON.parse(a.sent.find((m) => m.includes('"submit"'))!) as { requestId: string };
	a.push({ type: "reply", requestId, ok: false, error: { key: "error.needsKey" } });
	await app.waitFor("请先在“设置 → 运行与密钥”中添加模型密钥。");
	a.close();
});

test("the Thread in Chinese has no English left: empty, and a run that goes or fails", async () => {
	const steps = ["1", "2", "3", "4", "5"].map((id) => ({ id, kind: "tool", label: "查天气", icon: "cloud-sun", status: "running" }));
	for (const [live, shows] of [
		[{}, "有什么可以帮你？"],
		[{ busy: true, live: { startedAt: Date.now() - 65_000, label: "工作中", steps, waiting: "模型" } }, "还有 2 个步骤 · 显示全部"],
		[{ failure: { reason: "error", text: "出错了" } }, "重试"],
		[{ failure: { reason: "turn_limit", text: "到上限了" } }, "继续"],
	] as const) {
		const a = chineseAgent({ live, items: shows.startsWith("有") ? [] : [{ kind: "user", id: "u1", text: "你好", source: "typed" }] });
		const app = await open("./App.tsx", { ...inChinese, modules: a.modules });
		await app.waitFor(shows);
		expect(englishIn(app)).toEqual([]);
		a.close();
	}
});

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	const notes = [{ id: "n1", title: "渡轮", tags: ["旅行"], mtime: Date.now() - 120_000, excerpt: "", version: "1" }];
	const answers = (m: { type: string }) => (m.type === "notes" ? notes : m.type === "note" ? { title: "渡轮", body: "正文", tags: [], version: "1" } : m.type === "task-transcript" ? [{ kind: "user", id: "1", text: "说明" }, { kind: "answer", id: "2", text: "找到了", steps: [{ label: "查询" }] }, { kind: "card", id: "3" }] : m.type === "search" ? [{ entryId: 1, text: "你好", role: "user" }] : undefined);
	const start = async () => {
		const a = chineseAgent({}, kind, answers);
		const app = await open("./App.tsx", { ...inChinese, platform, modules: a.modules });
		await app.waitFor("有什么可以帮你？");
		const go = async (place: string) => {
			if (kind === "mac") return app.press(`id:nav-${place}`);
			await app.press("id:open-places");
			await app.wait(50);
			expect(englishIn(app)).toEqual([]);
			await app.press(`id:${place === "search" ? "places-search" : `place-${place}`}`);
		};
		return { a, app, go };
	};

	test(`the Board in Chinese on ${where} has no English left`, async () => {
		const { a, app, go } = await start();
		await go("board");
		await app.press("id:board-archived");
		await app.waitFor("已归档 · 三件");
		expect(englishIn(app)).toEqual([]);
		// A phone shows the system's own menu, which a headless run has none of.
		if (kind === "mac") {
			await app.rightClick("id:tile-1");
			await app.waitFor("取消置顶");
			expect(englishIn(app)).toEqual([]);
			await app.keyboard.press("Escape");
		}
		await app.press("id:board-edit-toggle");
		await app.waitFor("看板上");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Tasks in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		await go("tasks");
		// The title of a group says how its tasks stand; the ones that ended say it each.
		await app.waitFor("等你处理");
		await app.waitFor("已停止");
		expect(englishIn(app)).toEqual([]);
		await app.press("text:查渡轮1");
		await app.waitFor("执行记录");
		await app.waitFor("找到了");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Routines and Notes in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		await go("routines");
		await app.waitFor("id:routine-on-1");
		if (kind === "mac") {
			await app.press("id:routine-more-1");
			await app.waitFor("立即测试");
			expect(englishIn(app)).toEqual([]);
			await app.press("编辑");
			await app.waitFor("说明");
			expect(englishIn(app)).toEqual([]);
		} else await app.back();
		await go("notes");
		await app.waitFor("渡轮");
		expect(englishIn(app)).toEqual([]);
		await app.press("text:渡轮");
		await app.waitFor("保存笔记");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Search and the bot menu in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		if (kind === "mac") {
			await app.press("id:bot-card");
			await app.waitFor("管理机器人…");
			expect(englishIn(app)).toEqual([]);
			await app.press("id:room-r1");
			await app.waitFor("第 2 轮 · 管家 正在回答");
			expect(englishIn(app)).toEqual([]);
		}
		await go("search");
		await app.type("label:搜索此对话", "你");
		await app.waitFor("你好");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});
}

test("an error from the native side shows in the app's language, and it is told the language for authentication", async () => {
	const a = chineseAgent({}, "mac");
	const modules = { "divergent-native": { ...a.modules["divergent-native"], "Agent.webhooksEnable": async () => { throw new Error("Port 8790 is in use or not allowed: Address already in use (os error 48)"); } } };
	const app = await open("./App.tsx", { ...inChinese, platform: "macos", modules });
	await app.press("id:nav-settings");
	await app.press("label:Webhook");
	await app.press("id:webhooks-enable");
	// The system's own words stay as they are.
	await app.waitFor("端口 8790 已被占用或不允许使用：Address already in use (os error 48)");
	expect(a.languages).toEqual(["zh"]);
	await app.press("label:外观");
	await app.press("English");
	await app.waitUntil(() => a.languages.includes("en"));
	await app.press("label:Webhooks");
	await app.press("id:webhooks-enable");
	await app.waitFor("Port 8790 is in use or not allowed: Address already in use (os error 48)");
	a.close();
});

test("dates are in the language the text shows, whatever the device's region formats", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "card", id: "c1", card: { type: "routine-result", routineId: "r1", name: "Brief", text: "All clear.", at } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("./App.tsx", { locale: "zh-Hans-CN", localeSettings: { languages: ["en-US", "zh-Hans-CN"] }, modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
});

test("a key is added in a secure field that saves it itself", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("id:identity-card");
	await app.press("id:add-brave");
	await app.waitFor("Brave key");
	// Headless runs have no native views, so the field stays empty: Save Key asks for the key instead of saving.
	await app.press("Save Key");
	await app.waitFor("Paste the key first.");
	await app.press("Cancel");
	await app.waitFor("Brave key", { state: "gone" });
	expect(a.sent.some((m) => m.includes("key"))).toBe(false);
});

test("the first key starts Jarvis: the secure field saves it itself and only says how that went", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], (m) => (m.type === "setup" ? null : undefined));
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("id:welcome-key");
	expect(app.nativeProps("id:welcome-key")).toMatchObject({ name: "divergent.key-field", props: { service: "deepseek", label: "DeepSeek API key" } });
	// The native view's own events, which a headless run plays: it holds something, then the Keychain answers.
	await app.nativeEvent("id:welcome-key", "filled", { filled: true });
	await app.press("id:start-jarvis");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"setup"')));
	await app.nativeEvent("id:welcome-key", "failed", { message: "The Keychain refused the key" });
	await app.waitFor("The Keychain refused the key");
	await app.press("id:start-jarvis");
	await app.waitFor("The Keychain refused the key", { state: "gone" });
	await app.waitUntil(() => a.sent.filter((m) => m.includes('"type":"setup"')).length === 2);
	await app.nativeEvent("id:welcome-key", "saved", { service: "deepseek" });
	a.close();
});

const longThread = (count: number) =>
	Array.from({ length: count }, (_, i) => ({ kind: "answer", id: `a${i}`, steps: [], text: `Answer number ${i}` }));

test("the Thread waits for the agent: no greeting before it is known to be empty, and no card before what it draws from", async () => {
	const task = { id: "t1", botId: "jarvis", role: "worker", title: "Compare the ferries", brief: "", status: "done", tier: "fast", reports: [{ status: "done", summary: "Two sail on Friday.", at: 1 }], createdAt: 1, updatedAt: 1 };
	const items = [{ kind: "user", id: "u1", text: "Compare the ferries for me", source: "typed" }, { kind: "card", id: "c2", card: { type: "task", taskId: "t1" } }];
	for (const [thread, shows] of [[items, "Two sail on Friday."], [[], "How can I help?"]] as const) {
		const a = agent({ deepseek: true }, [], () => undefined);
		const app = await open("./App.tsx", { modules: a.modules });
		await app.waitFor("id:composer");
		expect(app.count("How can I help?")).toBe(0);
		// The host sends each bot's Thread before the state its cards draw from.
		a.push({ type: "ready" });
		a.push({ type: "thread", items: thread, hasEarlier: false });
		await app.wait(120);
		expect(app.count("Compare the ferries for me")).toBe(0);
		expect(app.count("How can I help?")).toBe(0);
		a.push({ ...state, tasks: [task] });
		await app.waitFor(shows);
		expect(app.count("How can I help?")).toBe(thread.length ? 0 : 1);
		a.close();
	}
});

test("the Thread follows its end while you are there, and stays put once you scroll up", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: longThread(40), hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("id:live-thinking");
	const box = app.layout("id:live-thinking")!;
	expect(box.height > 0 && box.height <= 96).toBe(true);
});

test("switching bots clears the draft; the Vault and a conflict offer Show in Finder on the Mac", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		twoBots,
		{ type: "thread", botId: "jarvis", items: [{ kind: "card", id: "c1", card: { type: "vault-conflict", path: "Jarvis/Notes/Trip.md", copy: "Jarvis/Notes/Trip (conflict 2026-12-22).md" } }], hasEarlier: false },
		{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
	], (m) => (m.type === "vault" ? { location: "/tmp/vault", datasets: "/tmp/datasets", files: 3, bytes: 2048 } : undefined), "mac");
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:conflict-reveal");
	await app.waitUntil(() => a.sent.some((m) => m.includes("show-in-finder") && m.includes("Jarvis/Notes/Trip (conflict 2026-12-22).md")));
	await app.type("id:composer-input", "For Jarvis only");
	await app.press("id:bot-card");
	await app.press("id:bot-homelab");
	await app.waitFor("For Jarvis only", { state: "gone" });
	await app.press("id:nav-settings");
	await app.press("Vault");
	await app.press("id:vault-show");
	await app.waitUntil(() => a.sent.some((m) => m === JSON.stringify({ type: "show-in-finder", path: "" })));
	a.close();
});

test("a mouse's back button leaves a page on the Mac, as Back does", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		{ ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "Look up the ferries", status: "done", reports: [], createdAt: 1, updatedAt: 2 }] },
		{ type: "thread", items: [], hasEarlier: false },
	], (m) => (m.type === "task-transcript" ? [] : undefined));
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-tasks");
	await app.press("Find ferries");
	await app.waitFor("id:task-detail");
	await app.press("id:task-detail", { button: "back" });
	await app.waitFor("id:task-detail", { state: "gone" });
	await app.waitFor("id:tasks");
	a.close();
});

const twoBots = {
	...state,
	bots: [
		{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: true, access: { web: true }, busy: false, folder: "Jarvis" },
		{ id: "homelab", name: "Homelab", description: "Looks after the home server", persona: "", handoffs: true, access: { web: false }, busy: false, folder: "Homelab" },
	],
	handoffs: { h1: { id: "h1", from: "jarvis", to: "homelab", fromName: "Jarvis", toName: "Homelab", request: "How full is the disk?", answer: "The disk is 62% full.", status: "answered", at: 1 } },
};

test("bots switch like chats, and a handoff opens to plain text", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		twoBots,
		{ type: "thread", botId: "jarvis", items: [{ kind: "card", id: "c1", card: { type: "handoff", handoffId: "h1", direction: "reply" } }], hasEarlier: false },
		{ type: "thread", botId: "homelab", items: [{ kind: "handoff", id: "h9", from: "jarvis", fromName: "Jarvis", text: "How full is the disk?" }, { kind: "answer", id: "a9", steps: [], text: "Disk check done." }], hasEarlier: false },
		{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
	]);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Reply from Homelab");
	await app.press("Reply from Homelab");
	await app.waitFor("The disk is 62% full.");
	await app.press("id:bot-card");
	await app.press("id:bot-homelab");
	await app.waitFor("Request from Jarvis");
	await app.waitFor("Disk check done.");
	await app.type("label:Message", "Check the backups");
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"bot-request"') && m.includes('"botId":"homelab"') && m.includes("Check the backups")));
});

test("another bot waiting on you shows Review above the composer", async () => {
	const waiting = { ...twoBots, approvals: [{ id: "p1", botId: "homelab", tool: "ssh_exec", title: "Restart nginx", detail: "", admin: false, canAlways: false, origin: "bot", until: Date.now() + 60_000, createdAt: Date.now() }] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, waiting, { type: "thread", botId: "jarvis", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Homelab is waiting on you");
	await app.press("id:review-other-bot");
	await app.waitFor("Restart nginx");
	await app.waitFor("Homelab is waiting on you", { state: "gone" });
});

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	const openBots = async (a: ReturnType<typeof agent>) => {
		const app = await open("./App.tsx", { platform, height: 2000, modules: a.modules });
		if (kind === "mac") {
			await app.press("id:nav-settings");
			await app.press("label:Bots");
		} else {
			await app.press("label:Places");
			await app.press("label:Settings");
			await app.press("id:settings-bots");
		}
		await app.waitFor("id:new-bot");
		return app;
	};
	const start = (bots: unknown[]) => [{ type: "ready" }, { ...state, bots }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const sentOf = (a: ReturnType<typeof agent>, type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).find((m) => m.type === type);

	test(`New Bot on ${where} opens its form, keeps it while the agent reports, and creates the bot`, async () => {
		const a = agent({ deepseek: true }, start(state.bots), (m) => (m.type === "bot-save" ? { id: "homelab" } : undefined), kind);
		const app = await openBots(a);
		await app.press("id:new-bot");
		await app.type("id:new-bot-name", "Homelab");
		// A new state from the agent while the form is open leaves what was typed.
		a.push({ ...state, bots: [{ ...state.bots[0], description: "Changed meanwhile", busy: true }] });
		await app.waitFor("Changed meanwhile · working");
		expect(app.value("id:new-bot-name")).toBe("Homelab");
		await app.press("id:new-bot-handoffs");
		await app.press("id:create-bot");
		await app.waitFor("Homelab is ready");
		expect(sentOf(a, "bot-save")).toMatchObject({ op: "create", name: "Homelab", handoffs: true, access: [] });
		a.close();
	});

	test(`New Room on ${where} opens its form and creates the room`, async () => {
		const both = [{ ...state.bots[0], handoffs: true }, { ...state.bots[0], id: "homelab", name: "Homelab", handoffs: true, folder: "Homelab" }];
		const a = agent({ deepseek: true }, start(both), (m) => (m.type === "room" ? { id: "r1" } : undefined), kind);
		const app = await openBots(a);
		await app.press("id:new-room");
		await app.type("id:new-room-name", "House");
		await app.press("id:room-member-jarvis");
		await app.press("id:room-member-homelab");
		await app.press("id:create-room");
		await app.waitUntil(() => sentOf(a, "room") !== undefined);
		expect(sentOf(a, "room")).toMatchObject({ op: "create", name: "House", members: ["jarvis", "homelab"] });
		a.close();
	});
}

test("a room shows its members and messages, and a post goes to the room", async () => {
	const withRoom = { ...twoBots, rooms: [{ id: "r1", name: "House", members: [{ id: "jarvis", name: "Jarvis" }, { id: "homelab", name: "Homelab" }], rev: 1, discussion: { status: "running", round: 1, turns: 1, current: "homelab", currentName: "Homelab", endedReason: null } }] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, withRoom, { type: "thread", botId: "jarvis", items: [], hasEarlier: false }], (m) => {
		if (m.type === "room" && m.op === "read" && m.before === "m1")
			return { messages: [{ id: "m0", author: "homelab", authorName: "Homelab", text: "Morning, everyone.", replyTo: null, replyToText: null, at: 0 }], hasEarlier: false };
		if (m.type === "room" && m.op === "read")
			return {
				messages: [
					{ id: "m1", author: "user", authorName: "You", text: "Upgrade the router tonight?", replyTo: null, replyToText: null, at: 1 },
					{ id: "m2", author: "jarvis", authorName: "Jarvis", text: "Only with a config backup. @Homelab?", replyTo: null, replyToText: null, at: 2 },
				],
				hasEarlier: true,
			};
		if (m.type === "room") return null;
		return undefined;
	});
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:bot-card");
	await app.press("id:room-r1");
	await app.waitFor("Round 1 · Homelab is answering");
	await app.waitFor("Only with a config backup. @Homelab?");
	await app.press("Show Earlier Messages");
	await app.waitFor("Morning, everyone.");
	await app.waitFor("Show Earlier Messages", { state: "gone" });
	await app.press("id:reply-m2");
	await app.waitFor("id:room-reply-quote");
	await app.type("id:room-input", "Do we have a backup?");
	await app.press("id:room-send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"op":"post"') && m.includes('"replyTo":"m2"') && !m.includes("bot-request")));
	await app.press("id:stop-discussion");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"op":"stop"')));
	a.close();
});

const mcpState = {
	...state,
	mcp: [
		{ id: "memos01", name: "Memos", kind: "http", url: "http://192.168.1.2:9030/mcp", command: null, args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "online", error: null, toolCount: 2, tools: [{ name: "memo_list_memos", title: "List memos", readOnly: true }, { name: "memo_create_memo", title: null, readOnly: false }], hasToken: true, plainHttp: true },
		{ id: "files0001", name: "Files", kind: "stdio", url: null, command: "/opt/homebrew/bin/files-mcp", args: [], env: {}, description: "", policy: "ask", enabled: true, builtin: null, status: "offline", error: "The connection closed.", toolCount: 3, tools: [], hasToken: false, plainHttp: false },
	],
};

test("MCP Servers lists servers with their state, and an editor saves a policy with authentication", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, mcpState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "mcp-save" ? { id: "memos01" } : m.type === "mcp-reconnect" ? null : undefined));
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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

test("Mac Running and Keys turns on Keep Running, which replaces Open at Login; Quick Ask asks the selected bot", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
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

const flash1214 = { provider: "openrouter", id: "deepseek/deepseek-v4.1-flash-1214", name: "DeepSeek V4.1 Flash 1214", vendor: "DeepSeek", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.034, output: 0.6 } };
const modelState = {
	...state,
	keyed: ["openrouter", "deepseek"],
	tiers: {
		fast: { provider: "openrouter", modelId: "qwen/qwen4-35b-a3b", name: "Qwen4 35B A3B", saved: false, defaultName: "Qwen4 35B A3B" },
		smart: { provider: "openrouter", modelId: "deepseek/deepseek-v4.1-flash-1214", name: "DeepSeek V4.1 Flash 1214", saved: true, defaultName: "DeepSeek Flash Latest" },
		cheap: null,
		classifier: null,
	},
	models: {
		fast: [
			{ provider: "openrouter", id: "qwen/qwen4-35b-a3b", name: "Qwen4 35B A3B", vendor: "Qwen", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.02, output: 0.15 }, thinking: "low", providers: [] },
			{ ...flash1214, thinking: "low", providers: ["fireworks/spot", "primeintellect"] },
		],
		smart: [
			{ provider: "openrouter", id: "~deepseek/deepseek-flash-latest", name: "DeepSeek Flash Latest", vendor: "DeepSeek", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.034, output: 0.6 }, thinking: "high", providers: [] },
			{ ...flash1214, thinking: "high", providers: ["deepinfra/fp8"] },
			{ provider: "deepseek", id: "deepseek-flash", name: "DeepSeek V4.1 Flash", vendor: null, reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.15, output: 0.6 }, thinking: "high", providers: [] },
		],
		cheap: [],
		classifier: [],
	},
};

test("a tier's model page lists what the tier offers from one provider at a time, searches within it, and saves a choice at once", async () => {
	const a = agent({ deepseek: true, openrouter: true }, [{ type: "ready" }, modelState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "preferences" ? null : undefined));
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Profile and Models");
	await app.waitFor("DeepSeek V4.1 Flash 1214");
	await app.press("id:tier-smart");
	await app.waitFor("Smart Model");
	// The saved setup's provider opens first, checked, with its thinking and providers; Default is not checked.
	await app.waitFor("DeepSeek · 1M context · $0.034 in · $0.6 out per 1M · thinks high · via deepinfra/fp8");
	expect(app.accessibility("id:model-deepseek/deepseek-v4.1-flash-1214")?.selected).toBe(true);
	expect(app.accessibility("id:tier-default")?.selected).toBe(false);
	// Only this tier's setups: Fast's Qwen is not offered here.
	await app.waitFor("id:model-qwen/qwen4-35b-a3b", { state: "gone" });
	// Search narrows within the provider.
	await app.type("id:model-search", "latest");
	await app.waitFor("id:model-deepseek/deepseek-v4.1-flash-1214", { state: "gone" });
	await app.press("id:model-~deepseek/deepseek-flash-latest");
	const chosen = a.sent.find((m) => m.includes('"type":"preferences"') && m.includes("~deepseek/deepseek-flash-latest"));
	expect(chosen !== undefined && chosen.includes('"smart":{"provider":"openrouter"')).toBe(true);
	await app.type("id:model-search", "nothing like this");
	await app.waitFor("No matching models");
	// Another provider shows only its own setups; the search starts over.
	await app.press("DeepSeek");
	await app.waitFor("id:model-deepseek-flash");
	await app.waitFor("id:model-deepseek/deepseek-v4.1-flash-1214", { state: "gone" });
	await app.press("id:tier-default");
	expect(a.sent.some((m) => m.includes('"type":"preferences"') && m.includes('"smart":null'))).toBe(true);
	a.close();
});

const kitPlan = {
	name: "Family setup",
	fresh: true,
	sections: [
		{ id: "models", title: "Models", rows: [{ label: "Provider", detail: "OpenRouter", state: "set" }] },
		{ id: "keys", title: "Keys", rows: [{ label: "OpenRouter", detail: "Key included", state: "included" }] },
		{ id: "routines", title: "Routines", rows: [{ label: "Morning brief", detail: "Jarvis · At 07:30 daily", text: "Brief me.", state: "paused" }] },
	],
	waiting: ["Resume the routines you want in Routines"],
};

test("a setup link from the welcome screen asks for its PIN, previews the kit and applies it; no key reaches the UI", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], (m) => (m.type === "kit-preview" ? kitPlan : undefined));
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("id:welcome-setup-link");
	await app.type("id:setup-link-field", "https://relay.example.com/k/AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0");
	await app.press("id:setup-link-commit");
	await app.waitFor("This kit holds a key, so it needs the six-digit PIN that came with the link.");
	await app.type("id:setup-link-pin", "111111");
	await app.press("id:setup-link-commit");
	await app.waitFor("text:This setup link and PIN don't open the kit. Check the PIN, or ask for a new link.");
	await app.type("id:setup-link-pin", "042917");
	await app.press("id:setup-link-commit");
	await app.waitFor("Morning brief");
	await app.waitFor("Included");
	await app.waitFor("Paused");
	// The agent was asked for the plan with the redacted kit only.
	const preview = a.sent.find((m) => m.includes('"type":"kit-preview"'))!;
	expect(preview.includes('"keys":{"openrouter":"openrouter"}')).toBe(true);
	await app.press("id:setup-link-commit");
	await app.waitFor("Divergent is set up");
	expect(a.kitCalls.find((c) => c.name === "kitApply")?.args[0]).toBe("d1g3st");
	// Nothing the UI sent or received through the kit calls carries a key; the UI never sends kit-apply itself.
	expect(a.sent.some((m) => m.includes("kit-apply"))).toBe(false);
	expect(JSON.stringify(a.kitCalls).includes("sk-")).toBe(false);
	a.close();
});

test("a divergent://kit link opens its sheet and claims the kit at once", async () => {
	const url = "divergent://kit?relay=relay.example.com&id=AAAAAAAAAAAAAAAAAAAAAA#c2VjcmV0";
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const app = await open("./App.tsx", { modules: a.modules, urlScheme: url });
	await app.waitFor("This kit holds a key, so it needs the six-digit PIN that came with the link.");
	expect(a.kitCalls.find((c) => c.name === "kitClaim")?.args[0]).toBe(url);
	// Closing without applying drops the claimed kit.
	await app.press("Cancel");
	await app.waitUntil(() => a.kitCalls.some((c) => c.name === "kitDiscard"));
	a.close();
});

test("Settings → Devices saves the relay and makes a setup kit whose JSON carries no keys", async () => {
	const withData = {
		...state,
		mcp: [],
		ssh: [],
		shell: null,
		homeArea: { name: "Home", latitude: 51.5, longitude: -0.12 },
		routines: [{ id: "r1", botId: "jarvis", name: "Morning brief", schedule: "Daily at 7:30 AM", status: "enabled", action: { kind: "run", instruction: "Brief me." }, delivery: "assistant", runs: 3, trigger: { kind: "cron", time: "07:30" }, tz: "Europe/London" }],
	};
	const a = agent({ deepseek: true }, [{ type: "ready" }, withData, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "memory" ? { facts: [], directions: "# Directions\n\nCall me Sam.", revision: "x", skills: [] } : ({} as unknown)));
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("Places");
	await app.press("id:places-settings");
	await app.press("id:settings-devices");
	await app.type("id:relay-address", "relay.example.com");
	await app.press("id:relay-save");
	await app.waitFor("Relay saved");
	expect(a.kitCalls.find((c) => c.name === "relaySetAddress")?.args[0]).toBe("relay.example.com");
	// The toast sits over the rows below the relay until it goes.
	await app.waitFor("Relay saved", { state: "gone", timeout: 10000 });
	await app.press("id:kit-make");
	await app.waitFor("Call me Sam.");
	await app.press("id:kit-pick-models");
	await app.press("id:kit-pick-jarvis:directions");
	await app.press("id:kit-pick-routine:r1");
	await app.press("id:kit-pick-home");
	await app.press("id:kit-create");
	await app.waitFor("id:kit-pin");
	await app.waitFor("042917");
	const [json, days] = a.kitCalls.find((c) => c.name === "kitCreate")!.args as [string, number];
	const kit = JSON.parse(json) as Record<string, unknown>;
	expect(days).toBe(3);
	expect("keys" in kit).toBe(false);
	expect(kit.models).toEqual({ provider: "deepseek" });
	expect(kit.jarvis).toEqual({ directions: "Call me Sam." });
	expect(kit.routines).toEqual([{ bot: "Jarvis", name: "Morning brief", schedule: { kind: "cron", time: "07:30" }, time_zone: "Europe/London", instruction: "Brief me.", delivery: "assistant" }]);
	expect(kit.home_area).toEqual({ name: "Home", latitude: 51.5, longitude: -0.12 });
	a.close();
});

test("on the Mac, Settings → Devices lists paired devices, unpairs one, and pairs a new one after both codes match", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, mcp: [], ssh: [], shell: null }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}), "mac");
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Devices");
	await app.waitFor("Ready to pair");
	await app.waitFor("Old iPad");
	await app.waitFor("iPhone or iPad · Connected now");
	app.onDialog((dialog) => (dialog.title === 'Unpair "Old iPad"?' ? "Unpair" : null));
	await app.press("id:unpair-d1");
	await app.waitFor("Old iPad unpaired");
	expect(a.kitCalls.find((c) => c.name === "devicesUnpair")?.args[0]).toBe("d1");
	await app.press("id:pair-device");
	await app.waitFor("Waiting for the device…");
	await app.waitFor("id:pair-code");
	await app.waitFor("314159");
	await app.press("id:pair-commit");
	await app.waitFor("Ana's iPhone is paired");
	expect(a.kitCalls.some((c) => c.name === "pairAccept")).toBe(true);
	await app.waitFor("Ana's iPhone");
	a.close();
});

test("an iPhone connects to a Mac from the welcome screen, compares the six digits, and is paired once the Mac accepts", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("id:welcome-connect");
	await app.type("id:connect-code", "divergent://pair?relay=relay.example.com#c2VjcmV0");
	await app.press("id:connect-commit");
	await app.waitFor("id:connect-digits");
	await app.waitFor("271828");
	await app.waitFor("Paired with Studio");
	expect(a.kitCalls.find((c) => c.name === "connectStart")?.args[0]).toBe("divergent://pair?relay=relay.example.com#c2VjcmV0");
	a.close();
});

test("a paired device opens the Mac's bots: its Thread, a message and a signed Allow go to the hub, and an unreachable Mac turns the composer off", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const reach = { value: "connecting" as string };
	const hubSent: Record<string, unknown>[] = [];
	const hubSigned: { message: Record<string, unknown>; reason: string }[] = [];
	const hubView = {
		...state,
		bots: [{ id: "homelab", name: "Homelab", description: "", persona: "", handoffs: false, access: {}, busy: false, folder: "Homelab" }],
		approvals: [{ id: "p9", key: "k-digest", botId: "homelab", tool: "ssh_exec", title: "Restart the server", detail: "ssh studio reboot", admin: false, canAlways: false, origin: "user", until: Date.now() + 60000, createdAt: Date.now() }],
	};
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: reach.value, lastSeen: 1, joining: null });
	native["Agent.hubConnect"] = () => {
		if (reach.value === "connected") return;
		reach.value = "connected";
		fromHub(hubView);
		fromHub({ type: "thread", botId: "homelab", items: [{ kind: "answer", id: "h-a1", steps: [], text: "The server is up." }, { kind: "card", id: "h-c1", card: { type: "approval", approvalId: "p9" } }], hasEarlier: false });
	};
	native["Agent.hubSend"] = (message: string) => {
		const m = JSON.parse(message) as Record<string, unknown>;
		hubSent.push(m);
		if (m.requestId) fromHub({ type: "reply", client: "device:d1", requestId: m.requestId, ok: true, result: null });
	};
	native["Agent.hubConfirm"] = async (message: string, reason: string) => {
		hubSigned.push({ message: JSON.parse(message), reason });
		return true;
	};
	// The sidebar's bot card (an iPad in a wide window, here the desktop layout headless) opens the bot menu.
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.waitUntil(() => reach.value === "connected");
	await app.press("id:bot-card");
	await app.waitFor("On Studio");
	await app.press("id:hub-bot-homelab");
	await app.waitFor("The server is up.");
	await app.type("id:composer-input", "Check the disk");
	await app.press("id:send");
	await app.waitUntil(() => hubSent.some((m) => m.type === "bot-request" || m.type === "submit"));
	const submitted = hubSent.find((m) => (m.type === "bot-request" ? (m.command as { type: string }).type : m.type) === "submit")!;
	expect(JSON.stringify(submitted).includes("Check the disk")).toBe(true);
	// Nothing for the hub's bot went to this device's own agent.
	expect(a.sent.some((m) => m.includes("Check the disk"))).toBe(false);
	// Allow on the hub's approval is signed through the approval key, naming the call's key.
	await app.press("id:approval-allow");
	await app.waitUntil(() => hubSigned.length > 0);
	const allow = hubSigned[0]!.message;
	const command = (allow.type === "bot-request" ? allow.command : allow) as Record<string, unknown>;
	expect(command.type).toBe("approval");
	expect(command.key).toBe("k-digest");
	expect(command.allow).toBe(true);
	expect(a.sent.some((m) => m.includes('"approval"'))).toBe(false);
	// The Mac goes away: the composer is off and says so. (The poll would reconnect; this Mac stays away.)
	native["Agent.hubConnect"] = () => undefined;
	reach.value = "unreachable";
	await app.waitFor("text:/Studio can't be reached/", { timeout: 8000 });
	// Settings lists the Mac's bots read-only: they are changed on the Mac.
	await app.press("id:nav-settings");
	await app.press("Bots");
	await app.waitFor("id:hub-bots-homelab");
	await app.waitFor("text:These bots run on Studio. Open Settings there to change a connector, a key, a bot's access or its Directions.");
	// The Mac's bot's own pages are read-only, and ask neither the Mac nor this device for its Directions.
	await app.press("Directions");
	await app.waitFor("id:hub-bot-settings");
	await app.waitFor("text:Homelab runs on Studio, which keeps its models, Directions, memory, usage and grants. Open Settings on Studio to see or change them.");
	expect(hubSent.some((m) => ["memory", "directions"].includes(String(m.type === "bot-request" ? (m.command as { type: string }).type : m.type)))).toBe(false);
	expect(a.sent.some((m) => m.includes('"directions"') || m.includes('"type":"memory"') || m.includes("homelab"))).toBe(false);
	a.close();
});

test("unpairing on a paired device tells the Mac, and says so when the Mac couldn't be told", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => ({}));
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const paired = { value: true, told: false };
	native["Agent.hubLinkStatus"] = () => (paired.value ? { paired: true, hubName: "Studio", hubId: "h1", reach: "unreachable", lastSeen: 1, joining: null } : { paired: false, joining: null });
	native["Agent.hubConnect"] = () => undefined;
	native["Agent.hubUnpair"] = async () => {
		paired.value = false;
		return { told: paired.told };
	};
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("Places");
	await app.press("id:places-settings");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("id:settings-devices");
	await app.waitFor("id:hub-unpair");
	app.onDialog((dialog) => (dialog.title === "Unpair from Studio?" ? "Unpair" : null));
	await app.press("id:hub-unpair");
	await app.waitFor("text:Studio couldn't be told: unpair this device in its Settings → Devices too.");
	await app.waitFor("id:connect-mac");
	a.close();
});

test("a paired device without a model key of its own opens on the Mac's Jarvis", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const connected = { value: false };
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: connected.value ? "connected" : "connecting", joining: null });
	native["Agent.hubConnect"] = () => {
		if (connected.value) return;
		connected.value = true;
		fromHub({ ...state, bots: [{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: false, access: {}, busy: false, folder: "Jarvis" }] });
		fromHub({ type: "thread", botId: "jarvis", items: [{ kind: "answer", id: "h1", steps: [], text: "Hello from the Mac." }], hasEarlier: false });
	};
	native["Agent.hubSend"] = () => undefined;
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("Hello from the Mac.", { timeout: 10000 });
	await app.waitFor("Set Up Jarvis", { state: "gone" });
	a.close();
});

test("Settings → Updates: a code update downloads by itself, waits, and restarts the Mac app when asked", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "", status: "running", reports: [], createdAt: 1, updatedAt: 2 }] }, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	let restarts = 0;
	let offered = false;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.10.1", packages: true },
		runningPackage: null,
		checkForPackage: async () => (offered ? { version: "0.0.1", build: 2 } : null),
		checkForUpdate: async () => null,
		downloadPackage: async () => undefined,
		restartToPackage: async () => {
			restarts += 1;
		},
	};
	const app = await open("./App.tsx", { platform: "macos", modules: { ...a.modules, "nsh/updater": updater } });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.waitFor("0.0.1 (1)");
	await app.press("id:update-check");
	await app.waitFor("Divergent is up to date");
	offered = true;
	await app.press("id:update-check");
	await app.waitFor("0.0.1 is ready");
	// A running task: it asks first.
	app.onDialog((dialog) => (dialog.title === "Restart now?" ? "Cancel" : null));
	await app.press("id:update-restart");
	expect(restarts).toBe(0);
	app.onDialog((dialog) => (dialog.title === "Restart now?" ? "Restart" : null));
	await app.press("id:update-restart");
	await app.waitUntil(() => restarts === 1);
	a.close();
});

test("a development run doesn't update itself, and Settings says so", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.waitFor("Development build");
	await app.waitFor("Updates work in the installed app.");
	a.close();
});

/** A Thread of `count` messages, each with an answer a few screens' worth of them can't show at once. */
const conversation = (count: number) =>
	Array.from({ length: count }, (_, i) => [
		{ kind: "user", id: `u${i}`, text: `Question ${i}`, source: "typed" },
		{ kind: "answer", id: `a${i}`, steps: [], text: `**Answer ${i}** begins here.\n\n${"A line of the answer that goes on for a while. ".repeat(60)}` },
	]).flat();

const threadOf = (items: unknown[]) => [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];

test("on the Mac, the message rail previews a message and jumps to it", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(12)), () => undefined, "mac");
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 520, modules: a.modules });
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
		const app = await open("./App.tsx", { ...options, modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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
	const app = await open("./App.tsx", { ...inChinese, platform: "macos", width: 1180, height: 800, modules: a.modules });
	await app.waitFor("id:message-rail");
	expect(app.accessibility("id:message-rail")?.label).toBe("你的消息");
	await app.hover("id:message-rail >> label:问题 3");
	await app.waitFor("id:message-rail-card >> 问题 3");
	await app.waitFor("id:message-rail-card >> 搜索“天气”");
	expect(englishIn(app)).toEqual([]);
	a.close();
});

test("citing an answer in Chinese has no English left: the chip, its sheet and the message it leads to", async () => {
	const cited = (entry: number) => ({ entry, text: "三月里斯本很暖和", comment: "真的吗" });
	const a = chineseAgent({ items: [
		{ kind: "answer", id: "a1", steps: [], text: "三月里斯本很暖和。", entry: 12 },
		{ kind: "user", id: "u1", text: "那 [^1] 呢？", source: "typed", citations: [cited(3)] },
	] }, "phone", (m) => (m.type === "thread-history" ? [] : undefined));
	const app = await open("./App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("id:sent-citation");
	expect(app.accessibility("id:sent-citation")?.label).toBe("引用：三月里斯本很暖和。批注：真的吗");
	await app.press("id:sent-citation");
	await app.waitFor("前往消息");
	await app.waitFor("拷贝引文");
	expect(englishIn(app)).toEqual([]);
	await app.press("id:citation-go");
	await app.waitFor("找不到这条消息");
	expect(englishIn(app)).toEqual([]);
	a.close();
});

test("⌥⌘↑ does nothing while another place covers the Thread", async () => {
	const a = agent({ deepseek: true }, threadOf(conversation(6)), () => undefined, "mac");
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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

for (const [name, options] of [["the Mac", { platform: "macos", width: 1180, height: 800 }], ["an iPhone", { platform: "ios", width: 393, height: 852 }]] as const) {
	test(`switching bots on ${name} opens the other Thread at its latest message, wherever this one was`, async () => {
		const waiting = { id: "p1", botId: "homelab", tool: "ssh_exec", title: "Restart nginx", detail: "", admin: false, canAlways: false, origin: "bot", until: Date.now() + 60_000, createdAt: Date.now() };
		const other = [...conversation(40).map((item) => ({ ...item, id: `h-${item.id}` })), { kind: "user", id: "h-last", text: "The latest question", source: "typed" }, { kind: "answer", id: "h-done", steps: [], text: "The latest answer." }];
		const a = agent({ deepseek: true }, [
			{ type: "ready" },
			{ ...twoBots, approvals: options.platform === "macos" ? [] : [waiting], decisions: [] },
			{ type: "thread", botId: "jarvis", items: conversation(options.platform === "macos" ? 8 : 4), hasEarlier: false },
			{ type: "thread", botId: "homelab", items: other, hasEarlier: false },
			{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
		], () => undefined, options.platform === "macos" ? "mac" : "phone");
		const app = await open("./App.tsx", { ...options, modules: a.modules });
		await app.waitFor("id:thread");
		await app.wait(200);
		await app.scroll("id:thread", -3000);
		await app.waitFor("id:jump-latest");
		if (options.platform === "macos") {
			await app.press("id:bot-card");
			await app.press("id:bot-homelab");
		} else {
			// The title's menu is the system's, which a headless run can't open; Review switches bots too.
			await app.press("id:review-other-bot");
		}
		await app.wait(500);
		const last = app.layout("id:thread >> The latest answer.");
		expect(last !== null && last.y > 0 && last.y < app.layout("id:composer")!.y).toBe(true);
		expect(app.count("id:jump-latest")).toBe(0);
		a.close();
	});
}

test("Load Earlier puts the messages before the live window above it, once each, and goes when there are no more", async () => {
	const live = [{ kind: "user", id: "u50", text: "Latest question", source: "typed" }, { kind: "answer", id: "a50", steps: [], text: "Latest answer", entry: 51 }];
	const asked: number[] = [];
	const older = (around: number) => (around >= 40 ? [{ kind: "user", id: "u40", text: "Older question", source: "typed" }, { kind: "answer", id: "a40", steps: [], text: "Older answer", entry: 41 }, live[0]] : []);
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: live, hasEarlier: true }, { type: "live", live: null, busy: false, failure: null }], (m) => {
		if (m.type !== "thread-history") return undefined;
		asked.push(Number(m.around));
		return older(Number(m.around));
	});
	const app = await open("./App.tsx", { height: 1600, modules: a.modules });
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
	const app = await open("./App.tsx", { platform: "macos", width: 1180, height: 800, modules: a.modules });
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

test("the Mac's Settings window goes back and forward through what it showed, and finds a page by what is in it", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], undefined, "mac");
	const app = await open("./App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.waitFor("Model Keys");
	await app.press("Appearance");
	await app.waitFor("Automatic");
	await app.press("Profile and Models");
	await app.press("id:tier-fast");
	await app.waitFor("id:model-tier");
	await app.press("Back");
	await app.waitFor("id:tier-fast");
	await app.press("Back");
	await app.waitFor("Automatic");
	await app.press("Forward");
	await app.waitFor("id:tier-fast");
	// "OpenAI" names no category: its key is in Running and Keys.
	await app.type("label:Search Settings", "openai");
	await app.press("label:Running and Keys");
	await app.waitFor("Model Keys");
	expect(app.count("label:Appearance")).toBe(0);
});

test("an artifact's screen controls work in any language: a search narrows as you type, a title sorts, a step ticks", async () => {
	const page = { Stack: [
		{ Search: { name: "q", placeholder: "查找" } },
		{ List: { each: "$.items", row: { Text: "$.title" }, filter: { text: "$ui.q", fields: ["$.title"] } } },
		{ Table: { each: "$.fares", columns: [{ label: "航空", value: "$.name" }, { label: "票价", value: "$.cost", align: "end" }] } },
		{ Timeline: { each: "$.steps", title: "$.title", done: "$.done", action: { run: "toggle", args: { id: "$.id" } } } },
	] };
	const model = { items: [{ id: "1", title: "护照" }, { id: "2", title: "相机" }], fares: [{ id: "a", name: "甲", cost: "€1,410" }, { id: "b", name: "乙", cost: "€335" }], steps: [{ id: "s1", title: "登机", done: false }] };
	const artifact = { id: "p1", botId: "jarvis", title: "旅行", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1, summary: "", model, pin: { order: 1, size: "small" }, views: { card: { Text: "" }, page }, history: [] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, artifacts: [artifact] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "act" ? null : undefined), "mac");
	const app = await open("./App.tsx", { platform: "macos", locale: "zh-Hans-CN", width: 1180, height: 1200, modules: a.modules });
	await app.press("id:sidebar >> 旅行");
	await app.waitFor("相机");
	await app.type("label:查找", "护");
	await app.waitFor("相机", { state: "gone" });
	await app.waitFor("护照");
	const order = () => app.texts().filter((text) => text === "甲" || text === "乙").join("");
	expect(order()).toBe("甲乙");
	await app.press("label:按票价排序");
	await app.waitUntil(() => order() === "乙甲");
	await app.press("label:登机");
	expect(a.sent.some((m) => m.includes('"type":"act"') && m.includes('"action":"toggle"') && m.includes('"id":"s1"'))).toBe(true);
	a.close();
});

// ---- the phone's Places drawer --------------------------------------------------

test("a swipe to the right opens Places, one to the left closes it, and one let go halfway changes nothing", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("Hello");
	expect(app.count("id:places")).toBe(0);
	// Let go at rest before halfway, it goes back; the same way with speed is a flick, and opens.
	await app.dragAndHold("id:thread", { x: 60 });
	await app.wait(100);
	await app.drop();
	await app.waitFor("id:places", { state: "gone" });
	await app.drag("id:thread", { x: -200 });
	expect(app.count("id:places")).toBe(0);
	await app.drag("id:thread", { x: 260 });
	await app.waitFor("id:place-board");
	await app.drag("id:places", { x: -220 });
	await app.waitFor("id:places", { state: "gone" });
});

test("a tap on the Thread beside the drawer closes it, and only that", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "user", id: "u1", text: "Hello", source: "typed" }], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("id:open-places");
	await app.press("id:places-drawer-close", { position: { x: 20, y: 400 } });
	await app.waitFor("id:places", { state: "gone" });
	await app.waitFor("Hello");
});

test("a place chosen in the drawer opens as the drawer closes, and a swipe to the right there opens the drawer again", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("id:open-places");
	// Each page the drawer opens, Search and Settings too: what was chosen there goes back there.
	for (const [choice, page] of [["place-tasks", "tasks"], ["place-board", "board"], ["places-settings", "settings"], ["places-search", "search"], ["place-notes", "notes"]] as const) {
		await app.press(`id:${choice}`);
		await app.waitFor(`id:${page}`);
		await app.waitFor("id:places", { state: "gone" });
		await app.drag(`id:${page}`, { x: 260 });
		await app.waitFor("id:places");
		expect(app.count(`id:${page}`)).toBe(1);
	}
	// The place that shows already: the drawer only closes over it.
	await app.press("id:place-notes");
	await app.waitFor("id:places", { state: "gone" });
	expect(app.count("id:notes")).toBe(1);
	await app.press("id:open-places");
	await app.press("id:place-thread");
	await app.waitFor("id:places", { state: "gone" });
	await app.waitFor("id:notes", { state: "gone" });
});

test("a page opened from another page keeps Back, and a swipe to the right there never opens the drawer", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.press("id:open-search");
	await app.waitFor("id:search");
	expect(app.count("id:open-thread")).toBe(0);
	await app.drag("id:search", { x: 260 });
	expect(app.count("id:places")).toBe(0);
	await app.back();
	await app.waitFor("id:search", { state: "gone" });
	// Above a place too: a page of Settings goes back to Settings, and only there does a swipe open the drawer.
	await app.press("id:open-places");
	await app.press("id:places-settings");
	await app.waitFor("id:settings");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("Appearance");
	await app.waitFor("Language");
	await app.drag("Language", { x: 260 });
	expect(app.count("id:places")).toBe(0);
	await app.back();
	await app.waitFor("Language", { state: "gone" });
	await app.drag("id:settings", { x: 260 });
	await app.waitFor("id:places");
});

test("Search takes the keys once its page stands still, from the header and from the drawer", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules, clock: {} });
	const typed = () => app.value("label:Search this Thread");
	await app.press("id:open-search");
	await app.clock!.runFor(1500);
	await app.keyboard.press("a");
	expect(typed()).toBe("a");
	await app.back();
	await app.clock!.runFor(1500);
	await app.press("id:open-places");
	await app.clock!.runFor(1500);
	app.clock!.pause();
	await app.press("id:places-search");
	// The page stands under the drawer, which has yet to close over it.
	await app.clock!.runFor(200);
	expect(app.count("id:places")).toBe(1);
	await app.keyboard.press("b");
	expect(typed()).toBe("");
	await app.clock!.runFor(800);
	expect(app.count("id:places")).toBe(0);
	await app.keyboard.press("c");
	expect(typed()).toBe("c");
});

test("a place's header has the Thread one tap away, and the Thread is as it was left", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.type("id:composer", "Half a thought");
	await app.press("id:open-places");
	await app.press("id:place-board");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("id:open-thread");
	await app.waitFor("id:board", { state: "gone" });
	expect(app.value("id:composer")).toBe("Half a thought");
	// Android's back button leaves a place for the Thread as well.
	await app.press("id:open-places");
	await app.press("id:place-tasks");
	await app.waitFor("id:places", { state: "gone" });
	await app.back();
	await app.waitFor("id:tasks", { state: "gone" });
	expect(app.count("id:places")).toBe(0);
});

test("the Thread keeps the reading position through a trip to a place", async () => {
	const items = Array.from({ length: 40 }, (_, i) => ({ kind: "user", id: `u${i}`, text: `Message number ${i}`, source: "typed" }));
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items, hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules });
	await app.waitFor("Message number 39");
	await app.scroll("id:thread", -900);
	const at = () => app.layout("Message number 25")?.y;
	const before = at();
	expect(before !== undefined).toBe(true);
	await app.press("id:open-places");
	await app.press("id:place-board");
	await app.waitFor("id:places", { state: "gone" });
	await app.press("id:open-thread");
	await app.waitFor("id:board", { state: "gone" });
	expect(at()).toBe(before);
});

test("the drawer opens and closes with less motion too", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./App.tsx", { modules: a.modules, reducedMotion: true });
	await app.press("id:open-places");
	await app.press("id:place-routines");
	await app.waitFor("id:routines");
	await app.waitFor("id:places", { state: "gone" });
});

// ---- the Board ------------------------------------------------------------------

/** Pinned pages in order, then one that isn't pinned and one that is archived; `more` adds others. */
function boardPages(more: unknown[] = []) {
	const base = { botId: "jarvis", icon: "list", status: "active", rev: 1, tainted: false, updatedAt: 1, history: [] };
	const list = { ...base, id: "list", title: "Groceries", summary: "2 left", pin: { order: 0, size: "small" }, model: { items: [{ id: "i1", text: "Oat milk", done: false }] }, views: { card: { List: { each: "$.items", row: { Check: { value: "$.done", label: "$.text", action: { run: "toggle", args: { id: "$.id" } } } } } } } };
	const water = { ...base, id: "water", title: "Water", summary: "Water: 0 ml today", pin: { order: 1, size: "medium" }, model: { latest: "0 ml", chart: [0, 200, 0] }, views: { card: { Stack: [{ Metric: { value: "$.latest" } }, { Chart: { kind: "line", values: "$.chart" } }] } } };
	const trip = { ...base, id: "trip", title: "Lisbon", summary: "In 9 days", pin: { order: 2, size: "medium" }, model: {}, views: { card: { Text: "Flights booked" } } };
	return [list, water, trip, { ...trip, id: "loose", title: "Gift ideas", summary: "3 ideas", pin: undefined }, { ...trip, id: "old", title: "Old packing", summary: "Empty", status: "archived", pin: undefined }, ...more];
}

async function openBoard(pages: unknown[], platform: "ios" | "macos" = "macos") {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, artifacts: pages }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "act" || m.type === "artifact" ? null : undefined), platform === "macos" ? "mac" : "phone");
	const app = await open("./App.tsx", platform === "macos" ? { platform, width: 1180, height: 1200, modules: a.modules } : { modules: a.modules });
	if (platform === "macos") await app.press("id:nav-board");
	else {
		await app.press("id:open-places");
		await app.press("id:place-board");
	}
	await app.waitFor("id:board");
	return { a, app, sent: (type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).filter((m) => m.type === type) };
}

test("the Board says each thing once: a summary only where the view doesn't, pinned pages only as tiles", async () => {
	const { a, app } = await openBoard(boardPages(), "ios");
	await app.waitFor("2 left");
	await app.waitFor("0 ml");
	expect(app.texts()).not.toContain("Water: 0 ml today");
	expect(app.texts().filter((text) => text === "Water").length).toBe(1);
	await app.waitFor("Gift ideas");
	expect(app.texts()).not.toContain("Old packing");
	await app.press("id:board-archived");
	await app.waitFor("Old packing");
	// Few pages need no search.
	expect(app.count("label:Search pages")).toBe(0);
	a.close();
});

test("a tap on a tile opens its page, and one on a control in it only works the control", async () => {
	const { a, app, sent } = await openBoard(boardPages(), "ios");
	await app.press("label:Oat milk");
	expect(sent("act").length).toBe(1);
	await app.waitFor("id:board-grid");
	expect(app.count("id:artifact-page")).toBe(0);
	await app.press("Flights booked");
	await app.waitFor("id:artifact-page");
	a.close();
});

test("the Mac's Board: a tile's menu, a drag to another's place, and a pin for the others", async () => {
	const { a, app, sent } = await openBoard(boardPages());
	await app.rightClick("id:tile-water");
	await app.press("Large");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "water", op: "resize", size: "large" });
	await app.drag("id:tile-trip", "id:tile-list");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "trip", op: "move", delta: -2 });
	await app.press("id:pin-loose");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "loose", op: "pin" });
	a.close();
});

test("Edit arranges the Board as a list: sizes, a grip, a minus and a plus", async () => {
	const { a, app, sent } = await openBoard(boardPages());
	await app.press("id:board-edit-toggle");
	await app.waitFor("id:board-edit");
	expect(app.count("id:board-grid")).toBe(0);
	await app.press("id:edit-water >> label:Small");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "water", op: "resize", size: "small" });
	await app.drag("id:grip-list", "id:edit-trip");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "list", op: "move", delta: 1 });
	await app.press("id:unpin-trip");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "trip", op: "unpin" });
	await app.press("id:add-loose");
	expect(sent("artifact").at(-1)).toMatchObject({ id: "loose", op: "pin" });
	await app.press("id:board-edit-toggle");
	await app.waitFor("id:board-grid");
	a.close();
});

test("from eight pages on the Board has a search, which finds pinned and archived pages too", async () => {
	const loose = (n: number) => ({ ...(boardPages()[3] as object), id: `n${n}`, title: `Page ${n}`, summary: "" });
	const { a, app } = await openBoard(boardPages([loose(1), loose(2), loose(3)]));
	await app.type("label:Search pages", "gro");
	await app.waitFor("id:board-grid", { state: "gone" });
	await app.waitFor("id:page-list");
	await app.clear("label:Search pages");
	await app.type("label:Search pages", "old");
	await app.waitFor("Archived · Empty");
	await app.type("label:Search pages", "zzz");
	await app.waitFor("No matching pages");
	a.close();
});

for (const platform of ["ios", "macos"] as const)
	test(`an empty Board offers kinds of page, which begin the request in the composer (${platform})`, async () => {
		const { a, app } = await openBoard([], platform);
		await app.press("id:begin-checklist");
		await app.waitFor("id:composer");
		await app.waitUntil(() => app.texts().some((text) => text.includes("Make me a checklist for")));
		a.close();
	});
