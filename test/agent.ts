// The native module, replaced by a scripted agent, and what it says: shared by the tests that open the app.
import type { open } from "nsh/test";

const device = { kind: "phone", platform: "ios", simulator: true, dataDir: "/Users/ana/Library/Application Support/dev.divergent.app/tenants/me", vaultDir: "/tmp/vault", defaultVault: "/tmp/vault" };

export function agent(keys: Record<string, boolean>, messages: unknown[], replies?: (message: { type: string; [key: string]: unknown }) => unknown, kind = "phone") {
	/** What the system says of reading the location. */
	const location = { access: "default" };
	/** The agent names the bot of every Thread; a test that names none means Jarvis. */
	const line = (m: unknown) => JSON.stringify(["thread", "live"].includes((m as { type?: string }).type ?? "") ? { botId: "jarvis", ...(m as object) } : m);
	/** It sends every bot's Thread, an empty one too: here, those of the other bots a test gave none. */
	const threads = new Set(["jarvis", ...messages.map((m) => m as { type?: string; botId?: string }).filter((m) => m.type === "thread").map((m) => m.botId ?? "jarvis")]);
	const lines = (m: unknown) => {
		const { type, bots = [] } = m as { type?: string; bots?: { id: string }[] };
		const fresh = type === "state" ? bots.filter((b) => !threads.has(b.id)) : [];
		for (const b of fresh) threads.add(b.id);
		return [...fresh.map((b) => line({ type: "thread", botId: b.id, items: [], hasEarlier: false })), line(m)];
	};
	const queue: string[] = messages.flatMap(lines);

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
	/** What the native side was asked to do with the system's notifications and in the background, in order. */
	const system: { name: string; args: unknown[] }[] = [];
	const asked = (name: string, answer: unknown) => (...args: unknown[]) => {
		system.push({ name, args });
		return answer;
	};
	/** The documents of the pages whose picture was drawn. */
	const drawn: { html: string; width: number; height: number }[] = [];
	const relay = { address: null as string | null, token: false };
	const hubState = { role: "hub", name: "Studio", tunnel: "running", error: null, paired: [{ id: "d1", name: "Old iPad", platform: "ios", pairedAt: 1, connected: true }] as { id: string; name: string; platform: string; pairedAt: number; connected: boolean }[] };
	const pairing = { state: "none" };
	const link = { paired: false, joining: "none", polls: 0, reachable: true };
	return {
		location,
		sent,
		languages,
		kitCalls,
		system,
		drawn,
		/** Delivers a message as if the native side sent it. */
		push(message: unknown) {
			queue.push(...lines(message));
		},
		/** The device being paired reaches the Mac: until then Pair a Device waits, however long a step takes. */
		deviceArrives() {
			pairing.state = "confirm";
		},
		/** Lets the test end: the channel stops waiting for replies. */
		close() {
			closed = true;
		},
		modules: {
			"divergent-native": {
				"Agent.start": { ...device, kind, platform: kind === "mac" ? "macos" : kind === "android" ? "android" : "ios", ...(kind === "android" && { kind: "phone", pairs: false }) },
				"Agent.keys": keys,
				"Agent.locationAccess": async () => location.access,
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
				// At once, even with nothing: the app asks again in 50 ms. A step of a test ends when the app is idle, and while a
				// call waits for its answer it never is, so holding this one would make every step take nsh's limit of 2 s.
				"Agent.next": () => (closed ? new Promise(() => {}) : queue.splice(0)),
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
				"Agent.mirrorReminders": asked("mirrorReminders", 0),
				"Agent.showAlert": asked("showAlert", true),
				"Agent.clearAlerts": asked("clearAlerts", undefined),
				"Agent.keepWorking": asked("keepWorking", true),
				"Agent.refreshAt": asked("refreshAt", undefined),
				// As the native side would: small enough already, and as JPEG.
				"Agent.fitPhoto": async (data: string) => ({ data, type: "image/jpeg" }),
				"Agent.readPdf": async () => ({ pages: [{ number: 1, text: "Ferry times" }, { number: 2, text: "a".repeat(20_000) }, { number: 4, text: "b".repeat(20_000), recognised: true }], skipped: [3] }),
				"Agent.readDropped": async (uri: string) => {
					const name = decodeURIComponent(uri.split("/").pop()!);
					if (!/\.(txt|png|pdf)$/.test(name)) throw new Error("Only photos (JPEG, PNG, GIF, WebP), PDFs and text documents can be attached.");
					return { name, data: "aGk=" };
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
				"Agent.pairStatus": () => {
					if (pairing.state === "confirm") return { state: "confirm", name: "Ana's iPhone", platform: "ios", code: "314159", replaces: "Old iPhone" };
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
				"Agent.drawPage": async (html: string, width: number, height: number) => {
					drawn.push({ html, width, height });
					return "data:image/png;base64,iVBORw0KGgo=";
				},
				"Agent.authenticate": async () => true,
				"Agent.removeKey": async () => undefined,
			},
		},
	};
}

export const state = {
	type: "state",
	status: "running",
	bots: [{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: false, busy: false, folder: "Jarvis" }],
	primary: "jarvis",
	handoffs: {},
	rooms: [],
	keyed: ["deepseek"],
	tiers: { fast: null, smart: null, cheap: null, classifier: null },
	models: { fast: [], smart: [], cheap: [], classifier: [] },
	primaryProvider: "deepseek",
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

/** What an app shown in Simplified Chinese still has in English, on screen or said by screen readers, once `names` (and
 * Apple's and Divergent's own) are taken out. */
export function englishIn(app: Awaited<ReturnType<typeof open>>, names: string[] = []): string[] {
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

/** The app in Simplified Chinese with everything it can show: what the agent and the user wrote is Chinese too, so any
 * English left is the UI's own. */
export function chineseAgent(extra: { state?: Record<string, unknown>; items?: unknown[]; live?: Record<string, unknown> } = {}, kind = "phone", replies: (m: { type: string; [key: string]: unknown }) => unknown = () => undefined) {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const bots = [state.bots[0], { ...state.bots[0], id: "home", name: "管家", folder: "home" }];
	const task = (id: string, status: string, role: string, reports: unknown[] = []) => ({ id, botId: "jarvis", role, tier: "fast", title: `查渡轮${id}`, brief: "查一下渡轮", status, reports, createdAt: at, updatedAt: at + 65_000 });
	const routine = (id: string, status: string, kind: string) => ({ id, botId: "jarvis", name: `简报${id}`, schedule: "每天", status, action: kind === "notify" ? { kind, text: "喝水" } : { kind, instruction: "写简报" }, delivery: "always", nextAt: at, lastOutcome: "正常", runs: 1, trigger: { kind: "cron" } });
	const artifact = (id: string, more: Record<string, unknown> = {}) => ({ id, botId: "jarvis", title: `行李${id}`, icon: "list", status: "active", rev: 2, tainted: true, updatedAt: at, summary: "三件", model: { items: [] }, views: { card: { List: { each: "$.items" } } }, ...more });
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

export const inChinese = { locale: "zh-Hans-CN", height: 9000 } as const;

export const twoBots = {
	...state,
	bots: [
		{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: true, busy: false, folder: "Jarvis" },
		{ id: "homelab", name: "Homelab", description: "Looks after the home server", persona: "", handoffs: true, busy: false, folder: "Homelab" },
	],
	handoffs: { h1: { id: "h1", from: "jarvis", to: "homelab", fromName: "Jarvis", toName: "Homelab", request: "How full is the disk?", answer: "The disk is 62% full.", status: "answered", at: 1 } },
};

/** A Thread of `count` messages, each with an answer a few screens' worth of them can't show at once. */
export const conversation = (count: number) =>
	Array.from({ length: count }, (_, i) => [
		{ kind: "user", id: `u${i}`, text: `Question ${i}`, source: "typed" },
		{ kind: "answer", id: `a${i}`, steps: [], text: `**Answer ${i}** begins here.\n\n${"A line of the answer that goes on for a while. ".repeat(60)}` },
	]).flat();
