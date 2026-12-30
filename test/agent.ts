// The native module, replaced by one whose device belongs to a space with a scripted agent, and what that says: shared by
// the tests that open the app.
import type { open } from "nsh/test";

const device = { kind: "phone", platform: "ios", simulator: true, joins: true };
/** What the native side says of a space it is connected to. */
export const inSpace = { member: true, reach: "connected", problem: null, lastSeen: 1, spaceId: "s1", deviceId: "0101010101010101", devices: [{ id: "0101010101010101", name: "Ana's iPhone", platform: "ios", own: true }], unsaved: false, joining: null, pairing: null };

/** And of a device that has none. */
export const noSpace = { member: false, devices: [], unsaved: false, joining: null, pairing: null };

export function agent(_keys: Record<string, boolean>, messages: unknown[], replies?: (message: { type: string; [key: string]: unknown }) => unknown, kind = "phone") {
	/** What the system says of reading the location. */
	const location = { access: "default" };
	/** The agent names the bot of every Thread; a test that names none means Jarvis. */
	const line = (m: unknown) => {
		const { type = "" } = m as { type?: string };
		const message = ["thread", "live"].includes(type) ? { botId: "jarvis", ...(m as object) } : m;
		return JSON.stringify(type.startsWith("space-") || type === "open-thread" ? message : { type: "space-message", message });
	};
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
	/** The messages the native side keeps until they are sent. */
	const waiting = new Map<string, string>();
	/** Each language the native side was told the app shows. */
	const languages: string[] = [];
	const loginState = { available: true, keepRunning: false, managed: true };
	let closed = false;
	/** What the native side was asked to do with the system's notifications and in the background, in order. */
	const system: { name: string; args: unknown[] }[] = [];
	const asked = (name: string, answer: unknown) => (...args: unknown[]) => {
		system.push({ name, args });
		return answer;
	};
	/** The documents of the pages whose picture was drawn. */
	const drawn: { html: string; width: number; height: number }[] = [];
	return {
		location,
		sent,
		waiting,
		languages,
		system,
		drawn,
		/** Delivers a message as if the native side sent it. */
		push(message: unknown) {
			queue.push(...lines(message));
		},
		/** Lets the test end: the channel stops waiting for replies. */
		close() {
			closed = true;
		},
		modules: {
			"divergent-native": {
				"Agent.start": { ...device, kind, platform: kind === "mac" ? "macos" : kind === "android" ? "android" : "ios", ...(kind === "android" && { kind: "phone" }) },
				"Agent.spaceStatus": () => ({ ...inSpace }),
				"Agent.spaceWake": () => undefined,
				"Agent.spaceRest": asked("spaceRest", undefined),
				"Agent.spaceShare": asked("spaceShare", undefined),
				"Agent.photosPage": asked("photosPage", { status: "granted", looked: 0, total: 0, photos: [] }),
				"Agent.photosPicture": asked("photosPicture", null),
				"Agent.copySecret": asked("copySecret", undefined),
				"Agent.spaceNoticed": asked("spaceNoticed", undefined),
				"Agent.stayConnected": async (on: boolean) => void system.push({ name: "stayConnected", args: [on] }),
				"Agent.batteryUnrestricted": () => false,
				"Agent.askBattery": asked("askBattery", undefined),
				"Agent.spaceQueue": async () => [...waiting.values()],
				"Agent.spaceQueuePut": async (id: string, message: string) => void waiting.set(id, message),
				"Agent.spaceQueueRemove": async (id: string) => void waiting.delete(id),
				"Agent.spaceCopySize": async () => 2048,
				"Agent.spaceClearCopy": async () => undefined,
				"Agent.spaceOpenCopy": async () => true,
				"Agent.locationAccess": async () => location.access,
				"Agent.orderSelectionMenu": asked("orderSelectionMenu", undefined),
				"Agent.setLanguage": (language: string) => void languages.push(language),
				"Agent.spaceSend": (message: string) => {
					sent.push(message);
					const m = JSON.parse(message) as { type: string; requestId?: string; command?: { type: string }; [key: string]: unknown };
					const result = replies?.(m.type === "bot-request" ? (m.command as never) : m);
					if (result !== undefined && m.requestId) {
						queue.push(line({ type: "reply", requestId: m.requestId, ok: true, result }));
					}
					return undefined;
				},
				// At once, even with nothing: the app asks again in 50 ms. A step of a test ends when the app is idle, and while a
				// call waits for its answer it never is, so holding this one would make every step take nsh's limit of 2 s.
				"Agent.next": () => (closed ? new Promise(() => {}) : queue.splice(0)),
				// Authentication passes; the message goes as `send` would, marked authenticated.
				"Agent.spaceConfirm": async (message: string) => {
					const m = JSON.parse(message) as { type: string; requestId?: string; [key: string]: unknown };
					sent.push(JSON.stringify({ ...m, authenticated: true }));
					const result = replies?.(m.type === "bot-request" ? (m.command as never) : m);
					if (result !== undefined && m.requestId) queue.push(line({ type: "reply", requestId: m.requestId, ok: true, result }));
					return true;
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
				// As the native side would: small enough already, and as JPEG.
				"Agent.fitPhoto": async (data: string) => ({ data, type: "image/jpeg" }),
				"Agent.readPdf": async () => ({ pages: [{ number: 1, text: "Ferry times" }, { number: 2, text: "a".repeat(20_000) }, { number: 4, text: "b".repeat(20_000), recognised: true }], skipped: [3] }),
				"Agent.readDropped": async (uri: string) => {
					const name = decodeURIComponent(uri.split("/").pop()!);
					if (!/\.(txt|png|pdf)$/.test(name)) throw new Error("Only photos (JPEG, PNG, GIF, WebP), PDFs and text documents can be attached.");
					return { name, data: "aGk=" };
				},
				"Agent.bringToFront": () => undefined,
				"Agent.qr": () => "data:image/png;base64,iVBORw0KGgo=",
				"Agent.drawPage": async (html: string, width: number, height: number) => {
					drawn.push({ html, width, height });
					return "data:image/png;base64,iVBORw0KGgo=";
				},
				"Agent.authenticate": async () => true,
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
	const own = ["Jarvis", "Divergent", "iPhone", "iPad", "Mac", "macOS", "Markdown", "App", "MCP", "SSH", "API", "AI", "ID", "KB", "CSV", "JSON", "SQLite"];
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
	return agent({ deepseek: true }, [full, { type: "thread", items: extra.items ?? [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null, ...extra.live }], replies, kind);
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
