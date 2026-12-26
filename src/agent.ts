// The UI's client of the agent in this app (docs/architecture/host.md "Client protocol"). Signals here are the only
// copy of agent state the UI keeps; it changes them only from the agent's messages. Writes go through `send`/`request`.

import { batch, computed, effect, platform, signal, Storage, untracked, UrlScheme } from "nsh";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";
import { type Said, say } from "./said";
import { errorText } from "./errors";
import { plainExcerpt } from "./format";
import { type AlertKind, keepWorking, notificationAccess, onAlertPress, reminderChannel, showAlert, watchNotificationAccess } from "./notifications";
import { recallPins } from "./pins";
import { glideNextLayout } from "./ui/motion";

export type Step = { id: string; kind: "tool" | "thinking" | "note"; label: Said; icon: string; status: "running" | "done" | "error" | "declined"; detail?: string; count?: number };
/** A passage of an earlier answer a message points at; `[^1]` in the message marks where the first one sits. */
export type Citation = { entry: number; text: string; comment?: string };

/** A photo or a document a message carried, by its ID in the vault. */
export type Attached = { id: string; name: string; kind: "photo" | "document" };

export type Item =
	| { kind: "user"; id: string; text: string; source: string; citations?: Citation[]; attachments?: Attached[] }
	| { kind: "handoff"; id: string; from: string; fromName: Said; text: string; roomId?: string }
	| { kind: "answer"; id: string; preamble?: string; preambleEntry?: number; steps: Step[]; text: string; entry?: number }
	| { kind: "card"; id: string; card: Card };

export type Card =
	| { type: "weather"; place: Said; source: string; sourceUrl: string; localTime: string; current?: { temp: number; code: number; label: string; wind?: number; feels?: number }; days: { date: string; min: number; max: number; code: number; label: string; rain?: number }[] }
	| { type: "task"; taskId: string }
	| { type: "routine-created"; routineId: string; name: string; schedule: Said; draft: boolean }
	| { type: "reminder"; routineId: string; text: string; at: number }
	| { type: "routine-result"; routineId: string; name: string; text: string; at: number }
	| { type: "decision"; decisionId: string }
	| { type: "approval"; approvalId: string }
	| { type: "persona-suggested"; proposalId: string; text: string }
	| { type: "vault-conflict"; path: string; copy: string }
	| { type: "kit-applied"; name: Said; set: Said[]; waiting: Said[] }
	| { type: "notice"; title: Said; text: Said; tone?: "warning" | "danger" | "neutral" }
	| { type: "memory"; text: string; kind: "fact" | "persona" }
	| { type: "handoff"; handoffId: string; direction: "asked" | "reply" };

export type Live = { startedAt: number; label: Said; steps: Step[]; thinking?: string; text?: string; preamble?: string; waiting?: string };
export type LiveState = { live: Live | null; busy: boolean; failure: { reason: string; detail?: string; text: Said } | null };

export type Task = {
	id: string;
	botId: string;
	role: string;
	title: string;
	brief: string;
	status: "queued" | "running" | "needs_decision" | "blocked" | "done" | "failed" | "stopped";
	tier: string;
	reports: { status: string; summary: string; result?: unknown; artifacts?: string[]; at: number }[];
	createdAt: number;
	updatedAt: number;
};
export type Routine = {
	id: string;
	botId: string;
	name: string;
	schedule: Said;
	status: "enabled" | "paused" | "draft" | "done";
	action: { kind: "notify"; text: string } | { kind: "run"; instruction: string };
	delivery: string;
	nextAt?: number;
	lastAt?: number;
	lastOutcome?: Said;
	runs: number;
	trigger: { kind: string; at?: string; every?: string; time?: string; days?: number[] };
	tz?: string;
};
export type ViewNode = unknown;
export type Artifact = {
	id: string;
	botId: string;
	title: string;
	icon: string;
	status: "active" | "archived";
	pin?: { order: number; size: "small" | "medium" | "large" };
	rev: number;
	tainted: boolean;
	updatedAt: number;
	blueprint?: string;
	summary: string;
	/** It has an HTML page, last changed at this revision. The page itself is read when it opens. */
	htmlRev?: number;
	model: Record<string, unknown>;
	error?: string;
	views: { card: ViewNode; page?: ViewNode };
};
export type Approval = { id: string; key?: string; botId: string; tool: string; title: Said; detail: Said; admin: boolean; canAlways: boolean; origin: string; until: number; createdAt: number };
export type Decision = { id: string; botId: string; question: string; options: { id: string; label: string }[]; default: string; until: number };
export type ModelRef = { provider: string; modelId: string; name: string; saved: boolean; /** The tier's model with no saved choice. */ defaultName: string | null };
/** A setup a tier offers for a keyed provider (runtime.md "The model catalog"): a model, the level it thinks at, and the
 * OpenRouter providers it is limited to (empty for any). */
export type AvailableModel = { provider: string; id: string; name: string; vendor: string | null; reasoning: boolean; images: boolean; contextWindow: number; cost: { input: number; output: number }; thinking: string; providers: string[] };
export type AppState = {
	status: "starting" | "running" | "needs-key" | "failed";
	bots: Bot[];
	/** The primary bot: at the top of the list, and the one what is outside the window goes to. */
	primary?: string;
	mcp: McpServer[];
	/** The Mac's SSH hosts; null on iPhone and iPad. */
	ssh: SshHost[] | null;
	/** The Mac's local shell; null on iPhone and iPad. */
	shell: { enabled: boolean; user: string | null } | null;
	handoffs: Record<string, Handoff>;
	rooms: Room[];
	keyed: string[];
	tiers: Record<"fast" | "smart" | "cheap" | "classifier", ModelRef | null>;
	models: Record<"fast" | "smart" | "cheap" | "classifier", AvailableModel[]>;
	/** Whether the model that answers in a Thread takes photos; a Mac's agent from before attachments doesn't say. */
	seesImages?: boolean;
	primaryProvider: string | null;
	/** Device tool groups turned on, their write policies, and the Tasks provider. */
	toolGroups?: Record<string, boolean>;
	toolPolicies?: Record<string, string>;
	tasksProvider?: string | null;
	inactivityDays: number;
	grants: { botId: string; tool: string; createdAt: number }[];
	tasks: Task[];
	routines: Routine[];
	artifacts: Artifact[];
	approvals: Approval[];
	answeredApprovals: Record<string, { title: Said; detail: Said; allowed: boolean }>;
	decisions: Decision[];
	answeredDecisions: Record<string, { question: string; options: { id: string; label: string }[]; chosen?: string }>;
	/** Rules stow suggested for the Persona, by ID: still open, or how you answered. */
	proposals: Record<string, "open" | "added" | "dismissed">;
	reminders: { id: string; at: number; title: Said; body: string; botId: string }[];
	/** When the next routine is due that needs the agent, not only the system. */
	refreshAt?: number | null;
	vault: { location: string };
	blueprints: { name: string; description: string; title: string; icon?: string }[];
};
export type McpStatus = "connecting" | "online" | "offline" | "refused" | "off" | "needs-key" | "skipped" | "not-here";
/** One MCP server as Settings shows it. Its token never appears, only whether one is saved. */
export type McpServer = {
	id: string;
	name: string;
	kind: "http" | "stdio";
	url: string | null;
	command: string | null;
	args: string[];
	env: Record<string, string>;
	description: string;
	policy: "allow" | "ask" | "review";
	/** The bots it is limited to; null: every bot's. */
	bots: string[] | null;
	enabled: boolean;
	builtin: "amap" | null;
	status: McpStatus;
	error: Said | null;
	toolCount: number;
	tools: { name: string; title: string | null; readOnly: boolean }[];
	hasToken: boolean;
	plainHttp: boolean;
};
export type SshHost = { id: string; alias: string; user: string | null; port: number | null; policy: "read" | "allow" | "ask" | "review"; /** As a server's. */ bots: string[] | null; rev: number };
/** `look`: the color and symbol chosen for it; none until then (`src/components/look.ts` draws one from its ID). */
export type Bot = {
	id: string;
	name: string;
	description: string;
	persona: string;
	look?: { color: string; symbol?: string } | null;
	handoffs: boolean;
	busy: boolean;
	folder: string;
	/** When its Thread last moved, the last thing said there, and whether that came unseen. */
	at?: number;
	last?: { at: number; text: Said; mine: boolean } | null;
	unread?: boolean;
};
export type Room = {
	id: string;
	name: string;
	members: { id: string; name: Said }[];
	rev: number;
	discussion: { status: "running" | "ended"; round: number; turns: number; current: string | null; currentName: string | null; endedReason: Said | null } | null;
};
export type RoomMessage = { id: string; author: string; authorName: Said; text: Said; replyTo: string | null; replyToText: Said | null; at: number };
export type Handoff = { id: string; from: string; to: string; fromName: Said; toName: Said; request: string; answer: string | null; status: "waiting" | "answered" | "unanswered"; at: number };
export type Device = { kind: "phone" | "tablet" | "mac"; platform: string; simulator: boolean; pairs?: boolean; joins?: boolean; dataDir: string; vaultDir: string; defaultVault: string };

/** The one a message is for when it is about this device rather than one of its bots. */
export const DEVICE = null;
const IDLE: LiveState = { live: null, busy: false, failure: null };
const NO_ITEMS: Item[] = [];

const device = signal<Device | null>(null);
/** The bot this window shows (bots.md: the app switches bots like chats). */
const selectedBot = signal("");
const itemsByBot = signal<Record<string, Item[]>>({});
const earlierByBot = signal<Record<string, boolean>>({});
const liveByBot = signal<Record<string, LiveState>>({});
const state = signal<AppState | null>(null);

/** Where a window's Thread comes from: this device's agent, or a Mac hub this device is paired to
 * (devices.md "Using a hub's bots"). A hub's view is held only in memory while it shows. */
type Store = {
	itemsByBot: typeof itemsByBot;
	earlierByBot: typeof earlierByBot;
	liveByBot: typeof liveByBot;
	state: typeof state;
};
const localStore: Store = { itemsByBot, earlierByBot, liveByBot, state };
const hubStore: Store = { itemsByBot: signal({}), earlierByBot: signal({}), liveByBot: signal({}), state: signal<AppState | null>(null) };
/** This device's space on a server, as the native side last said. */
const spaceState = signal<SpaceStatus>({ member: false, devices: [], joining: null, pairing: null });
/** This device just joined: the window turns to the space's first bot. */
let arrived = false;
/** The hub whose bot this window shows, or null for this device's own. */
const selectedHub = signal<string | null>(null);
const store = () => (selectedHub() ? hubStore : localStore);
/** Read again with every state: the agent's `keyed` names only the model providers, and nothing else says that another
 * service's key came or went. The same keys are no change. */
const keys = signal<Record<string, boolean>>({}, { equals: (a, b) => Object.keys(a).length === Object.keys(b).length && Object.entries(a).every(([service, there]) => b[service] === there) });
const fatal = signal<string | null>(null);
const ready = signal(false);

/** This device, once the agent started. */
export const currentDevice = () => device();
/** The bot this window shows. */
export const currentBot = () => selectedBot();
/** Its record, once the agent (or the hub) sent the bots. */
export const currentBotRecord = () => store().state()?.bots.find((b) => b.id === selectedBot());
/** The hub this window shows a bot of, or null. */
export const currentHub = () => selectedHub();
/** The hub's state while this device is paired and it was reached (the list's On <Mac name> section). */
export const hubState = () => hubStore.state();
/** The bot this window last showed, kept on the device so the app opens where it was left (devices.md "Using a hub's
 * bots"): who it is, to name it before the Mac has sent its bots, and nothing it said. */
type LastBot = Pick<Bot, "id" | "name" | "look"> & { hub: string | null; mac?: string };
const lastBot = signal<LastBot | null>(null);
/** Who the bot shown is: its record, or until the paired Mac has sent it, what this device remembers. */
export const currentBotFace = (): Pick<Bot, "id" | "name" | "look"> => {
	const last = lastBot();
	return currentBotRecord() ?? (last?.id === selectedBot() && last.hub === selectedHub() ? last : { id: selectedBot(), name: "" });
};
/** The paired Mac's name. */
export const macName = () => hubReach()?.hubName ?? lastBot()?.mac ?? "Mac";
/** The paired Mac can't be reached now; not while it is still being dialed. */
export const macAway = () => hubReach() !== null && hubReach()!.reach !== "connected" && hubReach()!.reach !== "connecting";
/** The window shows a bot of the Mac, which hasn't sent its bots since the app opened. */
export const macUnknown = () => selectedHub() !== null && hubStore.state() === null;
/** The paired Mac's bots, or while it has sent none the one the window shows. */
export const macBots = (): Bot[] => (macUnknown() ? [{ description: "", persona: "", handoffs: false, busy: false, folder: "", ...currentBotFace() } as Bot] : inOrder(hubStore.state()));
/** Where the bot shown runs, on a device with a paired Mac, where that has to be said ("On This iPhone", "On Studio"). */
export const currentBotWhere = () =>
	selectedHub() ? (macAway() ? t("bots.cantReach", { mac: macName() }) : t("bots.onHub", { mac: macName() })) : hubReach() ? t(`bots.here.${deviceWording()}`) : undefined;
/** The bot's name with where it runs, on one line, for a hub's bot ("Jarvis · On Studio"). */
export const currentBotTitle = () => [currentBotFace().name, selectedHub() && t("bots.onHub", { mac: macName() })].filter(Boolean).join(" · ");
/** There is another bot to turn to, here or on the paired Mac. */
export const severalBots = () => (state()?.bots.length ?? 0) + (hubReach() || selectedHub() ? macBots().length : 0) > 1;
/** The bots as every list shows them: the primary one, then by when their Threads last moved. */
export function inOrder(s: Pick<AppState, "bots" | "primary"> | null): Bot[] {
	return [...(s?.bots ?? [])].sort((a, b) => Number(b.id === s?.primary) - Number(a.id === s?.primary) || (b.at ?? 0) - (a.at ?? 0));
}
/** This device's primary bot, whichever bot the window shows. */
export const primaryBot = () => inOrder(state())[0];

let chosen = false;
/** Shows another bot's Thread, Board, tasks and routines in this window: one of this device's, or with `hubId` one of the
 * paired Mac's, which opens the tunnel. */
export function selectBot(botId: string, hubId: string | null = null) {
	chosen = true;
	turnTo(botId, hubId);
}

function turnTo(botId: string, hubId: string | null) {
	batch(() => {
		selectedHub.set(hubId);
		selectedBot.set(botId);
	});
	if (hubId && !inSpace()) void Promise.resolve().then(() => Agent.hubConnect()).catch(() => {});
	sendAttend();
}
/** Messages from before the agent's live window, by hub and bot, that Load Earlier brought: only while the app runs. */
const loadedEarlier = signal<Record<string, { items: Item[]; done: boolean }>>({});
const threadKey = () => `${selectedHub() ?? ""}/${selectedBot()}`;
/** The entry an item starts at: its id is a letter and that number. */
const entryOf = (item: Item) => Number(item.id.slice(1));
/** The Thread's rows, oldest first. */
const allItems = computed(() => {
	const live = store().itemsByBot()[selectedBot()] ?? NO_ITEMS;
	const earlier = loadedEarlier()[threadKey()]?.items;
	if (!earlier || live.length === 0) return live;
	const held = new Set(live.map((item) => item.id));
	return [...earlier.filter((item) => !held.has(item.id)), ...live];
});
export const threadItems = () => allItems();
/** The agent (or the hub) sent this Thread and the state its cards draw from. Until then it isn't known whether the
 * Thread is empty. */
export const threadKnown = () => store().itemsByBot()[selectedBot()] !== undefined && store().state() !== null;
export const threadHasEarlier = () => store().earlierByBot()[selectedBot()] === true && loadedEarlier()[threadKey()]?.done !== true;

/** Load Earlier: the messages before the first one the Thread holds. A long run is many entries that show as nothing, so
 * it looks a few pages back before giving up; the button stays for the next try. */
export async function loadEarlier(): Promise<void> {
	const key = untracked(threadKey);
	const first = untracked(threadItems)[0];
	if (!first) return;
	const start = entryOf(first);
	if (!Number.isFinite(start)) return;
	let around = start - 1;
	for (let page = 0; page < 6 && around > 0; page++, around -= 60) {
		const found = (await request<Item[]>("thread-history", { around })).filter((item) => entryOf(item) < start);
		if (found.length === 0) continue;
		loadedEarlier.update((all) => ({ ...all, [key]: { items: [...found, ...(all[key]?.items ?? [])], done: false } }));
		return;
	}
	if (around <= 0) loadedEarlier.update((all) => ({ ...all, [key]: { items: all[key]?.items ?? [], done: true } }));
}
/** Another bot's run leaves it the same object. */
const shownLive = computed(() => store().liveByBot()[selectedBot()] ?? IDLE);
/** The live run: progress, streaming text, a failure. */
export const liveState = () => shownLive();
/** Every bot's state on this device (the list, the menu bar). */
export const deviceState = () => state();
/** A device's state with the per-bot lists narrowed to one bot. */
function narrowed(s: AppState | null, id: string) {
	if (s === null) return null;
	return {
		...s,
		tasks: s.tasks.filter((t) => t.botId === id),
		routines: s.routines.filter((r) => r.botId === id),
		artifacts: s.artifacts.filter((a) => a.botId === id),
		approvals: s.approvals.filter((a) => a.botId === id),
		decisions: s.decisions.filter((d) => d.botId === id),
	};
}
/** What the screens show: the bot this window shows, and what is its own. */
const botView = computed(() => narrowed(store().state(), selectedBot()));
/** The same for any bot, one of this device's or with `hubId` the paired Mac's. */
export const stateOf = (botId: string, hubId: string | null) => narrowed((hubId ? hubStore : localStore).state(), botId);
export const appState = () => botView();
/** Which services have a key on this device. */
export const keyState = () => keys();
export const agentFatal = () => fatal();
export const agentReady = () => ready();

export const hasModelKey = () => ["openai", "openrouter", "deepseek"].some((s) => keys()[s]);

let counter = 0;
export function requestId(prefix = "ui"): string {
	counter += 1;
	return `${prefix}-${Date.now().toString(36)}-${counter.toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

const pending = new Map<string, { resolve: (value: unknown) => void; reject: (error: Error) => void; toHub?: boolean }>();

/** Messages about the device rather than one bot; everything else goes to the bot this window shows. */
const DEVICE_MESSAGES = new Set(["hello", "attend", "keys-changed", "setup", "bot-save", "room", "usage", "vault", "mcp-save", "mcp-reconnect", "ssh-save", "ssh-test", "kit-preview", "skills", "skill-save"]);

/** The message as sent: one for a bot is addressed to it through `bot-request` (host.md "Bot routing"). */
function addressed(type: string, body: Record<string, unknown>, id: string, botId: string | null): string {
	if (botId === DEVICE || DEVICE_MESSAGES.has(type)) return JSON.stringify({ ...body, type, requestId: id });
	return JSON.stringify({ type: "bot-request", botId, requestId: id, command: { ...body, type } });
}

/** Sends a client message for the bot this window shows, on this device or its hub, and waits for its reply. */
export function request<T = unknown>(type: string, body: Record<string, unknown> = {}): Promise<T> {
	return sendFor<T>(untracked(selectedHub) !== null, untracked(selectedBot), type, body);
}

/** As `request`, for any bot, one of this device's or with `hubId` the paired Mac's. */
export function requestOf<T = unknown>(botId: string, hubId: string | null, type: string, body: Record<string, unknown> = {}): Promise<T> {
	return sendFor<T>(hubId !== null, botId, type, body);
}

/** Until when the agent's next state may hold what the user just moved, added or removed. */
let movingUntil = 0;

/** As `request`, for a change that moves what is on the page (a pin, a routine deleted): the page glides to it as the
 * agent's new state arrives, which can be before or after the reply. */
export function requestMove<T = unknown>(type: string, body: Record<string, unknown> = {}): Promise<T> {
	movingUntil = Number.POSITIVE_INFINITY;
	return request<T>(type, body).finally(() => {
		movingUntil = Date.now() + 500;
	});
}

/** Sends a client message for one of this device's bots, or for `DEVICE`, and waits for its reply. Settings, kits and
 * bot pages use it: they are never a hub's. */
export function requestFor<T = unknown>(botId: string | null, type: string, body: Record<string, unknown> = {}): Promise<T> {
	return sendFor<T>(false, botId, type, body);
}

function sendFor<T>(toHub: boolean, botId: string | null, type: string, body: Record<string, unknown>): Promise<T> {
	const id = (body.requestId as string | undefined) ?? requestId(type);
	return new Promise<T>((resolve, reject) => {
		pending.set(id, { resolve: resolve as (value: unknown) => void, reject, toHub });
		try {
			const message = addressed(type, body, id, botId);
			if (toHub) sendAway(message);
			else Agent.send(message);
		} catch (error) {
			pending.delete(id);
			reject(error instanceof Error ? error : new Error(String(error)));
		}
	});
}

/** The tunnel closed: the hub's replies went with it, so what waits for one ends here instead of waiting for good. */
function hubGone(mac: string) {
	for (const [id, waiter] of [...pending]) {
		if (!waiter.toHub) continue;
		pending.delete(id);
		waiter.reject(new Error(t("host.link.unreachable", { mac })));
	}
}

/** To what runs elsewhere: the space on a server, else the paired Mac. */
function sendAway(message: string) {
	if (untracked(inSpace)) Agent.spaceSend(message);
	else Agent.hubSend(message);
}

/** Sends a client message that needs device authentication first (Allow, a suggested rule). Resolves whether it
 * went: cancelling authentication leaves the request pending. */
export async function confirmed(type: string, body: Record<string, unknown>, reason: string): Promise<boolean> {
	if (untracked(selectedHub) && untracked(inSpace)) {
		// The space checks the signature and says so; its ID begins with the time (devices.md "Signed approvals").
		const id = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
		const answered = new Promise<unknown>((resolve, reject) => pending.set(id, { resolve, reject, toHub: true }));
		answered.catch(() => {});
		try {
			if (!(await Agent.spaceConfirm(addressed(type, body, id, untracked(selectedBot)), reason))) {
				pending.delete(id);
				return false;
			}
		} catch (error) {
			pending.delete(id);
			throw error;
		}
		await answered;
		return true;
	}
	const message = addressed(type, body, requestId(type), untracked(selectedBot));
	// A hub's bot: the approval key signs it after device authentication (devices.md "Approvals from a paired device").
	if (untracked(selectedHub)) return (await Agent.hubConfirm(message, reason)) as boolean;
	return Agent.confirm(message, reason);
}

/** The kind of device this is, as texts that name it are keyed ("this Mac", "this iPad", "this iPhone"). */
export function deviceKind(): "mac" | "tablet" | "phone" {
	const kind = currentDevice()?.kind;
	return kind === "mac" ? "mac" : kind === "tablet" ? "tablet" : "phone";
}

/** Which of a text's wordings names this device: its kind, or `android` for a phone or tablet that isn't Apple's. */
export function deviceWording(): "mac" | "tablet" | "phone" | "android" {
	return currentDevice()?.platform === "android" ? "android" : deviceKind();
}

/** What keeps this device's keys, by the name its system gives it. */
export function keyStoreName(): string {
	return t(`device.keyStore.${deviceWording() === "android" ? "android" : "apple"}`);
}

/** Whether this device can pair with a Mac: a Mac can't, nor a build without the tunnel. */
export function canPair(): boolean {
	return deviceKind() !== "mac" && currentDevice()?.pairs !== false;
}

/** As `confirmed`, for one bot or for `DEVICE`, and waits for the agent's reply: `undefined` when authentication was cancelled. */
export async function confirmedFor<T = unknown>(botId: string | null, type: string, body: Record<string, unknown>, reason: string): Promise<{ result: T } | undefined> {
	const id = requestId(type);
	const reply = new Promise<T>((resolve, reject) => pending.set(id, { resolve: resolve as (value: unknown) => void, reject }));
	const sent = await Agent.confirm(addressed(type, body, id, botId), reason);
	if (!sent) {
		pending.delete(id);
		return undefined;
	}
	return { result: await reply };
}

/** Each item's JSON, for as long as the item is held: a Thread's history is compared with every message about it. */
const itemJson = new WeakMap<Item, string>();
function jsonOf(item: Item): string {
	let json = itemJson.get(item);
	if (json === undefined) itemJson.set(item, (json = JSON.stringify(item)));
	return json;
}

/** Reuses each row object whose JSON didn't change, so list cells keep their bindings quiet. */
function share(s: Store, botId: string, next: Item[]): Item[] {
	const current = untracked(s.itemsByBot)[botId] ?? NO_ITEMS;
	const before = new Map(current.map((item) => [item.id, item]));
	return next.map((item) => {
		const prev = before.get(item.id);
		return prev && jsonOf(prev) === jsonOf(item) ? prev : item;
	});
}

/** The live window moves on as messages arrive: while earlier ones are loaded, the rows it leaves behind join them, so
 * the Thread has no gap. */
function keepPassed(s: Store, botId: string, next: Item[]) {
	const key = `${s === hubStore ? (untracked(selectedHub) ?? "") : ""}/${botId}`;
	const earlier = untracked(loadedEarlier)[key];
	const from = next[0] ? entryOf(next[0]) : Number.NaN;
	if (!earlier || !Number.isFinite(from)) return;
	const known = new Set(earlier.items.map((item) => item.id));
	const passed = (untracked(s.itemsByBot)[botId] ?? NO_ITEMS).filter((item) => entryOf(item) < from && !known.has(item.id));
	if (passed.length > 0) loadedEarlier.update((all) => ({ ...all, [key]: { ...earlier, items: [...earlier.items, ...passed] } }));
}

let attended = false;
let reading = false;
/** The hub was last told that this device shows something of its. */
let hubAttended = false;
let mirrored = "";

/** The system shows this device's reminders itself, whether or not the app runs: iOS as local notifications, Android by
 * alarms. */
const mirrors = platform.os === "ios" || platform.os === "android";

/** Keeps the reminders scheduled with the system equal to the agent's upcoming ones. */
function mirror(reminders: AppState["reminders"]) {
	if (!mirrors) return;
	const alerts = reminders.map((r) => ({ ...r, title: say(r.title) }));
	const channel = reminderChannel();
	const json = JSON.stringify([alerts, channel]);
	if (json === mirrored) return;
	mirrored = json;
	try {
		Agent.mirrorReminders(alerts, channel);
	} catch (error) {
		console.error("reminder mirror", error);
	}
}

/** Applies one message. `deliver` batches what it writes: a batch of its own here would keep its error from the message's
 * own catch until the outer one ends. */
function handle(message: { type: string; [key: string]: unknown }, s: Store = localStore) {
	const fromHub = s === hubStore;
	switch (message.type) {
		case "hub-message":
			// The paired Mac's messages, as it sent them to this device; never kept.
			if (!fromHub && message.message && typeof message.message === "object") handle(message.message as { type: string }, hubStore);
			return;
		case "space-message":
			// The space's messages, as it sent them to this device; never kept.
			if (!fromHub && message.message && typeof message.message === "object") handle(message.message as { type: string }, hubStore);
			return;
		case "space-status":
			if (!fromHub) spaceChanged(message.status as SpaceStatus);
			return;
		case "space-gone":
			if (!fromHub) hubGone(untracked(macName));
			return;
		case "space-removed":
			if (!fromHub) removedFromSpace.set(true);
			return;
		case "hub-gone":
			// Said by this device's own side, after the last message of the tunnel that ended.
			if (fromHub) return;
			hubGone(untracked(macName));
			pollHub();
			return;
		case "hub-unpaired":
			// Said by this device's own side too: the Mac removed this device, which forgot the Mac.
			if (fromHub) return;
			removedByHub.set(String(message.hubName ?? "Mac"));
			pollHub();
			return;
		case "thread": {
			const botId = String(message.botId);
			keepPassed(s, botId, message.items as Item[]);
			s.itemsByBot.update((all) => ({ ...all, [botId]: share(s, botId, message.items as Item[]) }));
			s.earlierByBot.update((all) => ({ ...all, [botId]: message.hasEarlier === true }));
			return;
		}
		case "live": {
			const botId = String(message.botId);
			s.liveByBot.update((all) => ({ ...all, [botId]: { live: (message.live as Live | null) ?? null, busy: message.busy === true, failure: (message.failure as LiveState["failure"]) ?? null } }));
			return;
		}
		case "state": {
			const next = message as unknown as AppState;
			// At the start the bot last shown. Without one, and when the bot shown is gone: the first of the list, this
			// device's own when the hub's is gone.
			if (fromHub === (untracked(selectedHub) !== null) && !next.bots.some((b) => b.id === untracked(selectedBot))) {
				const last = untracked(lastBot);
				const left = !fromHub && !chosen && last?.hub === null ? next.bots.find((b) => b.id === last.id) : undefined;
				if (left) chosen = true;
				turnTo((left ?? inOrder(fromHub ? untracked(state) : next)[0])?.id ?? "", null);
			}
			if (Date.now() < movingUntil) glideNextLayout("frames");
			s.state.set(next);
			if (fromHub) {
				// Without a model key of its own this device's bots can't answer: the window starts on the hub's.
				const first = inOrder(next)[0];
				const hubId = untracked(hubReach)?.hubId;
				if (first && hubId && untracked(selectedHub) === null && (arrived || (!chosen && !hasModelKey()))) turnTo(first.id, hubId);
				arrived = false;
				return;
			}
			refreshKeys();
			mirror(next.reminders ?? []);
			return;
		}
		case "reply": {
			// Replies addressed to a paired device are its own (host.md "One client per device"); a hub's replies to this
			// device come through hub-message.
			if (!fromHub && typeof message.client === "string" && message.client !== "app") return;
			const waiter = pending.get(String(message.requestId));
			if (!waiter) return;
			pending.delete(String(message.requestId));
			if (message.ok) waiter.resolve(message.result);
			else waiter.reject(new Error(message.error ? say(message.error as Said) : t("agent.requestFailed")));
			return;
		}
		case "notify":
			// A hub's notifications come through push (devices.md "Notifications"), never through the tunnel.
			if (fromHub) return;
			void notify(say((message.title as Said) ?? "Divergent"), say(message.body as Said), (message.kind ?? "answer") as AlertKind, String(message.botId ?? ""));
			return;
		case "open-thread":
			openedAlert.set(String(message.botId ?? ""));
			return;
		case "ready":
			ready.set(true);
			return;
		case "fatal":
			fatal.set(String(message.message ?? t("agent.startFailed")));
			return;
		default:
			return;
	}
}

async function notify(title: string, body: string, kind: AlertKind, botId: string) {
	if (attended && kind !== "reminder") return;
	// A mirrored reminder is the system's to show.
	if (kind === "reminder" && mirrors) return;
	// What a model wrote is Markdown, which a notification would show as it is.
	await showAlert({ kind, botId, title, body: kind === "answer" || kind === "routine" ? plainExcerpt(body) : body }).catch(() => {});
}

/** The bot whose notification was pressed, until the window turns to its Thread. */
export const openedAlert = signal<string | null>(null);

export function refreshKeys() {
	keys.set(Agent.keys() as Record<string, boolean>);
}

/** Handles what came together as one change, so what depends on several of the messages runs once. Each is applied, in
 * order: a later one can build on an earlier one of its kind. One that fails stops no other. */
function deliver(messages: string[]) {
	try {
		batch(() => {
			for (const json of messages) {
				try {
					handle(JSON.parse(json));
				} catch (error) {
					console.error("agent message", error);
				}
			}
		});
	} catch (error) {
		// Something that follows the state threw as the batch ended: the next messages still come.
		console.error("agent messages", error);
	}
}

async function pump() {
	for (;;) {
		let batchOf: string[];
		try {
			batchOf = await Agent.next();
			// The native side answers once it has something, so only a test's stand-in gives nothing (test/agent.ts).
			if (batchOf.length === 0) await new Promise((r) => setTimeout(r, 50));
		} catch (error) {
			if (String(error).includes("JS stopped")) return;
			console.error("agent channel", error);
			await new Promise((r) => setTimeout(r, 500));
			continue;
		}
		deliver(batchOf);
	}
}

/** Turns to the bot the window last showed, before the agent says which bots there are, and from then on keeps which one
 * shows. A Mac's bot shows at once by its name, and the rest comes with the tunnel. */
async function recallBot() {
	try {
		const last = JSON.parse((await Storage.getItem("last-bot")) ?? "null") as LastBot | null;
		// A Mac's bot can't show where nothing pairs: the window starts on this device's own.
		if (last && !chosen && (!last.hub || canPair() || canJoin())) {
			lastBot.set(last);
			if (last.hub) selectBot(last.id, last.hub);
		}
	} catch (error) {
		console.error("last bot", error);
	}
	effect(() => {
		const bot = currentBotRecord();
		if (!bot) return;
		const hub = selectedHub();
		const next: LastBot = { id: bot.id, name: bot.name, look: bot.look, hub, ...(hub && { mac: macName() }) };
		untracked(() => {
			if (JSON.stringify(next) === JSON.stringify(lastBot())) return;
			lastBot.set(next);
			void Storage.setItem("last-bot", JSON.stringify(next));
		});
	});
}

let started = false;

/** Starts the agent in this app and connects to it (once). */
export function startAgent() {
	if (started) return;
	started = true;
	const kind = platform.idiom === "pad" ? "tablet" : platform.idiom === "phone" ? "phone" : "mac";
	try {
		device.set(Agent.start({ kind }) as unknown as Device);
	} catch (error) {
		fatal.set(errorText(error));
		return;
	}
	// Device authentication says what it is for in the app's language.
	effect(() => Agent.setLanguage(t("locale")));
	refreshKeys();
	void Promise.all([recallBot(), recallPins()]).then(pump);
	Agent.send(JSON.stringify({ type: "hello", streamUpdates: true }));
	// A setup link opened from the relay's page, the camera or another app goes straight to its sheet. Anyone can make
	// such a link: the native side parses it and the preview shows everything before anything applies.
	UrlScheme.on("open", ({ url }) => {
		if (url.startsWith("divergent://kit?")) kitLink.set(url);
		else if (url.startsWith("divergent://pair?") && canPair()) pairLink.set(url);
		else if (/^divergent:\/\/(pair|recover)#/.test(url) && canJoin()) spaceLink.set(url);
	});
	onAlertPress(openedAlert.set);
	// A bot that answers, or whose task runs.
	keepWorking(() => {
		const s = state();
		return s?.bots.find((b) => b.busy || s.tasks.some((task) => task.botId === b.id && (task.status === "running" || task.status === "queued")));
	});
	// iOS wakes the app for what comes due while it is away.
	if (platform.os === "ios") {
		const next = computed(() => (state() === null ? undefined : (state()?.refreshAt ?? null)));
		effect(() => {
			const at = next();
			if (at !== undefined) Agent.refreshAt(at);
		});
	}
	watchNotificationAccess();
	// Reminders scheduled while notifications were off never show: schedule them again once they are on.
	effect(() => {
		if (notificationAccess() !== "granted") return;
		untracked(() => {
			mirrored = "";
			mirror(state()?.reminders ?? []);
		});
	});
	// A Mac pairs to no other, and a build without the tunnel to none: there is no link to watch.
	if (canPair()) watchHub();
	if (canJoin()) void space.status().then(spaceChanged, (error) => console.error("space", error));
}

/** What is on screen now: `on`, a Thread or the list of bots, and whether it is a Thread, the shown bot's. The agent
 * notifies only while neither is, and a bot whose Thread is on screen has nothing unread. */
export function setAttended(on: boolean, thread: boolean) {
	if (attended === on && reading === thread) return;
	attended = on;
	reading = thread;
	sendAttend();
}

/** Tells this device's agent and the hub which of them the window attends: each keeps its own flag per client. */
function sendAttend() {
	const hub = untracked(selectedHub) !== null;
	const botId = reading ? untracked(selectedBot) : undefined;
	try {
		// What its notifications say is in the Thread on screen.
		if (botId && !hub && platform.os === "android") Agent.clearAlerts(botId);
		// The list shows both this device's bots and the hub's.
		Agent.send(JSON.stringify({ type: "attend", on: attended && !(hub && reading), botId: hub ? undefined : botId }));
		// Turning from the hub's bot to one of this device's, the hub hears that nothing of its shows.
		if (hub || hubAttended) sendAway(JSON.stringify({ type: "attend", on: hub && attended, botId: hub ? botId : undefined }));
		hubAttended = hub && attended;
	} catch {}
}

/** The paired Mac's link, polled while this device has one: whether it can be reached, for the list of bots and
 * the composer. */
const macReach = signal<HubLinkStatus | null>(null);
/** A device in a space uses the space's bots; the Mac's link waits meanwhile. */
const hubReach = computed<HubLinkStatus | null>(() => spaceReach() ?? macReach());
export const currentHubReach = () => hubReach();
/** How often the Mac was reached since the app opened. What a page read from it is read again each time: the tunnel may
 * have closed on it, and the Mac moved on meanwhile. */
const reached = signal(0);
export const hubReached = () => reached();
let pollHub = () => {};
function watchHub() {
	const poll = () =>
		void hubLink
			.status()
			.then((next) => {
				// A device in a space shows that one's bots.
				if (untracked(inSpace)) return;
				const was = untracked(macReach);
				const back = next.reach === "connected" && was?.reach !== "connected";
				if (was?.reach === "connected" && next.reach !== "connected") hubGone(was.hubName ?? "Mac");
				macReach.set(next.paired ? next : null);
				if (back) reached.update((n) => n + 1);
				// The hub forgot what this device shows when the tunnel went.
				if (back && untracked(selectedHub) !== null) sendAttend();
				// Paired: stay connected, so the list shows the Mac's bots (the native side dials once at a time).
				if (next.paired && next.reach !== "connected") void Promise.resolve(Agent.hubConnect()).catch(() => {});
				// Unpaired, or paired to another Mac: the hub's view goes, and a window that showed it goes back to this device's bots.
				const shown = untracked(selectedHub);
				if (shown !== null && (!next.paired || (next.hubId !== undefined && next.hubId !== shown))) turnTo(inOrder(untracked(state))[0]?.id ?? "", null);
				if (!next.paired) hubStore.state.set(null);
			})
			.catch(() => {});
	pollHub = poll;
	poll();
	setInterval(poll, 3000);
}

export async function removeKey(service: string) {
	await Agent.removeKey(service);
	refreshKeys();
}

/** Approves a local MCP program on the Mac, exactly as given; the host runs nothing else for that server. */
export async function approveProgram(id: string, program: { command: string; args: string[]; env: Record<string, string> }) {
	await Agent.approveProgram(id, program);
}

/** Approves an SSH host on the Mac, exactly as given; the host reaches no other. */
export async function approveSshHost(id: string, host: { alias: string; user?: string; port?: number }) {
	await Agent.approveSshHost(id, host);
}

// ---- setup kits (setup-kits.md) ---------------------------------------------

export type KitRowState = "set" | "added" | "paused" | "off" | "included" | "skipped";
export type KitPlan = {
	name: Said;
	fresh: boolean;
	sections: { id: string; title: Said; rows: { label: Said; detail?: Said; text?: Said; state: KitRowState; reason?: Said }[] }[];
	waiting: Said[];
};
export type MadeKit = { id: string; name: string; relay: string; expiresAt: number; state: "waiting" | "claimed" | "unknown"; claimedAt: number | null };
export type CreatedKit = { id: string; link: string; appLink: string; pin: string | null; expiresAt: number; name: string };

/** The Use a Setup Link sheet: `null` closed, `""` open with nothing pasted, or the link that opened the app. */
export const kitLink = signal<string | null>(null);

/** Keys never pass through here: a key typed for a kit goes from the secure field into Rust, and a kit's keys arrive
 * only as provider names. */
export const kits = {
	relay: () => Agent.relayStatus() as { address: string | null; token: boolean },
	setRelay: async (address: string) => (await Agent.relaySetAddress(address)) as { address: string | null; token: boolean },
	drafted: () => Agent.kitDraftedKeys() as string[],
	forgetDraft: (provider = "") => Agent.kitForgetDraft(provider),
	create: async (kit: Record<string, unknown>, days: number) => (await Agent.kitCreate(JSON.stringify(kit), days)) as CreatedKit,
	made: async () => (await Agent.kitsMade()) as MadeKit[],
	revoke: async (id: string) => {
		await Agent.kitRevoke(id);
	},
	claim: async (link: string) => (await Agent.kitClaim(link)) as { needsPin: boolean },
	/** Opens the claimed kit and asks the agent what it would do here. */
	open: async (pin: string) => {
		const opened = (await Agent.kitOpen(pin)) as { kit: Record<string, unknown>; digest: string; keys: string[] };
		const plan = await requestFor<KitPlan>(DEVICE, "kit-preview", { kit: opened.kit });
		return { digest: opened.digest, plan };
	},
	/** Set Up Divergent: authenticates, then waits for the agent to finish applying. `undefined` when cancelled. */
	apply: async (digest: string) => {
		const id = requestId("kit-apply");
		const reply = new Promise<{ set: Said[]; waiting: Said[] }>((resolve, reject) => pending.set(id, { resolve: resolve as (value: unknown) => void, reject }));
		try {
			await Agent.kitApply(digest, id);
		} catch (error) {
			pending.delete(id);
			throw error;
		}
		const result = await reply;
		refreshKeys();
		return result;
	},
	discard: () => Agent.kitDiscard(),
	qr: (text: string) => Agent.kitQr(text) as string,
};

// ---- devices (devices.md) ---------------------------------------------------

export type PairedDevice = { id: string; name: string; platform: string; pairedAt: number; connected: boolean };
export type DevicesStatus = { role: "hub" | "device"; name?: string; tunnel: "off" | "starting" | "running" | "error" | "unavailable"; error?: string | null; paired: PairedDevice[] };
export type PairState =
	| { state: "none" | "cancelled" | "expired" }
	| { state: "waiting"; expiresIn: number }
	| { state: "confirm"; name: string; platform: string; code: string; /** The paired device it takes the place of: the same one, paired before. */ replaces?: string | null }
	| { state: "paired"; name: string }
	| { state: "failed"; error: string };

export type HubLinkStatus = {
	paired: boolean;
	hubName?: string;
	hubId?: string;
	reach?: "connecting" | "connected" | "unreachable" | "mismatch";
	message?: string | null;
	lastSeen?: number | null;
	joining: null | { state: "dialing" } | { state: "confirm"; code: string } | { state: "paired"; hubName: string } | { state: "failed"; error: string };
};

/** The Connect to a Mac sheet: `null` closed, `""` open with nothing pasted, or the pairing link that opened the app. */
export const pairLink = signal<string | null>(null);

/** The Mac that just unpaired this device, until the app said so. */
export const removedByHub = signal<string | null>(null);

/** An iPhone or iPad's link to its Mac hub. The pairing code is a secret: it goes to the native side, never stored. */
export const hubLink = {
	status: async () => (await Agent.hubLinkStatus()) as HubLinkStatus,
	connect: async (code: string) => {
		await Agent.connectStart(code);
	},
	done: () => void Promise.resolve().then(() => Agent.connectDone()).catch(() => {}),
	reconnect: () => void Promise.resolve().then(() => Agent.hubConnect()).catch(() => {}),
	/** Forgets the Mac at once. `told` says whether it heard already; one that didn't is told once it can be reached. */
	unpair: async () => (await Agent.hubUnpair()) as { told: boolean },
};

/** A Mac hub's paired devices and Pair a Device. The pairing code is a secret: it is shown, never stored. */
export const devices = {
	status: async () => (await Agent.devicesStatus()) as DevicesStatus,
	pairStart: async () => (await Agent.pairStart()) as { link: string; qr: string; expiresIn: number },
	pairStatus: async () => (await Agent.pairStatus()) as PairState,
	/** `false` when authentication was cancelled. */
	pairAccept: async () => (await Agent.pairAccept()) as boolean,
	pairCancel: () => Agent.pairCancel(),
	unpair: async (id: string) => (await Agent.devicesUnpair(id)) as boolean,
};

// ---- a space on a server (devices.md, server.md) ------------------------------

export type SpaceReach = "connecting" | "connected" | "unlocking" | "locked" | "no-key" | "unreachable" | "replaced" | "tampered";
export type SpaceDevice = { id: string; name: string; platform: string; own: boolean };
export type SpaceStatus = {
	member: boolean;
	reach?: SpaceReach;
	problem?: string | null;
	lastSeen?: number | null;
	spaceId?: string;
	deviceId?: string;
	devices: SpaceDevice[];
	/** The recovery code waits to be saved. */
	unsaved?: boolean;
	joining: null | { state: "dialing" } | { state: "confirm"; digits: string } | { state: "code"; error: string | null } | { state: "joined" } | { state: "failed"; error: string };
	pairing: null | { state: "starting" | "ended" } | { state: "waiting"; link: string } | { state: "confirm"; digits: string; name: string; platform: string } | { state: "added"; name: string } | { state: "failed"; error: string };
};

export const spaceStatus = () => spaceState();
/** This device belongs to a space on a server. */
export const inSpace = () => spaceState().member;
/** Whether this build can join one: it carries the tunnel. */
export const canJoin = () => currentDevice()?.joins === true;
/** The sheet for joining: `null` closed, `""` open with nothing pasted, or the link that opened the app. */
export const spaceLink = signal<string | null>(null);
/** Another device removed this one, until the app said so. */
export const removedFromSpace = signal(false);

/** The space as the list of bots and the composer know a place where bots run. */
function spaceReach(): HubLinkStatus | null {
	const s = spaceState();
	if (!s.member) return null;
	const reach = s.reach === "connected" ? "connected" : s.reach === "connecting" || s.reach === "unlocking" ? "connecting" : "unreachable";
	return { paired: true, hubName: t("space.name"), hubId: s.spaceId, reach, lastSeen: s.lastSeen, joining: null };
}

function spaceChanged(next: SpaceStatus) {
	const was = untracked(spaceState);
	batch(() => {
		if (next.joining?.state === "joined" && was.joining?.state !== "joined") arrived = true;
		// The Mac's bots make room for the space's, and the space's go with it.
		if (next.member !== was.member) {
			hubStore.state.set(null);
			hubStore.itemsByBot.set({});
			hubStore.liveByBot.set({});
		}
		spaceState.set(next);
	});
	if (next.reach === "connected" && was.reach !== "connected") {
		reached.update((n) => n + 1);
		// The space forgot what this device shows when the connection went.
		if (untracked(selectedHub) !== null) sendAttend();
	}
	const shown = untracked(selectedHub);
	if (shown !== null && was.member && shown !== next.spaceId) turnTo(inOrder(untracked(state))[0]?.id ?? "", null);
}

/** Why the bots that run elsewhere can't be used now. */
export const awayTitle = () => {
	const reach = spaceState().reach;
	if (inSpace() && (reach === "locked" || reach === "no-key" || reach === "replaced" || reach === "tampered")) return t(`space.reach.${reach}.title`);
	return t("thread.unreachable", { mac: macName() });
};

/** The keys, the space's address and what is signed stay on the native side; the recovery code comes here only to be
 * shown or as it was typed, and is never stored. */
export const space = {
	status: async () => (await Agent.spaceStatus()) as SpaceStatus,
	wake: async () => {
		if (canJoin()) await Agent.spaceWake();
	},
	join: async (link: string) => {
		await Agent.spaceJoin(link);
	},
	code: async (code: string) => {
		await Agent.spaceJoinCode(code);
	},
	joinDone: async () => {
		await Agent.spaceJoinDone();
	},
	pairStart: async () => (await Agent.spacePairStart()) as boolean,
	pairAccept: async () => (await Agent.spacePairAccept()) as boolean,
	pairCancel: async () => {
		await Agent.spacePairCancel();
	},
	remove: async (id: string) => (await Agent.spaceRemove(id)) as boolean,
	/** Null when authentication was cancelled. */
	recovery: async () => (await Agent.spaceRecovery()) as string | null,
	recoverySaved: async () => {
		await Agent.spaceRecoverySaved();
	},
	saveRecovery: async (path: string) => {
		await Agent.spaceSaveRecovery(path);
	},
	newRecovery: async () => (await Agent.spaceNewRecovery()) as boolean,
	lock: async () => {
		await Agent.spaceLock();
	},
	unlock: async () => {
		await Agent.spaceUnlock();
	},
	leave: async () => (await Agent.spaceLeave()) as boolean,
};

/** Backups (Mac): `enable` authenticates and returns the recovery code once; `restore` authenticates and stages a
 * backup for the next launch. */
export const backups = {
	status: async () =>
		(await Agent.backupsStatus()) as { enabled: boolean; folder: string | null; lastAt: number | null; lastFile: string | null; lastError: string | null; running: boolean; restoreStaged: boolean },
	enable: async (folder: string) => (await Agent.backupsEnable(folder)) as { code: string; folder: string },
	disable: async () => {
		await Agent.backupsDisable();
	},
	run: async () => (await Agent.backupsRun()) as string,
	restore: async (file: string, code: string, vaultDir: string) => (await Agent.backupsRestore(file, code, vaultDir)) as { vaultFiles: number; datasets: number },
};

/** Webhooks (Mac): `enable` authenticates and returns the new signing key once. */
export const webhooks = {
	status: async () => (await Agent.webhooksStatus()) as { enabled: boolean; port: number | null; listening: boolean; error: string | null },
	enable: async (port: number) => (await Agent.webhooksEnable(port)) as { key: string; port: number },
	disable: async () => {
		await Agent.webhooksDisable();
	},
};

/** The local shell (Mac): set up a dedicated account, verify and enable (authenticates), or disable. */
export const localShell = {
	status: async () => (await Agent.shellStatus()) as { enabled: boolean; user: string | null; uid: number | null },
	setup: async (user: string) => (await Agent.shellSetup(user)) as { user: string; uid: number; appUid: number },
	enable: async () => (await Agent.shellEnable()) as { user: string; workspace: string | null },
	disable: async () => {
		await Agent.shellDisable();
	},
};

export type LoginStatus = { available: boolean; keepRunning: boolean; managed: boolean };

/** Keep Running (Mac). `keepRunning(true)` resolves whether the app must quit now so launchd starts it again. */
export const login = {
	status: async () => (await Agent.loginStatus()) as LoginStatus,
	keepRunning: async (on: boolean) => {
		if (on) return Boolean(await Agent.keepRunningEnable());
		await Agent.keepRunningDisable();
		return false;
	},
};

/** An HTML page's picture, drawn off screen: a PNG `data:` URI. */
export const drawPage = (html: string, width: number, height: number) => Agent.drawPage(html, width, height) as Promise<string>;

/** Shows a file of this Mac's vault in the Finder, or the vault folder itself. */
export async function showInFinder(path = "") {
	await Agent.showInFinder(path);
}

/** Makes Divergent the active app over the one that has the keyboard (Mac). */
export function bringToFront() {
	try {
		void Agent.bringToFront();
	} catch {}
}

export function authenticate(reason: string) {
	return Agent.authenticate(reason);
}

/** A typed message to the Thread, with the passages its markers cite. */
export function submit(text: string, source = "typed", citations: Citation[] = [], attachments: string[] = [], to?: { botId: string; hubId: string | null }) {
	const body = { text, source, ...(citations.length > 0 ? { citations } : {}), ...(attachments.length > 0 ? { attachments } : {}) };
	return to ? requestOf(to.botId, to.hubId, "submit", body) : request("submit", body);
}
