// The UI's client of this device's space (docs/architecture/server.md "Client protocol"), through the native side, which has
// the connection and the keys. Signals here are the only copy of the space's state the UI keeps; it changes them only from
// the space's messages. Writes go through `request`.

import { batch, computed, effect, platform, signal, Storage, untracked, UrlScheme } from "nsh";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";
import { type Said, say } from "./said";
import { errorText } from "./errors";
import { plainExcerpt } from "./format";
import { type AlertKind, followStaying, keepWorking, notificationAccess, onAlertPress, reminderChannel, showAlert, watchNotificationAccess } from "./notifications";
import { recallPins } from "./pins";
import { glideNextLayout } from "./ui/motion";

export type Step = { id: string; kind: "tool" | "thinking" | "note"; label: Said; icon: string; status: "running" | "done" | "error" | "declined"; detail?: string; count?: number };
/** A passage of an earlier message this one points at; `[^1]` in the message marks where the first one sits. `own`: of one
 * of the user's messages, not an answer. The space decides that by the entry. */
export type Citation = { entry: number; text: string; comment?: string; own?: true };

/** A photo or a document a message carried, by its ID in the vault. */
export type Attached = { id: string; name: string; kind: "photo" | "document" };

/** `at`: when it was sent, or came. An older space leaves it out. */
export type Item = { at?: number } & (
	| { kind: "user"; id: string; text: string; source: string; citations?: Citation[]; attachments?: Attached[] }
	| { kind: "handoff"; id: string; from: string; fromName: Said; text: string; roomId?: string }
	| { kind: "answer"; id: string; preamble?: string; preambleEntry?: number; steps: Step[]; text: string; entry?: number }
	| { kind: "card"; id: string; card: Card }
);

export type Card =
	| { type: "weather"; place: Said; source: string; sourceUrl: string; localTime: string; current?: { temp: number; code: number; label: string; wind?: number; feels?: number }; days: { date: string; min: number; max: number; code: number; label: string; rain?: number }[] }
	| { type: "task"; taskId: string }
	| { type: "music"; action: string; title?: string; artist?: string; device: string }
	| { type: "photos"; count: number; device: string; deviceId: string; ask: import("./nav").PhotoAsk }
	| { type: "routine-created"; routineId: string; name: string; schedule: Said; draft: boolean; needs?: ("calendar" | "reminders" | "location")[] }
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
	/** The most its runs may cost in a month, where the person chose one; what they did cost; whether that paused it. */
	capUsd?: number;
	month?: { key: string; usd: number; reached?: true };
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
	/** The SSH hosts the server reaches. */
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
	/** The tools each device lends, by its ID. */
	served?: Record<string, string[]>;
	toolPolicies?: Record<string, "allow" | "review" | "ask">;
	tasksProvider?: string | null;
	inactivityDays: number;
	/** The kinds of data each device shares ahead of time, and when it last did, by device. */
	sharing?: Record<string, string[]>;
	shared?: Record<string, Record<string, number>>;
	/** What today and this month cost, and the person's own limits, in dollars. */
	spending?: { today: number; month: number; dailyUsd: number | null; routineUsd: number };
	/** The mandate bots act under while the person is away; null without one, absent from a server that has no such thing. */
	away?: { text: string; until: number; capUsd: number | null } | null;
	/** Where webhooks arrive and whether they are on; null where the administrator didn't make them available. */
	webhooks?: { port: number; space: string; on: boolean } | null;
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
	/** Set up by the administrator, for others too. A server from before that doesn't say. */
	shared?: boolean;
};
export type SshHost = { id: string; alias: string; user: string; port: number | null; /** Of the key it has to show. */ fingerprint: string; policy: "read" | "allow" | "ask" | "review"; /** As a server's. */ bots: string[] | null; rev: number; /** Set up by the administrator, who says whether its account can only read. */ shared?: { readOnly: boolean } | null };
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
export type Device = { kind: "phone" | "tablet" | "mac"; platform: string; simulator: boolean; /** Whether this build can join a space: it carries the tunnel. */ joins: boolean };

/** Whom a message is for when it is about the space rather than one of its bots. */
export const SPACE = null;
const IDLE: LiveState = { live: null, busy: false, failure: null };
const NO_ITEMS: Item[] = [];

const device = signal<Device | null>(null);
/** The bot this window shows (bots.md: the app switches bots like chats). */
const selectedBot = signal("");
const itemsByBot = signal<Record<string, Item[]>>({});
const earlierByBot = signal<Record<string, boolean>>({});
const liveByBot = signal<Record<string, LiveState>>({});
const state = signal<AppState | null>(null);

/** This device's space on a server, as the native side last said. */
const spaceState = signal<SpaceStatus>({ member: false, devices: [], joining: null, pairing: null });
const fatal = signal<string | null>(null);
/** What the native side said of the space, once it has: until then neither the welcome screen nor the bots show. */
const known = signal(false);

/** This device, once the native side started. */
export const currentDevice = () => device();
/** The bot this window shows. */
export const currentBot = () => selectedBot();
/** Its record, once the space sent the bots. */
export const currentBotRecord = () => state()?.bots.find((b) => b.id === selectedBot());
/** The bot this window last showed, kept on the device so the app opens where it was left: who it is, to name it before
 * the space has sent its bots, and nothing it said. */
type LastBot = Pick<Bot, "id" | "name" | "look">;
const lastBot = signal<LastBot | null>(null);
/** Who the bot shown is: its record, or until the space has sent it, what this device remembers. */
export const currentBotFace = (): LastBot => currentBotRecord() ?? (lastBot()?.id === selectedBot() ? lastBot()! : { id: selectedBot(), name: "" });
/** There is another bot to turn to. */
export const severalBots = () => (state()?.bots.length ?? 0) > 1;
/** The bots as every list shows them: the primary one, then by when their Threads last moved. */
export function inOrder(s: Pick<AppState, "bots" | "primary"> | null): Bot[] {
	return [...(s?.bots ?? [])].sort((a, b) => Number(b.id === s?.primary) - Number(a.id === s?.primary) || (b.at ?? 0) - (a.at ?? 0));
}
/** The primary bot, whichever bot the window shows. */
export const primaryBot = () => inOrder(state())[0];

let chosen = false;
/** Shows another bot's Thread, Board, tasks and routines in this window. */
export function selectBot(botId: string) {
	chosen = true;
	turnTo(botId);
}

function turnTo(botId: string) {
	selectedBot.set(botId);
	sendAttend();
}
/** Messages from before the agent's live window, by bot, that Load Earlier brought: only while the app runs. */
const loadedEarlier = signal<Record<string, { items: Item[]; done: boolean }>>({});
/** The entry an item starts at: its id is a letter and that number. */
const entryOf = (item: Item) => Number(item.id.slice(1));
/** The Thread's rows, oldest first. */
const allItems = computed(() => {
	const live = itemsByBot()[selectedBot()] ?? NO_ITEMS;
	const earlier = loadedEarlier()[selectedBot()]?.items;
	if (!earlier || live.length === 0) return live;
	const held = new Set(live.map((item) => item.id));
	return [...earlier.filter((item) => !held.has(item.id)), ...live];
});
export const threadItems = () => allItems();
/** The space sent this Thread and the state its cards draw from. Until then it isn't known whether the
 * Thread is empty. */
export const threadKnown = () => itemsByBot()[selectedBot()] !== undefined && state() !== null;
export const threadHasEarlier = () => earlierByBot()[selectedBot()] === true && loadedEarlier()[selectedBot()]?.done !== true;

/** Load Earlier: the messages before the first one the Thread holds. A long run is many entries that show as nothing, so
 * it looks a few pages back before giving up; the button stays for the next try. */
export async function loadEarlier(): Promise<void> {
	const key = untracked(selectedBot);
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
/** What a search found in a Thread: the entry it is in, the text around it, and when it was said, which an older space
 * leaves out. */
export type Found = { entryId: number; text: string; role: string; at?: number };
/** The most a search of a Thread gives at once: as many may mean there are more, before the last of them. */
export const SEARCH_LIMIT = 30;

/** Search over a bot's Thread, the latest first; without a connection, over what this device has of it. `before`: only
 * messages before that entry, which an older space doesn't heed. */
export function searchThread(botId: string, query: string, before?: number): Promise<Found[]> {
	if (untracked(spaceThere)) return requestOf<Found[]>(botId, "search", { query, ...(before !== undefined && { before }) });
	const words = query.toLowerCase().trim();
	const items = untracked(() => [...(loadedEarlier()[botId]?.items ?? []), ...(itemsByBot()[botId] ?? NO_ITEMS)]);
	const found = new Map<number, Found>();
	for (const item of items) {
		if (item.kind !== "user" && item.kind !== "answer") continue;
		// Where a passage is cited in one of yours is no word of it.
		const text = item.kind === "user" ? item.text.replace(/\[\^\d+\]\s*/g, "") : item.text;
		const at = text.toLowerCase().indexOf(words);
		const entryId = item.kind === "answer" ? (item.entry ?? entryOf(item)) : entryOf(item);
		if (at < 0 || !words || !Number.isFinite(entryId) || (before !== undefined && entryId >= before)) continue;
		const start = Math.max(0, at - 60);
		found.set(entryId, { entryId, text: `${start > 0 ? "…" : ""}${text.slice(start, start + 180)}`, role: item.kind === "user" ? "user" : "assistant", at: item.at });
	}
	// The latest first, as the space gives them.
	return Promise.resolve([...found.values()].reverse().slice(0, SEARCH_LIMIT));
}

/** Another bot's run leaves it the same object. */
const shownLive = computed(() => liveByBot()[selectedBot()] ?? IDLE);
/** The live run: progress, streaming text, a failure. */
export const liveState = () => shownLive();
/** Every bot's state (the list, the menu bar). */
export const spaceView = () => state();
/** The state with the per-bot lists narrowed to one bot. */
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
const botView = computed(() => narrowed(state(), selectedBot()));
/** The same for any bot. */
export const stateOf = (botId: string) => narrowed(state(), botId);
export const appState = () => botView();
/** Which services the space has a key for. */
const keyed = computed(() => (state()?.keyed ?? []).join());
export const keyState = (): Record<string, boolean> => Object.fromEntries(keyed().split(",").map((service) => [service, true]));
export const agentFatal = () => fatal();
/** Whether this device belongs to a space is known. */
export const spaceKnown = () => known();

/** What this device holds of a bot's Thread. */
export const itemsOf = (botId: string) => itemsByBot()[botId] ?? NO_ITEMS;

/** The space couldn't be asked, or the connection ended before it answered: it may have done what was asked. */
export class SpaceAwayError extends Error {}
const AWAY = "Your server can't be reached.";

let counter = 0;
export function requestId(prefix = "ui"): string {
	counter += 1;
	return `${prefix}-${Date.now().toString(36)}-${counter.toString(36)}-${Math.random().toString(36).slice(2, 7)}`;
}

/** When the space gave what a page shows of this device's copy, in seconds, by the read it asked with. */
const copied = signal<Record<string, number>>({});
export const readAt = () => copied();

const pending = new Map<string, { type?: string; resolve: (value: unknown) => void; reject: (error: Error) => void }>();

/** Messages about the space rather than one bot; everything else goes to the bot this window shows. */
const DEVICE_MESSAGES = new Set(["hello", "attend", "bot-save", "room", "usage", "vault", "mcp-save", "mcp-reconnect", "ssh-save", "ssh-look", "ssh-test", "tools-save", "webhooks-set", "share-save", "limits-save", "away", "away-end", "skills", "skill-save"]);

/** The message as sent: one for a bot is addressed to it through `bot-request` (server.md "Client protocol"). */
function addressed(type: string, body: Record<string, unknown>, id: string, botId: string | null): string {
	if (botId === SPACE || DEVICE_MESSAGES.has(type)) return JSON.stringify({ ...body, type, requestId: id });
	return JSON.stringify({ type: "bot-request", botId, requestId: id, command: { ...body, type } });
}

/** Sends a client message for the bot this window shows and waits for its reply. */
export function request<T = unknown>(type: string, body: Record<string, unknown> = {}): Promise<T> {
	return requestOf<T>(untracked(selectedBot), type, body);
}

/** As `request`, for any bot, or for `SPACE`. */
export function requestOf<T = unknown>(botId: string | null, type: string, body: Record<string, unknown> = {}): Promise<T> {
	const id = (body.requestId as string | undefined) ?? requestId(type);
	const reply = answerTo<T>(id, type);
	void (async () => {
		try {
			await Agent.spaceSend(addressed(type, body, id, botId));
		} catch (error) {
			const said = error instanceof Error ? error.message : String(error);
			pending.get(id)?.reject(said.includes(AWAY) || !untracked(spaceThere) ? new SpaceAwayError(said) : error instanceof Error ? error : new Error(said));
			pending.delete(id);
		}
	})();
	return reply;
}

function answerTo<T>(id: string, type?: string): Promise<T> {
	return new Promise<T>((resolve, reject) => pending.set(id, { type, resolve: resolve as (value: unknown) => void, reject }));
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

/** The connection ended, and the space's replies with it: what waits for one ends here instead of waiting for good. */
function connectionEnded() {
	for (const waiter of pending.values()) waiter.reject(new SpaceAwayError(t("host.space.away")));
	pending.clear();
}

/** Sends a client message that the owner signs after authenticating (Allow, a suggested rule), and waits until the space
 * took it. `false` when authentication was cancelled, which leaves the request pending. */
export async function confirmed(type: string, body: Record<string, unknown>, reason: string): Promise<boolean> {
	return (await confirmedFor(untracked(selectedBot), type, body, reason)) !== undefined;
}

/** As `confirmed`, for any bot or for `SPACE`, with the space's reply: `undefined` when authentication was cancelled. */
export async function confirmedFor<T = unknown>(botId: string | null, type: string, body: Record<string, unknown>, reason: string): Promise<{ result: T } | undefined> {
	// Its ID begins with the time (devices.md "Signed approvals").
	const id = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
	const reply = answerTo<T>(id);
	reply.catch(() => {});
	try {
		if (!(await Agent.spaceConfirm(addressed(type, body, id, botId), reason))) {
			pending.delete(id);
			return undefined;
		}
	} catch (error) {
		pending.delete(id);
		throw error;
	}
	return { result: await reply };
}

/** Shares this device's data ahead of time now, as that was turned on: the system may ask for it. */
export const shareNow = () => {
	if (canJoin()) Agent.spaceShare();
};

/** Copies one marked as a secret, so that no keyboard or clipboard manager shows it. */
export const copySecret = async (text: string) => Agent.copySecret(text);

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

/** Each item's JSON, for as long as the item is held: a Thread's history is compared with every message about it. */
const itemJson = new WeakMap<Item, string>();
function jsonOf(item: Item): string {
	let json = itemJson.get(item);
	if (json === undefined) itemJson.set(item, (json = JSON.stringify(item)));
	return json;
}

/** Reuses each row object whose JSON didn't change, so list cells keep their bindings quiet. */
function share(botId: string, next: Item[]): Item[] {
	const current = untracked(itemsByBot)[botId] ?? NO_ITEMS;
	const before = new Map(current.map((item) => [item.id, item]));
	return next.map((item) => {
		const prev = before.get(item.id);
		return prev && jsonOf(prev) === jsonOf(item) ? prev : item;
	});
}

/** The live window moves on as messages arrive: while earlier ones are loaded, the rows it leaves behind join them, so
 * the Thread has no gap. */
function keepPassed(botId: string, next: Item[]) {
	const earlier = untracked(loadedEarlier)[botId];
	const from = next[0] ? entryOf(next[0]) : Number.NaN;
	if (!earlier || !Number.isFinite(from)) return;
	const known = new Set(earlier.items.map((item) => item.id));
	const passed = (untracked(itemsByBot)[botId] ?? NO_ITEMS).filter((item) => entryOf(item) < from && !known.has(item.id));
	if (passed.length > 0) loadedEarlier.update((all) => ({ ...all, [botId]: { ...earlier, items: [...earlier.items, ...passed] } }));
}

let attended = false;
let reading = false;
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

/** Applies one message of the native side. `deliver` batches what it writes: a batch of its own here would keep its error
 * from the message's own catch until the outer one ends. */
function handle(message: { type: string; [key: string]: unknown }) {
	switch (message.type) {
		case "space-message":
			if (message.message && typeof message.message === "object") hear(message.message as { type: string });
			return;
		case "space-status":
			spaceChanged(message.status as SpaceStatus);
			return;
		case "space-gone":
			connectionEnded();
			return;
		case "space-removed":
			removedFromSpace.set(true);
			return;
		case "open-thread":
			openedAlert.set(String(message.botId ?? ""));
			return;
	}
}

/** Applies one message of the space. */
function hear(message: { type: string; [key: string]: unknown }) {
	switch (message.type) {
		case "thread": {
			const botId = String(message.botId);
			keepPassed(botId, message.items as Item[]);
			itemsByBot.update((all) => ({ ...all, [botId]: share(botId, message.items as Item[]) }));
			earlierByBot.update((all) => ({ ...all, [botId]: message.hasEarlier === true }));
			return;
		}
		case "live": {
			const botId = String(message.botId);
			liveByBot.update((all) => ({ ...all, [botId]: { live: (message.live as Live | null) ?? null, busy: message.busy === true, failure: (message.failure as LiveState["failure"]) ?? null } }));
			return;
		}
		case "state": {
			const next = message as unknown as AppState;
			// At the start the bot last shown. Without one, and when the bot shown is gone: the first of the list.
			if (!next.bots.some((b) => b.id === untracked(selectedBot))) {
				const left = chosen ? undefined : next.bots.find((b) => b.id === untracked(lastBot)?.id);
				if (left) chosen = true;
				turnTo((left ?? inOrder(next)[0])?.id ?? "");
			}
			if (Date.now() < movingUntil) glideNextLayout("frames");
			state.set(next);
			mirror(next.reminders ?? []);
			return;
		}
		case "reply": {
			const waiter = pending.get(String(message.requestId));
			if (!waiter) return;
			pending.delete(String(message.requestId));
			// This device answered from its copy: the space can't be asked.
			if (waiter.type && typeof message.copiedAt === "number") copied.update((all) => ({ ...all, [waiter.type!]: message.copiedAt as number }));
			if (message.ok) waiter.resolve(message.result);
			else waiter.reject(new Error(message.error ? say(message.error as Said) : t("agent.requestFailed")));
			return;
		}
		case "notice": {
			const [id, botId] = [String(message.id ?? ""), String(message.botId ?? "")];
			// Only now: one that wasn't seen to comes through the relay.
			const done = () => Agent.spaceNoticed(id);
			// Seen on another device.
			if (message.kind === "seen") {
				if (mirrors) Agent.clearAlerts(botId);
				done();
				return;
			}
			void notify(id, say((message.title as Said) ?? "Divergent"), say((message.body as Said) ?? ""), (message.kind ?? "answer") as AlertKind, botId).then(done, (error: unknown) => console.error("notification", error));
			return;
		}
	}
}

async function notify(id: string, title: string, body: string, kind: AlertKind, botId: string) {
	if (attended && kind !== "reminder") return;
	// A mirrored reminder is the system's to show.
	if (kind === "reminder" && mirrors) return;
	// What a model wrote is Markdown, which a notification would show as it is.
	await showAlert({ id, kind, botId, title, body: kind === "answer" || kind === "routine" ? plainExcerpt(body) : body });
}

/** The bot whose notification was pressed, until the window turns to its Thread. */
export const openedAlert = signal<string | null>(null);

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

/** Turns to the bot the window last showed, before the space says which bots there are, and from then on keeps which one
 * shows. It shows at once by its name, and the rest comes with the connection. */
async function recallBot() {
	try {
		const last = JSON.parse((await Storage.getItem("last-bot")) ?? "null") as LastBot | null;
		if (last && !chosen) {
			lastBot.set(last);
			selectedBot.set(last.id);
		}
	} catch (error) {
		console.error("last bot", error);
	}
	effect(() => {
		const bot = currentBotRecord();
		if (!bot) return;
		const next: LastBot = { id: bot.id, name: bot.name, look: bot.look };
		untracked(() => {
			if (JSON.stringify(next) === JSON.stringify(lastBot())) return;
			lastBot.set(next);
			void Storage.setItem("last-bot", JSON.stringify(next));
		});
	});
}

let started = false;

/** Starts the native side, which connects to the space (once). */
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
	void Promise.all([recallBot(), recallPins()]).then(pump);
	void space.status().then(spaceChanged, (error) => fatal.set(errorText(error)));
	// A link opened from the camera or another app goes straight to its sheet.
	UrlScheme.on("open", ({ url }) => {
		if (/^divergent:\/\/(pair|recover)#/.test(url) && canJoin()) spaceLink.set(url);
	});
	onAlertPress(openedAlert.set);
	// A bot that answers, or whose task runs.
	keepWorking(() => {
		const s = state();
		return s?.bots.find((b) => b.busy || s.tasks.some((task) => task.botId === b.id && (task.status === "running" || task.status === "queued")));
	});
	watchNotificationAccess();
	followStaying(inSpace);
	// Reminders scheduled while notifications were off never show: schedule them again once they are on.
	effect(() => {
		if (notificationAccess() !== "granted") return;
		untracked(() => {
			mirrored = "";
			mirror(state()?.reminders ?? []);
		});
	});
}

/** What is on screen now: `on`, a Thread or the list of bots, and whether it is a Thread, the shown bot's. The agent
 * notifies only while neither is, and a bot whose Thread is on screen has nothing unread. */
export function setAttended(on: boolean, thread: boolean) {
	if (attended === on && reading === thread) return;
	attended = on;
	reading = thread;
	sendAttend();
}

/** Tells the space what of it the window attends: it keeps that per device, until the connection ends. */
function sendAttend() {
	const botId = reading ? untracked(selectedBot) : undefined;
	try {
		// What its notifications say is in the Thread on screen.
		if (botId && mirrors) Agent.clearAlerts(botId);
		if (untracked(spaceState).reach === "connected") Agent.spaceSend(JSON.stringify({ type: "attend", on: attended, botId }));
	} catch {}
}

/** How often the space was reached since the app opened. What a page read from it is read again each time: the connection
 * may have ended on it, and the space moved on meanwhile. */
const reached = signal(0);
export const timesReached = () => reached();

// ---- a space on a server (devices.md, server.md) ------------------------------

export type SpaceReach = "connecting" | "connected" | "unlocking" | "locked" | "no-key" | "unreachable" | "replaced" | "tampered" | "app-old" | "server-old";
export type SpaceDevice = { id: string; name: string; platform: string; own: boolean };
export type SpaceStatus = {
	member: boolean;
	reach?: SpaceReach;
	problem?: string | null;
	lastSeen?: number | null;
	/** This device's copy hasn't reached the space for a month, and shows once the owner authenticated. */
	copyShut?: boolean;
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

/** The space can't be used now; not while it is still being dialed or unlocked. */
export const spaceAway = () => !["connected", "connecting", "unlocking"].includes(spaceState().reach ?? "");
/** The space answers. */
export const spaceThere = () => spaceState().reach === "connected";

function spaceChanged(next: SpaceStatus) {
	const was = untracked(spaceState);
	batch(() => {
		if (next.member !== was.member) {
			// Another space's bots are others.
			if (!next.member) {
				chosen = false;
				mirror([]);
			}
			state.set(null);
			itemsByBot.set({});
			liveByBot.set({});
			earlierByBot.set({});
			loadedEarlier.set({});
		}
		spaceState.set(next);
		known.set(true);
	});
	if (next.reach !== "connected" || was.reach === "connected") return;
	reached.update((n) => n + 1);
	// The space forgot what this device shows when the connection ended.
	sendAttend();
}

/** Why the bots can't be used now. */
export const awayTitle = () => {
	const reach = spaceState().reach;
	return explained(reach) ? t(`space.reach.${reach}.title`) : t("host.space.away");
};
/** What there is to say about it beside that the server can't be reached. */
export const explained = (reach?: SpaceReach): reach is "locked" | "no-key" | "replaced" | "tampered" | "app-old" | "server-old" => ["locked", "no-key", "replaced", "tampered", "app-old", "server-old"].includes(reach ?? "");

/** What a server takes from a device beside the bots' Threads and places (server.md "Client protocol"). A page for
 * something it refuses isn't shown. */
export type Offer = "bots" | "rooms" | "memory" | "models" | "usage" | "vault" | "skills" | "mcp" | "ssh" | "tools" | "always";
export const offered = signal<readonly Offer[]>(["bots", "rooms", "memory", "models", "usage", "vault", "skills", "mcp", "ssh", "tools", "always"]);
export const offers = (what: Offer) => offered().includes(what);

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
	/** A pairing code's link as a picture. */
	qr: async (link: string) => (await Agent.qr(link)) as string,
	pairCancel: async () => {
		await Agent.spacePairCancel();
	},
	remove: async (id: string) => (await Agent.spaceRemove(id)) as boolean,
	/** Null when authentication was cancelled. */
	recovery: async () => (await Agent.spaceRecovery()) as string | null,
	/** Copies it natively, marked as a secret, so that no keyboard or clipboard manager shows it. */
	copyRecovery: async () => {
		await Agent.spaceCopyRecovery();
	},
	recoverySaved: async () => {
		await Agent.spaceRecoverySaved();
	},
	saveRecovery: async (path: string) => {
		await Agent.spaceSaveRecovery(path);
	},
	newRecovery: async () => (await Agent.spaceNewRecovery()) as boolean,
	/** False when authentication was cancelled. A key is saved by its own field (`KeyField`). */
	removeKey: async (service: string) => (await Agent.spaceRemoveKey(service)) as boolean,
	lock: async () => {
		await Agent.spaceLock();
	},
	unlock: async () => {
		await Agent.spaceUnlock();
	},
	leave: async () => (await Agent.spaceLeave()) as boolean,
	/** Shows a copy that is shut. False when authentication was cancelled. */
	openCopy: async () => (await Agent.spaceOpenCopy()) as boolean,
	copySize: async () => (await Agent.spaceCopySize()) as number,
	clearCopy: async () => {
		await Agent.spaceClearCopy();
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
export function submit(text: string, source = "typed", citations: Citation[] = [], attachments: string[] = [], to?: string, requestId?: string) {
	const body = { text, source, ...(requestId ? { requestId } : {}), ...(citations.length > 0 ? { citations } : {}), ...(attachments.length > 0 ? { attachments } : {}) };
	return to ? requestOf(to, "submit", body) : request("submit", body);
}
