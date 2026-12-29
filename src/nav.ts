// Where the user is: the Thread of the bot shown, its places, and the pages pushed from them. On the Mac and a wide iPad the
// sidebar has the bots, the rooms and the places; on phones the bots and the rooms are the first page, and a bot's places
// are on its own page.

import { computed, platform, signal, untracked, windowSize, horizontalSizeClass } from "nsh";
import { Window } from "nsh/desktop";
import { createNavStack } from "nsh/base";
import { type Citation, currentBot, primaryBot, selectBot } from "./agent";

export type SettingsPage =
	| "running"
	| "ai"
	| "models"
	| "skills"
	| "away"
	| "usage"
	| "vault"
	| "tools"
	| "always"
	| "mcp"
	| "ssh"
	| "webhooks"
	| "devices"
	| "tasks-provider"
	| "appearance"
	| "quickask"
	| "notifications"
	| "updates";

export type Route =
	/** The phone's first page: the bots and the rooms. */
	| { name: "home" }
	| { name: "thread" }
	/** Everything of every bot, in one list. */
	| { name: "search" }
	| { name: "message"; citation: Citation; /** Found by a search: it keeps a border and a Match label. */ match?: boolean }
	| { name: "board" }
	| { name: "artifact"; id: string }
	| { name: "tasks" }
	| { name: "task"; id: string }
	/** `id`: the one a search found, brought into view. */
	| { name: "routines"; id?: string }
	| { name: "notes" }
	| { name: "note"; id?: string }
	| { name: "library" }
	| { name: "settings" }
	| { name: "settings-page"; page: SettingsPage }
	| { name: "room"; id: string }
	/** A bot's page, or its Persona or Memory above it: on phones, and with no room beside the Thread. */
	| { name: "bot"; id: string; page?: "persona" | "memory" }
	| { name: "mcp-server"; id?: string; kind: "http" | "stdio" }
	| { name: "ssh-host"; id?: string }
	| { name: "model-tier"; tier: "fast" | "smart" | "cheap" | "classifier" }
	| { name: "ai-service"; service: "deepseek" | "openrouter" | "openai" }
	| { name: "photo-search"; ask?: PhotoAsk };

/** What to look for in this device's photos. */
export type PhotoAsk = { query: string; also?: string[]; from?: string; to?: string; favoritesOnly?: boolean; screenshotsOnly?: boolean };

/** Search is every bot's; the others are the bot's shown. */
export type Place = "thread" | "search" | "board" | "tasks" | "routines" | "notes" | "library" | `artifact:${string}`;

/** The sidebar layout: the Mac, and an iPad window of at least 760 × 540 in the regular size class. */
export const wide = computed(() => {
	if (platform.desktop) return true;
	const size = windowSize();
	return platform.idiom === "pad" && horizontalSizeClass() === "regular" && size.width >= 760 && size.height >= 540;
});

// The same values each time: a stack keeps the page of a route that stays, and what it holds.
const HOME: Route = { name: "home" };
const THREAD: Route = { name: "thread" };
const SEARCH: Route = { name: "search" };

/** The phone stack (and a compact iPad window): the bots at its root, and on them the Thread of the one last shown, which
 * the app opens on. */
export const phoneNav = createNavStack<Route>([HOME, THREAD]);

/** The desktop's place, and the stack of pages above it. */
export const place = signal<Place>("thread");
export const placeNav = createNavStack<Route>([THREAD]);

function rootOf(p: Place): Route {
	if (p === "thread") return THREAD;
	if (p === "search") return SEARCH;
	if (p.startsWith("artifact:")) return { name: "artifact", id: p.slice("artifact:".length) };
	return { name: p } as Route;
}

/** How often Search was asked for: its field takes the keys again when it shows already. */
export const searchAsked = signal(0);

/** Opens a place of the bot shown, or Search: in the sidebar layout in place of the one that shows, on a phone above the
 * page it is on. */
export function openPlace(p: Place) {
	if (p === "search") searchAsked.update((n) => n + 1);
	if (wide()) {
		place.set(p);
		placeNav.setRoutes([rootOf(p)]);
	} else if (p === "thread") toThread();
	else phoneNav.push(rootOf(p));
}

/** Shows the phone's Thread: as it was left where it stands under other pages, else above the bots. */
function toThread() {
	const routes = untracked(phoneNav.routes);
	const at = routes.indexOf(THREAD);
	if (at < 0) phoneNav.setRoutes([HOME, THREAD]);
	else if (at < routes.length - 1) phoneNav.pop(routes.length - 1 - at);
}

/** On a phone the Thread is under the page on top. */
export const threadUnder = () => phoneNav.routes().includes(THREAD);

/** Turns to a bot and shows its Thread in the main window. */
export function showBot(botId: string) {
	selectBot(botId);
	openPlace("thread");
	if (platform.desktop) showMainWindow();
}

/** Opens what a search found above the results, so Back leads to them: a bot's Thread, or a page of the bot it belongs to,
 * to which the app turns first. */
export function openFound(botId: string | undefined, route: Exclude<Route, { name: "thread" }> | "thread") {
	if (botId !== undefined && untracked(currentBot) !== botId) selectBot(botId);
	push(route === "thread" ? THREAD : route);
}

/** Opens a bot's place from its page. Its places are the shown bot's, so the app turns to the bot first. */
export function openPlaceOf(botId: string, p: Place) {
	if (untracked(currentBot) !== botId) selectBot(botId);
	openPlace(p);
}

/** Turns to a bot and stays in the same place, in the sidebar layout: from a Thread its Thread, from Notes its Notes. The
 * place is a new page, so nothing typed or opened in one bot's shows in another's. */
export function switchBot(botId: string) {
	selectBot(botId);
	if (place() !== "thread") placeNav.setRoutes([rootOf(place())]);
}

/** The width of what shows beside the sidebar, as laid out. */
export const paneWidth = signal(0);
/** A bot's details beside its Thread, and the least the Thread keeps (docs/DESIGN.md "Managing bots"). */
export const DETAILS_WIDTH = 320;
const THREAD_LEAST = 400;
/** There is room for them side by side. */
export const roomBeside = computed(() => wide() && paneWidth() >= DETAILS_WIDTH + THREAD_LEAST);
/** The details are open: about whichever bot is shown, wherever its Thread shows with room beside it. */
export const detailsOpen = signal(false);

/** A place of the primary bot, from outside the window: the menu bar and the Dock. */
export function showPrimary(p: Place) {
	const id = primaryBot()?.id;
	if (id) selectBot(id);
	openPlace(p);
	showMainWindow();
}

/** Pushes a page above the current one. */
export const push = (route: Route) => (wide() ? placeNav : phoneNav).push(route);

export function back() {
	if (wide()) {
		if (placeNav.routes().length > 1) placeNav.pop();
		else openPlace("thread");
	} else phoneNav.pop();
}

/** Opens a Settings category: its own window on the Mac (the desktop shell says how), a pushed page elsewhere. */
let settingsOpener = (page: SettingsPage) => push({ name: "settings-page", page });
export const goToSettings = (page: SettingsPage) => settingsOpener(page);
export function setSettingsOpener(open: (page: SettingsPage) => void) {
	settingsOpener = open;
}

/** Opens a room, which belongs to no one bot: from the list, or from the Thread it came up in. */
export function openRoom(id: string) {
	const room: Route = { name: "room", id };
	if (wide()) {
		place.set("thread");
		placeNav.setRoutes([THREAD, room]);
	} else push(room);
}

export function openArtifact(id: string) {
	push({ name: "artifact", id });
}

/** Brings the Mac's main window back (closing it only hides it). */
export function showMainWindow() {
	const main = Window.get("main");
	main?.show();
	main?.focus();
}

/** A draft to put in the composer (Ask About This). */
export const composerSeed = signal<{ text: string; citations?: Citation[]; /** Goes before what is written there, instead of replacing it. */ before?: boolean; at: number } | null>(null);

/** Previous Message or Next Message was chosen in the Go menu: the Thread goes there, then clears it. */
export const messageStep = signal<{ to: "previous" | "next" } | null>(null);

const top = () => (wide() ? placeNav : phoneNav).routes().at(-1);
/** The Thread itself is on screen: not another place, nor a page above it, nor the list it is chosen in. */
export const onThread = computed(() => top() === THREAD);
/** The room on screen, for the list to mark. */
export const shownRoom = computed(() => {
	const route = top();
	return route?.name === "room" ? route.id : undefined;
});
/** Search is marked in the sidebar while its results show, and while a page opened from them stands above; not under a
 * Thread or a room, which have rows of their own there. */
export const marksSearch = computed(() => place() === "search" && !onThread() && shownRoom() === undefined);
/** The bot shown is marked in the sidebar on its Thread and its places alike: only a room and Search, which are no one
 * bot's, take the mark. */
export const marksBot = computed(() => shownRoom() === undefined && !marksSearch());

/** The Mac Settings window's page stack. */
export const settingsNav = createNavStack<Route>([{ name: "settings-page", page: "devices" }]);
export const settingsPage = signal<SettingsPage>("devices");
