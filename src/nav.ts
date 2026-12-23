// Where the user is: the Thread of the bot shown, its places, and the pages pushed from them. The bots, the rooms and the
// places are in the sidebar on the Mac and a wide iPad, and in the Places drawer on phones.

import { computed, platform, signal, untracked, windowSize, horizontalSizeClass } from "nsh";
import { Window } from "nsh/desktop";
import { createNavStack } from "nsh/base";
import { type Citation, primaryBot, selectBot } from "./agent";

export type SettingsPage =
	| "running"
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
	| "backups"
	| "devices"
	| "tasks-provider"
	| "appearance"
	| "quickask"
	| "notifications"
	| "updates";

export type Route =
	| { name: "thread" }
	| { name: "search" }
	| { name: "message"; citation: Citation; /** Found by a search: it keeps a border and a Match label. */ match?: boolean }
	| { name: "board" }
	| { name: "artifact"; id: string }
	| { name: "tasks" }
	| { name: "task"; id: string }
	| { name: "routines" }
	| { name: "notes" }
	| { name: "note"; id?: string }
	| { name: "settings" }
	| { name: "settings-page"; page: SettingsPage }
	| { name: "room"; id: string }
	/** A bot's page, or its Directions or Memory above it: on phones, and with no room beside the Thread. */
	| { name: "bot"; id: string; hub?: string; page?: "directions" | "memory" }
	| { name: "mcp-server"; id?: string; kind: "http" | "stdio" }
	| { name: "ssh-host"; id?: string }
	| { name: "model-tier"; tier: "fast" | "smart" | "cheap" | "classifier" };

export type Place = "thread" | "search" | "board" | "tasks" | "routines" | "notes" | `artifact:${string}`;

/** The sidebar layout: the Mac, and an iPad window of at least 760 × 540 in the regular size class. */
export const wide = computed(() => {
	if (platform.desktop) return true;
	const size = windowSize();
	return platform.idiom === "pad" && horizontalSizeClass() === "regular" && size.width >= 760 && size.height >= 540;
});

// The same value each time: a stack keeps the page of a route that stays, and what it holds.
const THREAD: Route = { name: "thread" };

/** The phone stack (and a compact iPad window): the Thread at its root, which stays there, as it was left, under
 * whatever covers it. */
export const phoneNav = createNavStack<Route>([THREAD]);

/** The page chosen in the Places drawer. It stands in the Thread's place, so the drawer is what lies to its left. */
const chosen = signal<Route | null>(null);
export const isChosen = (route: Route) => chosen() === route;

/** The phone shows the Thread or a page chosen in Places: a swipe to the right opens the drawer. Any other page was
 * opened from the one under it, and a swipe goes back there. */
export const besidePlaces = computed(() => {
	const routes = phoneNav.routes();
	return routes.length === 1 || routes[routes.length - 1] === chosen();
});

/** The desktop's place, and the stack of pages above it. */
export const place = signal<Place>("thread");
export const placeNav = createNavStack<Route>([THREAD]);

function rootOf(p: Place): Route {
	if (p === "thread") return THREAD;
	if (p.startsWith("artifact:")) return { name: "artifact", id: p.slice("artifact:".length) };
	return { name: p } as Route;
}

/** Opens a place of the bot shown, which takes the place of the one that shows. */
export function openPlace(p: Place) {
	if (wide()) {
		place.set(p);
		placeNav.setRoutes([rootOf(p)]);
	} else if (p === "thread") returnToThread();
	else choose(rootOf(p));
}

/** Turns to a bot, one of this device's or with `hubId` the paired Mac's, and shows its Thread in the main window. */
export function showBot(botId: string, hubId: string | null = null) {
	selectBot(botId, hubId);
	openPlace("thread");
	if (platform.desktop) showMainWindow();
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

/** Shows a page chosen in the Places drawer in the Thread's place (the sidebar layout pushes it). */
export function choose(route: Route) {
	if (wide()) return placeNav.push(route);
	const shown = untracked(chosen);
	// The place that shows already: the drawer only closes over it.
	if (JSON.stringify(shown) === JSON.stringify(route) && untracked(phoneNav.routes).at(-1) === shown) return placesOpen.set(false);
	showOnPhone(() => {
		replaces = untracked(phoneNav.routes).length > 1;
		chosen.set(route);
		phoneNav.setRoutes([untracked(phoneNav.routes)[0]!, route]);
	});
}

function returnToThread() {
	if (!untracked(placesOpen)) return phoneNav.popToRoot();
	pagesAtOnce.set(true);
	phoneNav.popToRoot();
	// The Thread stands already: it only has to be uncovered before the drawer moves.
	pageStands();
}

/** Pushes a page above the current place. */
export function push(route: Route) {
	if (wide()) placeNav.push(route);
	else showOnPhone(() => phoneNav.push(route));
}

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

/** Opens a room, which belongs to no one bot: chosen in the drawer it stands in the Thread's place, and from the Thread it
 * came up in it is pushed above it. */
export function openRoom(id: string) {
	const room: Route = { name: "room", id };
	if (wide()) {
		place.set("thread");
		placeNav.setRoutes([THREAD, room]);
	} else if (untracked(placesOpen)) choose(room);
	else push(room);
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
export const composerSeed = signal<{ text: string; at: number } | null>(null);

/** Previous Message or Next Message was chosen in the Go menu: the Thread goes there, then clears it. */
export const messageStep = signal<{ to: "previous" | "next" } | null>(null);

/** The phone's Places drawer. */
export const placesOpen = signal(false);

/** The Thread itself is on screen: not another place, nor a page above it, nor the drawer beside it. */
export const onThread = computed(() => (wide() ? place() === "thread" && placeNav.routes().length === 1 : phoneNav.routes().length === 1 && !placesOpen()));

const top = () => (wide() ? placeNav : phoneNav).routes().at(-1);
/** The room on screen, for the list to mark. */
export const shownRoom = computed(() => {
	const route = top();
	return route?.name === "room" ? route.id : undefined;
});
/** The bot shown is the one to mark in the list: its Thread shows, or on the wide layouts a page above it. */
export const showsBot = computed(() => (wide() ? place() === "thread" && shownRoom() === undefined : top()?.name === "thread"));

/** Pages come and go at once: one opened from the drawer is there before the drawer uncovers it. */
export const pagesAtOnce = signal(false);

/** Shows a page on the phone. With the Places drawer open (a place chosen, a bot's page, a notification) it
 * takes the Thread's place while the drawer is over it, and the drawer closes once it stands there (`pageStands`).
 * Building a page takes some frames; the drawer would skip them, moving. */
function showOnPhone(open: () => void) {
	if (!untracked(placesOpen)) return open();
	pagesAtOnce.set(true);
	open();
	// A page that never says so doesn't keep the drawer open.
	setTimeout(() => pagesAtOnce() && placesOpen.set(false), 400);
}

/** A page finished coming in. */
export function pageStands() {
	if (pagesAtOnce()) requestAnimationFrame(() => placesOpen.set(false));
}

/** The page being chosen replaces another one above the Thread. */
let replaces = false;

/** A chosen page has its layout. The system tells when a page came in over the Thread, but not when one replaced
 * another: that one stands a frame after its layout, once it was drawn. */
export function pageLaidOut() {
	if (!replaces) return;
	replaces = false;
	requestAnimationFrame(pageStands);
}

/** The Mac Settings window's page stack. */
export const settingsNav = createNavStack<Route>([{ name: "settings-page", page: "running" }]);
export const settingsPage = signal<SettingsPage>("running");
