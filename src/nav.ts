// Where the user is: the list of bots, the Thread of the one it shows, its places, and the pages pushed from them. The
// list is the phone's first page and part of the sidebar on the Mac and a wide iPad.

import { computed, platform, signal, windowSize, horizontalSizeClass } from "nsh";
import { Window } from "nsh/desktop";
import { createNavStack } from "nsh/base";
import { type Citation, primaryBot, selectBot } from "./agent";

export type SettingsPage =
	| "running"
	| "models"
	| "away"
	| "usage"
	| "vault"
	| "tools"
	| "always"
	| "skills"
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
	/** The list of bots, the phone's first page. */
	| { name: "home" }
	| { name: "thread" }
	| { name: "search" }
	| { name: "message"; citation: Citation }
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

// The same values each time: a stack keeps the page of a route that stays, and what it holds.
const HOME: Route = { name: "home" };
const THREAD: Route = { name: "thread" };

/** The phone stack (and a compact iPad window): the list of bots at its root, the Thread above it. */
export const phoneNav = createNavStack<Route>([HOME]);

/** The desktop's place, and the stack of pages above it. */
export const place = signal<Place>("thread");
export const placeNav = createNavStack<Route>([THREAD]);

function rootOf(p: Place): Route {
	if (p === "thread") return THREAD;
	if (p.startsWith("artifact:")) return { name: "artifact", id: p.slice("artifact:".length) };
	return { name: p } as Route;
}

/** Opens a place of the bot shown: in the sidebar layout it replaces what shows beside the sidebar; on phones it is
 * pushed above the Thread. */
export function openPlace(p: Place) {
	if (wide()) {
		place.set(p);
		placeNav.setRoutes([rootOf(p)]);
	} else phoneNav.setRoutes(p === "thread" ? [HOME, THREAD] : [HOME, THREAD, rootOf(p)]);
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

/** Back to the list of bots, which the sidebar layout always shows: there, the Thread. */
export function showBots() {
	if (wide()) openPlace("thread");
	else phoneNav.popToRoot();
}

/** Pushes a page above the current place. */
export function push(route: Route) {
	if (wide()) placeNav.push(route);
	else phoneNav.push(route);
}

export function back() {
	if (wide()) {
		if (placeNav.routes().length > 1) placeNav.pop();
		else openPlace("thread");
	} else phoneNav.pop();
}

/** Opens a room, which belongs to no one bot: from the list, or from the Thread it came up in. */
export function openRoom(id: string) {
	if (wide()) {
		place.set("thread");
		placeNav.setRoutes([THREAD, { name: "room", id }]);
	} else phoneNav.push({ name: "room", id });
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

/** The Thread itself is on screen: not another place, nor a page above it. */
export const onThread = computed(() => (wide() ? place() === "thread" && placeNav.routes().length === 1 : phoneNav.routes().at(-1) === THREAD));

/** The room on screen, for the list to mark. */
export const shownRoom = computed(() => {
	const top = (wide() ? placeNav : phoneNav).routes().at(-1);
	return top?.name === "room" ? top.id : undefined;
});

/** The phone's Places sheet. */
export const placesOpen = signal(false);

/** The Mac Settings window's page stack. */
export const settingsNav = createNavStack<Route>([{ name: "settings-page", page: "running" }]);
export const settingsPage = signal<SettingsPage>("running");
