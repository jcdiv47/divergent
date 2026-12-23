// Where the user is: the place beside the Thread (the sidebar on the Mac and a wide iPad, the Places drawer on phones)
// and the pages pushed from it.

import { computed, platform, signal, untracked, windowSize, horizontalSizeClass } from "nsh";
import { createNavStack } from "nsh/base";
import type { Citation } from "./agent";

export type SettingsPage =
	| "running"
	| "profile"
	| "directions"
	| "memory"
	| "skills"
	| "bots"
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

/** The phone stack (and a compact iPad window): the Thread at its root. */
export const phoneNav = createNavStack<Route>([{ name: "thread" }]);

/** The desktop's place, and the stack of pages above it. */
export const place = signal<Place>("thread");
export const placeNav = createNavStack<Route>([{ name: "thread" }]);

function rootOf(p: Place): Route {
	if (p.startsWith("artifact:")) return { name: "artifact", id: p.slice("artifact:".length) };
	return { name: p } as Route;
}

/** Opens a place: in the sidebar layout it replaces what shows beside the Thread; on phones it pushes. */
export function openPlace(p: Place) {
	if (wide()) {
		place.set(p);
		placeNav.setRoutes([rootOf(p)]);
	} else if (p === "thread") {
		phoneNav.popToRoot();
		placesOpen.set(false);
	} else showOnPhone(() => phoneNav.setRoutes([{ name: "thread" }, rootOf(p)]));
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

/** Opens a room above the Thread: rooms are not places (DESIGN.md "Navigation"). */
export function openRoom(id: string) {
	if (wide()) {
		place.set("thread");
		placeNav.setRoutes([{ name: "thread" }, { name: "room", id }]);
	} else showOnPhone(() => phoneNav.setRoutes([{ name: "thread" }, { name: "room", id }]));
}

export function openArtifact(id: string) {
	push({ name: "artifact", id });
}

/** A draft to put in the composer (Ask About This). */
export const composerSeed = signal<{ text: string; at: number } | null>(null);

/** Previous Message or Next Message was chosen in the Go menu: the Thread goes there, then clears it. */
export const messageStep = signal<{ to: "previous" | "next" } | null>(null);

/** The desktop shows the Thread itself: not another place, nor a page above it. */
export const onThread = computed(() => place() === "thread" && placeNav.routes().length === 1);

/** The phone's Places drawer. */
export const placesOpen = signal(false);

/** Pages come and go at once: one opened from the drawer is there before the drawer uncovers it. */
export const pagesAtOnce = signal(false);

/** Shows a page on the phone. With the Places drawer open (a place chosen, a link in a pinned page, a notification) it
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

/** The Mac Settings window's page stack. */
export const settingsNav = createNavStack<Route>([{ name: "settings-page", page: "running" }]);
export const settingsPage = signal<SettingsPage>("running");
