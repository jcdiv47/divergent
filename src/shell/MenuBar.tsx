// The Mac's menu bar item (docs/architecture/app.md "On the Mac"): a sparkle with the number of running tasks beside
// it; its menu shows the agent's state, running tasks, pending approvals, and opens the places and Settings. Closing
// the window never quits: the agent keeps working, and the Dock or this menu brings the window back. The Dock icon's
// menu has the same shortcuts.

import { effect } from "nsh";
import { Application, isAvailable, Menu as AppMenu, type MenuItem, Tray, Window } from "nsh/desktop";
import sparkles from "../../assets/icons/sparkles.svg";
import { appState, liveState } from "../agent";
import { openPlace, type Place } from "../nav";
import { openSettings } from "./Desktop";
import { openQuickAsk, QUICK_ASK_SHORTCUT, shortcutOn } from "../screens/QuickAsk";

export function showMainWindow() {
	const main = Window.get("main");
	main?.show();
	main?.focus();
}

function go(place: Place) {
	showMainWindow();
	openPlace(place);
}

export function installMenuBar() {
	if (!isAvailable) return;
	Application.on("reopen", showMainWindow);
	effect(() => {
		const s = appState();
		const running = (s?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
		const approvals = s?.approvals.length ?? 0;
		const state = !s ? "Starting…" : s.keyed.length === 0 ? "Needs a model key" : liveState().busy ? "Working" : "Running";
		const waiting: MenuItem | false = approvals > 0 && { label: approvals === 1 ? "1 approval waiting" : `${approvals} approvals waiting`, symbol: "hand.raised", onSelect: () => go("thread") };
		const quickAsk: MenuItem = { label: "Quick Ask…", symbol: "sparkles", shortcut: shortcutOn() ? QUICK_ASK_SHORTCUT : undefined, onSelect: openQuickAsk };
		const places: MenuItem[] = [
			{ label: "Board", symbol: "square.grid.2x2", onSelect: () => go("board") },
			{ label: "Tasks", symbol: "paperplane", onSelect: () => go("tasks") },
			{ label: "Routines", symbol: "alarm", onSelect: () => go("routines") },
		];
		AppMenu.setDockMenu([waiting, quickAsk, { type: "separator" }, ...places]);
		Tray.set({
			icon: sparkles,
			tooltip: "Divergent",
			title: running > 0 ? [{ text: String(running) }] : [],
			menu: [
				{ label: `Jarvis · ${state}`, disabled: true },
				{ label: running === 1 ? "1 task running" : `${running} tasks running`, disabled: true },
				waiting,
				{ type: "separator" },
				quickAsk,
				{ label: "Open Divergent", symbol: "macwindow", onSelect: () => go("thread") },
				...places,
				{ label: "Settings…", symbol: "gearshape", onSelect: () => openSettings() },
				{ type: "separator" },
				{ label: "Quit Divergent", onSelect: () => Application.quit() },
			],
		});
	});
}
