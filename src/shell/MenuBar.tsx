// The Mac's menu bar item (docs/architecture/app.md "On the Mac"): a sparkle with the number of running tasks beside
// it; its menu shows the agent's state, running tasks, pending approvals, and opens the places and Settings. Closing
// the window never quits: the agent keeps working, and the Dock or this menu brings the window back.

import { effect } from "nsh";
import { Application, isAvailable, Tray, Window } from "nsh/desktop";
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
		Tray.set({
			icon: sparkles,
			tooltip: "Divergent",
			title: running > 0 ? [{ text: String(running) }] : [],
			menu: [
				{ label: `Jarvis · ${state}`, enabled: false },
				{ label: running === 1 ? "1 task running" : `${running} tasks running`, enabled: false },
				...(approvals > 0 ? [{ label: approvals === 1 ? "1 approval waiting" : `${approvals} approvals waiting`, onSelect: () => go("thread") }] : []),
				{ type: "separator" },
				{ label: "Quick Ask…", shortcut: shortcutOn() ? QUICK_ASK_SHORTCUT : undefined, onSelect: openQuickAsk },
				{ label: "Open Divergent", onSelect: () => go("thread") },
				{ label: "Board", onSelect: () => go("board") },
				{ label: "Tasks", onSelect: () => go("tasks") },
				{ label: "Routines", onSelect: () => go("routines") },
				{ label: "Settings…", onSelect: () => openSettings() },
				{ type: "separator" },
				{ label: "Quit Divergent", onSelect: () => Application.quit() },
			] as never,
		});
	});
}
