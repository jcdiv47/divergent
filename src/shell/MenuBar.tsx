// The Mac's menu bar item (docs/architecture/app.md "On the Mac"): the app's mark with the number of running tasks beside
// it; its menu shows the agent's state, running tasks, pending approvals, and opens the places and Settings. Closing
// the window never quits: the agent keeps working, and the Dock or this menu brings the window back. The Dock icon's
// menu has the same shortcuts.

import { effect } from "nsh";
import { Application, isAvailable, Menu as AppMenu, type MenuItem, Tray } from "nsh/desktop";
import { t } from "nsh/i18n";
import mark from "../../assets/icons/orbits.svg";
import { awayTitle, space, spaceAway, spaceStatus, spaceView } from "../agent";
import { plural } from "../language";
import { openPlace, showBot, showMainWindow, showPrimary } from "../nav";
import { openSettings } from "./Desktop";
import { openQuickAsk, QUICK_ASK_SHORTCUT, shortcutOn } from "../screens/QuickAsk";

export function installMenuBar() {
	if (!isAvailable) return;
	Application.on("reopen", showMainWindow);
	effect(() => {
		const s = spaceView();
		const running = (s?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
		const approvals = s?.approvals.length ?? 0;
		const state = !spaceStatus().member ? t("space.notConnected") : spaceAway() ? awayTitle() : !s ? t("common.connecting") : s.bots.some((b) => b.busy) ? t("menu.working") : t("settings.status.running");
		const waiting: MenuItem | false = approvals > 0 && { label: t(`menu.approvals.${plural(approvals)}`, { count: approvals }), symbol: "hand.raised", onSelect: () => showBot(s!.approvals[0]!.botId) };
		const quickAsk: MenuItem = { label: t("menu.quickAsk"), symbol: "sparkles", shortcut: shortcutOn() ? QUICK_ASK_SHORTCUT : undefined, onSelect: openQuickAsk };
		const places: MenuItem[] = [
			{ label: t("place.board"), symbol: "square.grid.2x2", onSelect: () => showPrimary("board") },
			{ label: t("place.tasks"), symbol: "paperplane", onSelect: () => showPrimary("tasks") },
			{ label: t("place.routines"), symbol: "alarm", onSelect: () => showPrimary("routines") },
		];
		AppMenu.setDockMenu([waiting, quickAsk, { type: "separator" }, ...places]);
		Tray.set({
			icon: mark,
			tooltip: "Divergent",
			title: running > 0 ? [{ text: String(running) }] : [],
			menu: [
				{ label: `Divergent · ${state}`, disabled: true },
				{ label: t(`menu.tasks.${plural(running)}`, { count: running }), disabled: true },
				waiting,
				{ type: "separator" },
				quickAsk,
				{ label: t("menu.open"), symbol: "macwindow", onSelect: () => { showMainWindow(); openPlace("thread"); } },
				...places,
				{ label: t("menu.settings"), symbol: "gearshape", onSelect: () => openSettings() },
				{ type: "separator" },
				{ label: t("menu.quit"), onSelect: () => Application.quit() },
			],
		});
	});
}
