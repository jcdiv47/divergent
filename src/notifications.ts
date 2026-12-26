// The system's notifications (docs/architecture/server.md "Notifications"): whether they are on, turning them on, and
// showing one. On Android the native side shows them, each kind in a channel of its own that the system's settings list.

import { effect, lifecycle, Notifications, platform, signal, untracked } from "nsh";
import { AppSettings } from "nsh/mobile";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";

type Access = "default" | "granted" | "denied" | "unavailable";
const access = signal<Access | null>(null);
/** Whether notifications may show: `default` until you were asked, null until the system has said. */
export const notificationAccess = () => access();

const refresh = () => Notifications.permission().then(access.set, () => access.set("unavailable"));

/** Reads it now and each time the app comes back: it may have been changed in the system's settings meanwhile. */
export function watchNotificationAccess() {
	effect(() => {
		if (lifecycle() === "active") untracked(() => void refresh());
	});
}

/** Turns notifications on, from a press that says so. The system asks once; after a no only its settings can. */
export async function turnOnNotifications() {
	if (access() === "denied") await AppSettings.open().catch(() => {});
	else await Notifications.requestPermission().then(access.set, () => {});
}

export type AlertKind = "answer" | "approval" | "decision" | "routine" | "reminder";
/** Each kind's channel on Android, and how much it asks for (docs/architecture/app.md "Notifications"). */
const CHANNELS = {
	answer: { channel: "answers", priority: "normal" },
	decision: { channel: "answers", priority: "normal" },
	approval: { channel: "approvals", priority: "high" },
	reminder: { channel: "reminders", priority: "high" },
	routine: { channel: "routines", priority: "quiet" },
} as const;
const channelName = (kind: AlertKind) => t(`notifications.channel.${CHANNELS[kind].channel}`);
/** What Android's settings call reminders. */
export const reminderChannel = () => channelName("reminder");

/** Shows one from a bot. Pressing it opens that bot's Thread. */
export async function showAlert(alert: { kind: AlertKind; botId: string; title: string; body: string }) {
	if ((await Notifications.permission()) !== "granted") return;
	const { kind, botId, title, body } = alert;
	const id = `${kind}:${botId}:${Date.now()}`;
	const { channel, priority } = CHANNELS[kind];
	if (platform.os === "android") Agent.showAlert({ id, title, body, botId, channel, channelName: channelName(kind), priority });
	else await Notifications.show({ id, title, body, silent: priority === "quiet" });
}

/** The system stops an app that left the screen: while `working` names a bot, a run goes on for about three minutes on
 * Android, with a notification that says so, and for about 30 seconds on iPhone and iPad. */
export function keepWorking(working: () => { id: string; name: string } | undefined) {
	if (platform.os !== "android" && platform.os !== "ios") return;
	let on = false;
	effect(() => {
		// Asked for as the app leaves: afterwards Android refuses, and iOS has suspended it.
		const bot = lifecycle() === "active" ? undefined : working();
		if (!bot && !on) return;
		if (bot && on) return;
		on = bot !== undefined;
		Agent.keepWorking(bot ? { title: t("notifications.working.title", { bot: bot.name }), text: t("notifications.working.detail"), botId: bot.id, channelName: t("notifications.channel.working") } : null);
	});
}

/** Calls `opened` with the bot a pressed notification is from. Those the native side shows, Android's and an iPhone's
 * reminders, come from it (`open-thread`). */
export function onAlertPress(opened: (botId: string) => void) {
	Notifications.on("press", ({ id }) => {
		const botId = id.split(":")[1];
		if (botId) opened(botId);
	});
}
