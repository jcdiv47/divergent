// The system's notifications (docs/architecture/server.md "Notifications"): whether they are on, turning them on, and
// showing one. On Android the native side shows them, each kind in a channel of its own that the system's settings list.

import { cleanup, effect, lifecycle, Notifications, platform, signal, Storage, untracked } from "nsh";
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

/** Android has no push service of the user's own server: the app stays connected to its relay instead, with a service that
 * shows itself (docs/architecture/devices.md "Notifications"). On unless it was turned off, and only with notifications. */
const staying = signal<boolean | null>(null);
export const staysConnected = () => staying() === true;
/** It does so now: what a bot says comes by itself. */
const collecting = () => staysConnected() && access() === "granted";
export function setStaysConnected(on: boolean) {
	staying.set(on);
	void Storage.setItem("stay-connected", on ? "on" : "off");
}

/** Whether the app is free of the limits for saving battery: some makers end the connection while the phone lies still. */
const unrestricted = signal(true);
export const batteryAllows = () => unrestricted();
export const askBattery = () => Agent.askBattery();

/** How long the app keeps its tunnel after it left the screen: someone who looks elsewhere for a moment comes back to it. */
const REST_AFTER = 20_000;

/** Stays connected while this device has a space, and lets the tunnel rest meanwhile. */
export function followStaying(member: () => boolean) {
	if (platform.os === "ios") {
		// Through Apple, which takes no battery and nothing to decide.
		effect(() => {
			if (access() === null) return;
			const on = member() && access() === "granted";
			untracked(() => void Agent.stayConnected(on).catch((error: unknown) => console.error("notifications through Apple", error)));
		});
		return;
	}
	if (platform.os !== "android") return;
	void Storage.getItem("stay-connected").then((kept) => staying.set(kept !== "off"), () => staying.set(true));
	effect(() => {
		const wanted = staying();
		if (wanted === null || access() === null) return;
		const on = wanted && member() && access() === "granted";
		untracked(() => void Agent.stayConnected(on).catch((error: unknown) => console.error("stay connected", error)));
	});
	effect(() => {
		if (lifecycle() === "active") {
			untracked(() => unrestricted.set(Agent.batteryUnrestricted()));
			return;
		}
		if (!collecting()) return;
		const timer = setTimeout(() => Agent.spaceRest(), REST_AFTER);
		cleanup(() => clearTimeout(timer));
	});
}

export type AlertKind = "locked" | "answer" | "approval" | "decision" | "routine" | "reminder";
/** Each kind's channel on Android, and how much it asks for (docs/architecture/app.md "Notifications"). */
const CHANNELS = {
	answer: { channel: "answers", priority: "normal" },
	locked: { channel: "approvals", priority: "normal" },
	decision: { channel: "answers", priority: "normal" },
	approval: { channel: "approvals", priority: "high" },
	reminder: { channel: "reminders", priority: "high" },
	routine: { channel: "routines", priority: "quiet" },
} as const;
const channelName = (kind: AlertKind) => t(`notifications.channel.${CHANNELS[kind].channel}`);
/** What Android's settings call reminders. */
export const reminderChannel = () => channelName("reminder");

/** Shows one from a bot. Pressing it opens that bot's Thread. */
export async function showAlert(alert: { /** The space's, by which the same one from elsewhere takes its place. */ id?: string; kind: AlertKind; botId: string; title: string; body: string }) {
	if ((await Notifications.permission()) !== "granted") return;
	const { kind, botId, title, body } = alert;
	// On iPhone and the Mac a press says only this, so the bot is in it.
	const id = platform.os === "android" && alert.id ? alert.id : `${kind}:${botId}:${alert.id ?? Date.now()}`;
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
		// What stays connected tells of the answer by itself.
		const bot = lifecycle() === "active" || collecting() ? undefined : working();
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
