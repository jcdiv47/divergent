// How each bot looks (docs/DESIGN.md "Bot avatars"): the color and symbol chosen for it, or until one is chosen, its
// initial on a color that follows from its ID, so it is the same on every screen and after every start. And the icon of
// each artifact.

import { t } from "nsh/i18n";
import { type AppState, type Bot, currentHubReach, deviceState, macAway, macName } from "../agent";
import { ago } from "../format";
import { BOT_SYMBOLS, type Face, type IconName, type Look, TILE_COLORS } from "../ui";
import { icons } from "../ui/icons";

/** The bot a device starts with is blue, as the app's icon is. */
const FIRST_BOT = "jarvis";
/** Every other color. */
const OTHERS = TILE_COLORS.filter((c) => c !== "blue");

function drawn(botId: string): Look {
	if (botId === FIRST_BOT) return { color: "blue" };
	let sum = 0;
	for (const c of botId) sum = (sum * 31 + c.charCodeAt(0)) >>> 0;
	return { color: OTHERS[sum % OTHERS.length]! };
}

/** A bot's look. A name this version doesn't draw (a paired Mac may run a newer one) falls back. */
export function lookOf(bot: Pick<Bot, "id" | "look"> | undefined): Look {
	const own = drawn(bot?.id ?? FIRST_BOT);
	const color = TILE_COLORS.find((c) => c === bot?.look?.color) ?? own.color;
	const symbol = BOT_SYMBOLS.find((s) => s === bot?.look?.symbol);
	return symbol ? { color, symbol } : { color };
}

/** What `BotAvatar` and the rows and menu items that show one take. `onMac`: a bot of the paired Mac, and
 * `primary`: this device's primary bot, which the avatar says. */
export const avatarOf = (bot: Pick<Bot, "id" | "name" | "look">, onMac = false, primary = false): Face => ({ name: bot.name, look: lookOf(bot), onMac, primary });

/** The title over the paired Mac's bots, in words when it can't be reached. */
export function macTitle(): string {
	const on = t("bots.onHub", { mac: macName() });
	if (!macAway()) return on;
	const seen = currentHubReach()?.lastSeen;
	return `${on} · ${seen ? t("bots.awaySeen", { ago: ago(seen * 1000).toLowerCase() }) : t("bots.away")}`;
}

/** A new bot starts with a color no other bot has, while there is one. */
export function freeColor(bots: Bot[]): Look["color"] {
	const taken = new Set(bots.map((b) => lookOf(b).color));
	return TILE_COLORS.find((c) => !taken.has(c)) ?? OTHERS[bots.length % OTHERS.length]!;
}

/** What a bot is doing that needs words: waiting on you comes first. */
export function botActivity(bot: Bot, s: AppState | null = deviceState()): string | undefined {
	if (s?.approvals.some((a) => a.botId === bot.id) || s?.decisions.some((d) => d.botId === bot.id)) return t("bots.activity.waiting");
	if (bot.busy) return t("bots.activity.working");
	return undefined;
}

/** The icon an artifact names, or one for any page when it names none of the app's. */
export function artifactIcon(icon: string): IconName {
	const alias: Record<string, IconName> = { list: "list-checks", grid: "layout-grid", chart: "chart-line", calendar: "calendar", flame: "flame" };
	return (alias[icon] ?? (icon in icons ? icon : "layout-grid")) as IconName;
}
