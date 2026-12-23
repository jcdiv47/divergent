// How each bot looks (docs/DESIGN.md "Bot avatars"): the color and symbol chosen for it, or until one is chosen, its
// initial on a color that follows from its ID, so it is the same on every screen and after every start.

import { type Bot, DEFAULT_BOT, deviceState } from "../agent";
import { BOT_SYMBOLS, type BotSymbol, type Look, TILE_COLORS } from "../ui";

/** Every color but the default bot's blue. */
const OTHERS = TILE_COLORS.filter((c) => c !== "blue");

function drawn(botId: string): Look {
	if (botId === DEFAULT_BOT) return { color: "blue" };
	let sum = 0;
	for (const c of botId) sum = (sum * 31 + c.charCodeAt(0)) >>> 0;
	return { color: OTHERS[sum % OTHERS.length]! };
}

/** A bot's look. A name this version doesn't draw (a paired Mac may run a newer one) falls back. */
export function lookOf(bot: Pick<Bot, "id" | "look"> | undefined): Look {
	const own = drawn(bot?.id ?? DEFAULT_BOT);
	const color = TILE_COLORS.find((c) => c === bot?.look?.color) ?? own.color;
	const symbol = BOT_SYMBOLS.find((s) => s === bot?.look?.symbol);
	return symbol ? { color, symbol } : { color };
}

/** What `BotAvatar` and the rows and menu items that show one take. */
export const avatarOf = (bot: Pick<Bot, "id" | "name" | "look">) => ({ name: bot.name, look: lookOf(bot) });

/** The default bot's avatar, before the agent sent its record too. */
export const defaultAvatar = () => avatarOf(deviceState()?.bots.find((b) => b.id === DEFAULT_BOT) ?? { id: DEFAULT_BOT, name: "Jarvis" });

/** A new bot starts with a color no other bot has, while there is one. */
export function freeColor(bots: Bot[]): Look["color"] {
	const taken = new Set(bots.map((b) => lookOf(b).color));
	return TILE_COLORS.find((c) => !taken.has(c)) ?? OTHERS[bots.length % OTHERS.length]!;
}

const SF_SYMBOLS: Record<BotSymbol, string> = {
	house: "house.fill",
	users: "person.2.fill",
	server: "server.rack",
	code: "chevron.left.forwardslash.chevron.right",
	globe: "globe",
	"book-open": "book.fill",
	brain: "brain",
	"chart-line": "chart.line.uptrend.xyaxis",
	wallet: "creditcard.fill",
	calendar: "calendar",
	mail: "envelope.fill",
	"map-pin": "mappin.and.ellipse",
	flame: "flame.fill",
	palette: "paintpalette.fill",
	zap: "bolt.fill",
};

/** The bot's SF Symbol in the phone's system menu, which draws no views: its symbol, or its initial in a circle. */
export function sfSymbolOf(bot: Bot): string {
	const { symbol } = lookOf(bot);
	if (symbol) return SF_SYMBOLS[symbol];
	const letter = bot.name.trim().slice(0, 1).toLowerCase();
	return /^[a-z0-9]$/.test(letter) ? `${letter}.circle.fill` : "person.crop.circle.fill";
}
