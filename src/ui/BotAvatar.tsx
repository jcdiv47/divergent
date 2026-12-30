// A bot's avatar and the picker that changes it (docs/DESIGN.md "Bot avatars"): a disc in one of the tile colors with the
// name's first letter, or a symbol in its place.

import { Text, View } from "nsh";
import { Toggle, ToggleGroup } from "nsh/base";
import { t } from "nsh/i18n";
import { Avatar } from "nsh-ui";
import { haptics } from "./haptics";
import { Icon, type IconName } from "./Icon";
import { transition } from "./motion";
import { pointer } from "./size";
import { focusRing } from "./surfaces";
import { TILE_COLORS, tileBg, type TileColor } from "./tile";

export const BOT_SYMBOLS = ["house", "users", "server", "code", "globe", "book-open", "brain", "chart-line", "wallet", "calendar", "mail", "map-pin", "flame", "palette", "zap"] as const satisfies readonly IconName[];
export type BotSymbol = (typeof BOT_SYMBOLS)[number];

/** Without a symbol it shows the name's first letter. */
export type Look = { color: TileColor; symbol?: BotSymbol };

/** Who a bot is at a glance: what an avatar draws. `primary`: it is
 * this device's primary bot, which its avatar says in the list and on its page. */
export type Face = { name: string; look: Look; primary?: boolean };

/** `corner` on another thing of the bot's, `xs` in a pointer's menu and a room's messages, `title` in a page's title and a phone's menu, `sm` in a row, `md` on a card, `lg` on the identity card, `xl` pinned to the top of the phone's list and at the head of a bot's page. */
export type AvatarSize = "corner" | "xs" | "title" | "sm" | "md" | "lg" | "xl";
const sizes: Record<AvatarSize, number> = pointer ? { corner: 16, xs: 20, title: 24, sm: 24, md: 32, lg: 44, xl: 64 } : { corner: 22, xs: 20, title: 26, sm: 32, md: 36, lg: 48, xl: 80 };

const firstLetter = (name: string) => ([...name.trim()][0] ?? "").toUpperCase();

/** Decorative: the bot's name always stands beside it. A bot still without a name shows the bot glyph. The
 * primary bot carries a star. */
export function BotAvatar(props: Face & { size?: AvatarSize }) {
	const size = () => sizes[props.size ?? "md"];
	const badge = () => Math.max(11, Math.round(size() * (size() > 60 ? 0.28 : 0.4)));
	const glyph = (): IconName | undefined => props.look.symbol ?? (firstLetter(props.name) ? undefined : "bot");
	return (
		<Avatar
			name={props.name}
			accessibilityLabel=""
			class="shrink-0"
			style={{ width: size(), height: size() }}
			fallbackClass={`${tileBg[props.look.color]} transition-colors duration-240 ease-move motion-reduce:transition-none`}
			fallback={
				// Its own line height: the library gives the initials of its own sizes theirs, which cuts a larger letter off.
				<If when={glyph()} else={<Text class="font-semibold text-tile-foreground" style={{ fontSize: Math.round(size() * 0.44), lineHeight: Math.round(size() * 0.6) }}>{firstLetter(props.name)}</Text>}>
					<Icon name={glyph()!} size={Math.round(size() * 0.54)} tone="onTile" />
				</If>
			}
		>
			<If when={props.primary}>
				<View class="absolute -end-0.5 -bottom-0.5 items-center justify-center rounded-full bg-foreground" style={{ width: badge(), height: badge() }}>
					<Icon name="star-filled" size={Math.round(badge() * 0.6)} tone="inverseInk" />
				</View>
			</If>
		</Avatar>
	);
}

const COLUMNS = 8;
/** The letter first, then the symbols, as many to a row as there are colors, so the rows share their columns. */
const CHOICES: (BotSymbol | null)[] = [null, ...BOT_SYMBOLS];
const ROWS = Array.from({ length: Math.ceil(CHOICES.length / COLUMNS) }, (_, i) => CHOICES.slice(i * COLUMNS, (i + 1) * COLUMNS));

const cell = `group flex-1 items-center justify-center rounded-(--radius-md) ${pointer ? "h-9" : "h-11"} ${focusRing}`;
const disc = `items-center justify-center rounded-full ${pointer ? "size-7" : "size-9"} ${transition.press} group-active:scale-95 motion-reduce:group-active:scale-100`;

/** Chooses a look: a row of colors, then the letter and the symbols. The chosen color carries a check, the chosen symbol
 * stands on that color. The arrow keys move within each set; Space or Return chooses. */
export function LookPicker(props: { name: string; value: Look; onChange: (look: Look) => void }) {
	const choose = (look: Look) => {
		haptics.selection();
		props.onChange(look);
	};
	return (
		<View class="gap-1.5">
			<Text class="text-sm font-medium text-foreground">{t("look.title")}</Text>
			<View class={`gap-1 rounded-(--alert-radius) bg-fill ${pointer ? "p-1.5" : "p-2"}`} style={{ borderCurve: "continuous" }}>
				<ToggleGroup axis="horizontal" accessibilityLabel={t("look.colors")} class="flex-row">
					<Each of={[...TILE_COLORS]}>
						{(color) => (
							<Toggle pressed={props.value.color === color()} onChange={() => choose({ ...props.value, color: color() })} accessibilityLabel={t(`look.color.${color()}`)} testID={`look-${color()}`} class={cell}>
								<View class={`${disc} ${tileBg[color()]} group-hover:opacity-85`}>
									<If when={props.value.color === color()}>
										<Icon name="check" size={pointer ? 14 : 18} tone="onTile" />
									</If>
								</View>
							</Toggle>
						)}
					</Each>
				</ToggleGroup>
				<View accessibilityElementsHidden class="mx-1 h-px bg-border" />
				<ToggleGroup accessibilityLabel={t("look.symbols")}>
					<Each of={ROWS}>
						{(row) => (
							<View class="flex-row">
								<Each of={row()}>
									{(symbol) => {
										const chosen = () => (props.value.symbol ?? null) === symbol();
										const letter = () => firstLetter(props.name) || "A";
										return (
											<Toggle
												pressed={chosen()}
												onChange={() => choose({ color: props.value.color, ...(symbol() && { symbol: symbol()! }) })}
												accessibilityLabel={symbol() ? t(`look.symbol.${symbol()!}`) : t("look.letter")}
												testID={`look-${symbol() ?? "letter"}`}
												class={cell}
											>
												<View class={`${disc} ${chosen() ? tileBg[props.value.color] : "group-hover:bg-hover"}`}>
													<If when={symbol()} else={<Text class={`font-semibold ${pointer ? "text-sm" : "text-base"} ${chosen() ? "text-tile-foreground" : "text-muted-foreground"}`}>{letter()}</Text>}>
														<Icon name={symbol()!} size={pointer ? 15 : 19} tone={chosen() ? "onTile" : "muted"} />
													</If>
												</View>
											</Toggle>
										);
									}}
								</Each>
							</View>
						)}
					</Each>
				</ToggleGroup>
			</View>
		</View>
	);
}
