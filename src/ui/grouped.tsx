// Inset grouped lists (iOS Settings, macOS System Settings) on the library's `Card` and `Item`, and the small data views
// artifacts and cards are drawn with. The library's `Item` is no button, so a row that is pressed as a whole is one here.

import { Image, type JSX, signal, Text, View } from "nsh";
import { Button as BaseButton, Collapsible, type MarkdownExtension, TextView, type TextViewRef } from "nsh/base";
import { Badge, type BadgeVariant, Button, Card, DescriptionDetails, DescriptionItem, DescriptionList, DescriptionTerm, Item, ItemActions, ItemContent, ItemDescription, ItemMedia, Progress, Spinner } from "nsh-ui";
import { BotAvatar, type Face } from "./BotAvatar";
import { Icon, type IconName } from "./Icon";
import { spring, transition } from "./motion";
import { largeText, pointer } from "./size";
import { continuous } from "./surfaces";
import { tileBg, type TileColor } from "./tile";

/** An inset grouped section: a title, one card of rows divided by hairlines, and a note. */
export function Group(props: { title?: string; note?: string; children: JSX.Element; testID?: string }) {
	return (
		<View class="gap-2" testID={props.testID}>
			<If when={props.title}>
				<Text role="header" class="px-4 text-sm font-semibold text-foreground">{props.title}</Text>
			</If>
			<Card class="gap-0 overflow-hidden p-0" style={continuous}>{props.children}</Card>
			<If when={props.note}>
				<Text class={`px-4 text-muted-foreground ${pointer ? "text-xs" : "text-[13px] leading-snug"}`}>{props.note}</Text>
			</If>
		</View>
	);
}

/** A Settings category's colored tile with a white glyph: these colors identify, never signal state. */
export function IconTile(props: { icon: IconName; color: TileColor; size?: "sm" | "md" }) {
	const s = () => (props.size === "sm" ? 20 : pointer ? 24 : 30);
	return (
		<View class={`items-center justify-center rounded-(--radius-sm) ${tileBg[props.color]}`} style={{ width: s(), height: s(), ...continuous }}>
			<Icon name={props.icon} size={Math.round(s() * 0.62)} tone="onTile" />
		</View>
	);
}

/** A row in a `Group`: icon tile or icon, title and detail, a trailing value, chevron or action in fixed lanes. With
 * `onPress` all of it is the button. */
export function Row(props: {
	title: string;
	detail?: string;
	/** The most lines the title takes. */
	titleLines?: 1 | 2;
	/** Its icon is a turning spinner: the work it names is going on. */
	busy?: boolean;
	/** The most lines the detail takes, for text someone wrote (a report, a note's start); all of it without. */
	detailLines?: 1 | 2;
	icon?: IconName;
	tile?: TileColor;
	/** A bot's avatar in the icon's place. */
	avatar?: Face;
	/** A letter on a quiet tile in the icon's place: a website's, by its name. */
	letter?: string;
	/** A small picture in the icon's place, once it is there: a photo's. */
	picture?: string | null;
	/** At the trailing edge; under the words when a phone's text is very large, so they keep their width. */
	value?: string;
	chevron?: boolean;
	/** The chosen option of a list picker (iOS Settings' check mark): a check at the trailing edge, and screen readers
	 * say it is selected. */
	checked?: boolean;
	destructive?: boolean;
	/** A trailing control (a button, a switch), in its own lane. */
	action?: JSX.Element;
	/** The row's icon in a state's color (a saved key's check). */
	iconTone?: "success" | "warning" | "primary" | "muted" | "destructive";
	first?: boolean;
	onPress?: () => void;
	testID?: string;
}) {
	const small = pointer ? "size-6" : "size-7";
	const media = () => props.tile || props.avatar || props.letter || props.picture || props.icon || props.busy;
	const body = (
		<Item size={pointer ? "sm" : "lg"} class={`flex-1 flex-nowrap rounded-none ${pointer ? "min-h-11 gap-3 px-4 py-1.5" : "min-h-12 gap-3 px-4 py-2"}`}>
			<If when={media()}>
				<ItemMedia class="self-center">
					<If when={props.tile && props.icon}>
						<IconTile icon={props.icon!} color={props.tile!} />
					</If>
					<If when={props.avatar}>
						<BotAvatar {...props.avatar!} size="sm" />
					</If>
					<If when={props.letter}>
						<View class={`items-center justify-center rounded-(--radius-sm) bg-fill ${small}`} style={continuous}>
							<Text maxFontSizeMultiplier={1} class={`font-semibold text-muted-foreground ${pointer ? "text-xs" : "text-[15px]"}`}>{props.letter}</Text>
						</View>
					</If>
					<If when={props.picture}>
						{(src) => <Image src={src()} class={`object-cover rounded-(--radius-sm) ${small}`} />}
					</If>
					<If when={!props.tile && !props.picture && (props.icon || props.busy)}>
						{/* As wide as a letter's tile and an avatar, so the titles of one group start on one line. */}
						<View class={`items-center justify-center ${pointer ? "w-6" : "w-7"}`}>
							<If when={props.busy} else={<Icon name={props.icon!} size={pointer ? 16 : 20} tone={props.iconTone ?? (props.destructive ? "destructive" : "muted")} />}>
								<Spinner class={`${pointer ? "size-4" : "size-5"} ${props.iconTone === "primary" ? "text-link" : "text-muted-foreground"}`} />
							</If>
						</View>
					</If>
				</ItemMedia>
			</If>
			<ItemContent class="gap-0.5 py-0.5">
				{/* Not the library's title, which is as wide as its words: a long one ran on under the chevron and out of the card. */}
				<Text class={`${pointer ? "text-sm" : "text-base"} ${props.destructive ? "text-destructive" : "text-foreground"} ${props.titleLines === 1 ? "line-clamp-1" : props.titleLines === 2 ? "line-clamp-2" : ""}`}>{props.title}</Text>
				<If when={props.detail}>
					<ItemDescription class={`${pointer ? "text-xs" : "text-[13px] leading-snug"} ${props.detailLines === 1 ? "line-clamp-1" : props.detailLines === 2 ? "line-clamp-2" : "line-clamp-none"}`}>{props.detail ?? ""}</ItemDescription>
				</If>
				<If when={props.value && largeText()}>
					<ItemDescription class="line-clamp-none">{props.value ?? ""}</ItemDescription>
				</If>
			</ItemContent>
			<If when={(props.value && !largeText()) || props.action || props.checked || props.chevron}>
				<ItemActions class="shrink-0">
					<If when={props.value && !largeText()}>
						<Text class={`text-muted-foreground ${pointer ? "text-sm" : "text-base"}`}>{props.value}</Text>
					</If>
					{props.action}
					<If when={props.checked}>
						<Icon name="check" size={pointer ? 14 : 18} tone="primary" />
					</If>
					<If when={props.chevron}>
						<Icon name="chevron-right" size={pointer ? 13 : 16} tone="faint" />
					</If>
				</ItemActions>
			</If>
		</Item>
	);
	const line = () => `flex-row ${props.first ? "" : "border-t border-border"}`;
	if (!props.onPress) return <View class={line()} testID={props.testID}>{body}</View>;
	return (
		<BaseButton onPress={props.onPress} accessibilityLabel={props.title} accessibilityHint={[props.value, props.detail].filter(Boolean).join(", ") || undefined} selected={props.checked} testID={props.testID} class={`${line()} ${transition.wash} hover:bg-hover active:bg-pressed focus-visible:bg-hover`}>
			{body}
		</BaseButton>
	);
}

/** A titled trigger over `Collapsible`, one region the app shows and hides; the chevron turns a quarter as it opens. */
export function Disclosure(props: { title: string; detail?: string; icon?: IconName; open?: boolean; onOpenChange?: (open: boolean) => void; children: JSX.Element; testID?: string }) {
	const own = signal(false);
	const open = () => props.open ?? own();
	const set = (value: boolean) => {
		own.set(value);
		props.onOpenChange?.(value);
	};
	return (
		<Collapsible open={open()} reveal revealSpring={spring.snappy} content={<View class="pt-1">{props.children}</View>}>
			<Button variant="ghost" size="xs" expandable expanded={open()} accessibilityLabel={props.title} onPress={() => set(!open())} class="-ms-2.5 self-start" testID={props.testID}>
				<If when={props.icon}>
					<Icon name={props.icon!} size={14} tone="muted" />
				</If>
				{props.title}
				<If when={props.detail}>
					<Text class="text-xs text-faint">{props.detail}</Text>
				</If>
				<View style={{ transform: [{ rotate: open() ? "90deg" : "0deg" }] }} class="transition-transform duration-180 ease-settle motion-reduce:transition-none">
					<Icon name="chevron-right" size={12} tone="faint" />
				</View>
			</Button>
		</Collapsible>
	);
}

export type Tone = "primary" | "success" | "warning" | "destructive";

/** A share done (0–1) as a bar, in a tone, with its label over it, where every control has its own. */
export function ProgressBar(props: { value: number; tone?: Tone; label?: string }) {
	const fill = () => ({ primary: "bg-primary", success: "bg-success", warning: "bg-warning", destructive: "bg-destructive" })[props.tone ?? "primary"];
	return (
		<View class="gap-1.5">
			<If when={props.label}>
				<Text accessibilityElementsHidden class="text-xs text-muted-foreground">{props.label}</Text>
			</If>
			<Progress value={Math.max(0, Math.min(1, props.value)) * 100} accessibilityLabel={props.label} trackClass="h-1.5 bg-fill" indicatorClass={fill()} />
		</View>
	);
}

/** A number that matters, with its label and change. */
export function Metric(props: { value: string; label?: string; delta?: string; tone?: Tone }) {
	return (
		<View class="gap-0.5">
			<If when={props.label}>
				<Text class="text-xs font-medium text-muted-foreground">{props.label}</Text>
			</If>
			<Text class="text-2xl font-semibold tabular-nums text-foreground">{props.value}</Text>
			<If when={props.delta}>
				<Text class={`text-xs tabular-nums ${props.tone === "success" ? "text-success" : props.tone === "destructive" ? "text-destructive" : "text-muted-foreground"}`}>{props.delta}</Text>
			</If>
		</View>
	);
}

/** A label with its value. */
export function KeyValue(props: { label: string; value: string }) {
	return (
		<DescriptionList>
			<DescriptionItem>
				<DescriptionTerm>{props.label}</DescriptionTerm>
				<DescriptionDetails>{props.value}</DescriptionDetails>
			</DescriptionItem>
		</DescriptionList>
	);
}

/** How something stands, as a dot in the state's color; its words are beside it. */
export function StatusDot(props: { tone: "success" | "warning" | "destructive" | "muted" }) {
	const variant = (): BadgeVariant => (props.tone === "muted" ? "secondary" : props.tone);
	return <Badge presentation="dot" variant={variant()} accessibilityElementsHidden />;
}

const markdownClasses = {
	root: `gap-2.5 text-foreground ${pointer ? "text-sm leading-[1.55]" : "text-base leading-[1.5]"}`,
	heading: "font-semibold text-foreground",
	heading1: `${pointer ? "text-lg" : "text-xl"} tracking-tight`,
	heading2: `${pointer ? "text-base" : "text-lg"} tracking-tight`,
	heading3: `${pointer ? "text-sm" : "text-base"}`,
	blockquote: "border-l-2 border-link/40 pl-3 text-muted-foreground",
	code: `rounded-(--radius-sm) bg-fill px-1 py-0.5 font-mono ${pointer ? "text-xs" : "text-sm"}`,
	codeBlock: "rounded-(--radius-lg) bg-fill",
	codeBlockCode: `p-3 font-mono leading-normal ${pointer ? "text-xs" : "text-sm"}`,
	listItem: "gap-1.5",
	list: "gap-1",
	taskMarker: "size-4 items-center justify-center rounded-[4px] border border-input",
	taskMarkerChecked: "border-checkbox-checked bg-checkbox-checked text-checkbox-checked-foreground",
	link: "text-link",
	highlight: "rounded-[3px] bg-highlight px-0.5",
	table: "overflow-hidden rounded-(--radius-lg) border border-border",
	tableHead: "bg-fill text-muted-foreground font-medium",
	tableCell: "px-3 py-2",
	rule: "border-t border-border my-1",
	image: "rounded-(--radius-lg)",
};

/** Markdown as the app draws it: answers, notes, routine results. `streaming` draws an open `**` as if closed. */
export function Markdown(props: {
	text: string;
	streaming?: boolean;
	selectable?: boolean;
	muted?: boolean;
	onLink?: (url: string) => void;
	extensions?: MarkdownExtension[];
	/** A range of its plain text to mark, as a found passage. */
	mark?: { start: number; end: number };
	ref?: (view: TextViewRef) => void;
	testID?: string;
}) {
	return (
		<TextView
			ref={props.ref}
			searchMatches={props.mark ? [props.mark] : []}
			currentSearchMatch={props.mark ? 0 : null}
			markdown={props.text}
			options={{ streaming: props.streaming }}
			links={props.onLink ? "report" : "open"}
			onLinkPress={({ url }) => props.onLink?.(url)}
			selectable={props.selectable}
			codeBlockScrollbar={false}
			classes={props.muted ? { ...markdownClasses, root: `${markdownClasses.root} text-muted-foreground` } : markdownClasses}
			extensions={props.extensions}
			testID={props.testID}
		/>
	);
}
