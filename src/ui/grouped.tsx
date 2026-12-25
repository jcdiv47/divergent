// Inset grouped lists (iOS Settings, macOS System Settings), and the small controls and data views artifacts and
// cards are drawn with. Features compose these; they never style controls themselves.

import { Image, type JSX, signal, Text, View } from "nsh";
import { Button as BaseButton, Checkbox as BaseCheckbox, Collapsible, Input, type MarkdownExtension, TextView, type TextViewRef } from "nsh/base";
import { haptics } from "./haptics";
import { Spinner } from "./feedback";
import { accentCaret } from "./Field";
import { Icon, type IconName } from "./Icon";
import { BotAvatar, type Face } from "./BotAvatar";
import { spring, transition } from "./motion";
import { largeText, pointer } from "./size";
import { tileBg, type TileColor } from "./tile";

const continuous = { borderCurve: "continuous" } as const;

/** An inset grouped section: a title, one card of rows divided by inset hairlines, and a note. */
export function Group(props: { title?: string; note?: string; children: JSX.Element; class?: string; testID?: string }) {
	return (
		<View class={`gap-1.5 ${props.class ?? ""}`} testID={props.testID}>
			<If when={props.title}>
				<Text role="header" class={pointer ? "px-1 text-[13px] font-semibold text-foreground" : "px-4 text-[15px] font-semibold text-muted-foreground"}>
					{props.title}
				</Text>
			</If>
			<View class={`overflow-hidden ${pointer ? "rounded-(--radius-md) bg-muted" : "rounded-(--radius-xl) bg-card"}`} style={continuous}>
				{props.children}
			</View>
			<If when={props.note}>
				<Text class={pointer ? "px-1 text-xs text-muted-foreground" : "px-4 text-[13px] leading-snug text-muted-foreground"}>{props.note}</Text>
			</If>
		</View>
	);
}

/** A Settings category's colored tile with a white glyph: these colors identify, never signal state. */
export function IconTile(props: { icon: IconName; color: TileColor; size?: "sm" | "md" }) {
	const s = () => (props.size === "sm" ? 20 : pointer ? 22 : 30);
	return (
		<View class={`items-center justify-center ${pointer ? "rounded-(--radius-xs)" : "rounded-(--radius-sm)"} ${tileBg[props.color]}`} style={{ width: s(), height: s(), ...continuous }}>
			<Icon name={props.icon} size={Math.round(s() * 0.62)} tone="onSolid" />
		</View>
	);
}

/** A text cut where a phrase shows in it, whatever its case. */
function marked(text: string, phrase: string): { text: string; match: boolean }[] {
	const out: { text: string; match: boolean }[] = [];
	const low = text.toLowerCase();
	const q = phrase.trim().toLowerCase();
	let from = 0;
	for (let at = q ? low.indexOf(q) : -1; at >= 0; at = low.indexOf(q, from)) {
		if (at > from) out.push({ text: text.slice(from, at), match: false });
		out.push({ text: text.slice(at, at + q.length), match: true });
		from = at + q.length;
	}
	if (from < text.length) out.push({ text: text.slice(from), match: false });
	return out;
}

/** A pressable row in a `Group`: icon tile or icon, title and detail, a trailing value, chevron or action in fixed lanes. */
export function Row(props: {
	title: string;
	detail?: string;
	/** A phrase to mark in the title, bold in the accent (what a search matched), and the most lines the title takes. */
	highlight?: string;
	titleLines?: 1 | 2 | 3;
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
	/** `avatar`: the icon takes an avatar's width, so its title lines up with rows that have one. */
	lane?: "avatar";
	/** At the trailing edge; under the words when a phone's text is very large, so they keep their width. */
	value?: string;
	chevron?: boolean;
	selected?: boolean;
	/** The chosen option of a list picker (iOS Settings' check mark): a check at the trailing edge, and screen readers
	 * say it is selected. */
	checked?: boolean;
	destructive?: boolean;
	/** A trailing control (a pill button, a switch), in its own lane. */
	action?: JSX.Element;
	/** The row's icon in a state's color (a saved key's check). */
	iconTone?: "success" | "warning" | "primary" | "muted" | "destructive";
	first?: boolean;
	onPress?: () => void;
	testID?: string;
}) {
	const body = (
		<>
			<If when={props.tile && props.icon}>
				<IconTile icon={props.icon!} color={props.tile!} />
			</If>
			<If when={props.avatar}>
				<BotAvatar {...props.avatar!} size="sm" />
			</If>
			<If when={props.letter}>
				<View accessibilityElementsHidden class={`items-center justify-center bg-fill ${pointer ? "size-5 rounded-(--radius-xs)" : "size-7 rounded-(--radius-sm)"}`} style={continuous}>
					<Text maxFontSizeMultiplier={1} class={`font-semibold text-muted-foreground ${pointer ? "text-[11px]" : "text-[15px]"}`}>{props.letter}</Text>
				</View>
			</If>
			<If when={props.picture}>
				{(src) => <Image src={src()} accessibilityElementsHidden class={`object-cover ${pointer ? "size-5 rounded-(--radius-xs)" : "size-7 rounded-(--radius-sm)"}`} />}
			</If>
			<If when={!props.tile && !props.picture && props.icon}>
				<View class={`items-center justify-center ${props.lane === "avatar" ? (pointer ? "w-6" : "w-8") : pointer ? "w-5" : "w-7"}`}>
					<If when={props.busy} else={<Icon name={props.icon!} size={pointer ? 16 : 20} tone={props.iconTone ?? "muted"} />}>
						<Spinner size={pointer ? 15 : 18} tone={props.iconTone ?? "muted"} />
					</If>
				</View>
			</If>
			<View class="min-w-0 flex-1 gap-0.5 py-0.5">
				<Text class={`${pointer ? "text-[13px]" : "text-base"} ${props.destructive ? "text-destructive" : "text-foreground"} ${props.titleLines === 1 ? "line-clamp-1" : props.titleLines === 2 ? "line-clamp-2" : props.titleLines === 3 ? "line-clamp-3" : ""}`}>
					<If when={props.highlight} else={props.title}>
						<Each of={marked(props.title, props.highlight ?? "")}>{(part) => (part().match ? <Text class="font-semibold text-accent-foreground">{part().text}</Text> : <Text>{part().text}</Text>)}</Each>
					</If>
				</Text>
				<If when={props.detail}>
					<Text class={`${pointer ? "text-xs" : "text-[13px]"} leading-snug text-muted-foreground ${props.detailLines === 1 ? "line-clamp-1" : props.detailLines === 2 ? "line-clamp-2" : ""}`}>{props.detail}</Text>
				</If>
				<If when={props.value && largeText()}>
					<Text class="text-base text-muted-foreground">{props.value}</Text>
				</If>
			</View>
			<If when={props.value && !largeText()}>
				<Text class={`shrink-0 ${pointer ? "text-[13px]" : "text-base"} text-muted-foreground`}>{props.value}</Text>
			</If>
			{props.action}
			<If when={props.checked}>
				<Icon name="check" size={pointer ? 14 : 18} tone="primary" />
			</If>
			<If when={props.chevron}>
				<Icon name="chevron-right" size={pointer ? 13 : 16} tone="faint" />
			</If>
		</>
	);
	const cls = () =>
		`flex-row items-center gap-3 ${pointer ? "min-h-10 px-3 py-1.5" : "min-h-12 px-4 py-2"} ${props.first ? "" : "border-t border-hairline"} ${props.selected ? "bg-selection" : ""}`;
	if (!props.onPress) return <View class={cls()} testID={props.testID}>{body}</View>;
	return (
		<BaseButton onPress={props.onPress} accessibilityLabel={props.title} accessibilityHint={[props.value, props.detail].filter(Boolean).join(", ") || undefined} selected={props.checked} testID={props.testID} class={`${cls()} ${transition.wash} hover:bg-hover active:bg-pressed focus-visible:bg-hover`}>
			{body}
		</BaseButton>
	);
}

/** A tick box with its label, for checklists and settings. */
export function Checkbox(props: { checked: boolean; label: string; /** Said by screen readers but not drawn (the row shows the name). */ hideLabel?: boolean; onChange: (checked: boolean) => void; disabled?: boolean; strike?: boolean; testID?: string }) {
	return (
		<BaseCheckbox
			checked={props.checked}
			disabled={props.disabled}
			onChange={({ checked }) => {
				haptics.selection();
				props.onChange(checked);
			}}
			accessibilityLabel={props.label}
			testID={props.testID}
			hitSlop={10}
			class={`flex-row items-center gap-3 ${pointer ? "min-h-7" : "min-h-11"} disabled:opacity-50`}
			indicatorClass={`items-center justify-center rounded-full border-2 ${pointer ? "size-4.5" : "size-6"} border-faint ${transition.press} checked:border-primary checked:bg-primary`}
			indicator={props.checked ? <Icon name="check" size={pointer ? 11 : 14} tone="onSolid" /> : undefined}
		>
			<If when={!props.hideLabel}>
				<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-base"} ${props.checked && props.strike !== false ? "text-muted-foreground line-through" : "text-foreground"}`}>{props.label}</Text>
			</If>
		</BaseCheckbox>
	);
}

/** A titled trigger over `Collapsible`; the chevron turns a quarter as it opens. */
export function Disclosure(props: { title: string; detail?: string; icon?: IconName; open?: boolean; defaultOpen?: boolean; onOpenChange?: (open: boolean) => void; children: JSX.Element; testID?: string }) {
	const own = signal(props.defaultOpen ?? false);
	const open = () => props.open ?? own();
	const set = (value: boolean) => {
		own.set(value);
		props.onOpenChange?.(value);
	};
	return (
		<Collapsible
			open={open()}
			reveal
			revealSpring={spring.snappy}
			content={<View class="pt-1">{props.children}</View>}
		>
			<View role="button" accessibilityLabel={props.title} accessibilityState={{ expanded: open() }} onPress={() => set(!open())} class={`flex-row items-center gap-1.5 self-start ${pointer ? "min-h-6" : "min-h-9"}`} testID={props.testID}>
				<If when={props.icon}>
					<Icon name={props.icon!} size={14} tone="muted" />
				</If>
				<Text class={`${pointer ? "text-xs" : "text-[13px]"} font-medium text-muted-foreground`}>{props.title}</Text>
				<If when={props.detail}>
					<Text class={`${pointer ? "text-xs" : "text-[13px]"} text-faint`}>{props.detail}</Text>
				</If>
				<View style={{ transform: [{ rotate: open() ? "90deg" : "0deg" }] }} class="transition-transform duration-180 ease-settle motion-reduce:transition-none">
					<Icon name="chevron-right" size={12} tone="faint" />
				</View>
			</View>
		</Collapsible>
	);
}

/** A bar of progress (0–1), in a tone. */
export function Progress(props: { value: number; tone?: "primary" | "success" | "warning" | "destructive"; label?: string }) {
	const fill = () => ({ primary: "bg-primary", success: "bg-success", warning: "bg-warning", destructive: "bg-destructive" })[props.tone ?? "primary"];
	return (
		<View class="gap-1">
			<If when={props.label}>
				<Text class="text-xs text-muted-foreground">{props.label}</Text>
			</If>
			<View class="h-1.5 overflow-hidden rounded-full bg-fill" role="progressbar" accessibilityValue={{ min: 0, max: 100, now: Math.round(Math.max(0, Math.min(1, props.value)) * 100) }}>
				{/* As wide as the track and moved along it: a transition runs on a transform, never on a width, which would jump. */}
				<View class={`h-full w-full rounded-full ${fill()} transition-transform duration-240 ease-move motion-reduce:transition-none`} style={{ translate: [`${(Math.max(0, Math.min(1, props.value)) - 1) * 100}%`, 0] }} />
			</View>
		</View>
	);
}

/** A number that matters, with its label and change. */
export function Metric(props: { value: string; label?: string; delta?: string; tone?: "success" | "warning" | "destructive" }) {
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

/** A label with its value trailing. */
export function KeyValue(props: { label: string; value: string }) {
	return (
		<View class="flex-row items-baseline justify-between gap-3 py-0.5">
			<Text class="text-sm text-muted-foreground">{props.label}</Text>
			<Text class="shrink text-right text-sm text-foreground tabular-nums">{props.value}</Text>
		</View>
	);
}

/** One line with a submit button (add an item). */
export function InlineField(props: { placeholder: string; onSubmit: (text: string) => void; icon?: IconName; testID?: string }) {
	const value = signal("");
	const send = () => {
		const text = value().trim();
		if (!text) return;
		props.onSubmit(text);
		value.set("");
	};
	return (
		<View class={`flex-row items-center gap-2 rounded-(--radius) bg-fill px-3 ${pointer ? "h-8" : "h-11"}`} style={continuous}>
			<Icon name={props.icon ?? "plus"} size={pointer ? 14 : 18} tone="muted" />
			<Input
				value={value()}
				onChange={({ value: v }) => value.set(v)}
				onSubmit={send}
				placeholder={props.placeholder}
				accessibilityLabel={props.placeholder}
				returnKeyType="done"
				submitBehavior="submit"
				testID={props.testID}
				class={`flex-1 bg-transparent text-foreground placeholder:text-muted-foreground ${accentCaret} ${pointer ? "text-[13px]" : "text-base"}`}
			/>
		</View>
	);
}

const markdownClasses = {
	root: `gap-2.5 text-foreground ${pointer ? "text-[14px] leading-[1.55]" : "text-base leading-[1.5]"}`,
	heading: "font-semibold text-foreground",
	heading1: `${pointer ? "text-lg" : "text-xl"} tracking-tight`,
	heading2: `${pointer ? "text-base" : "text-lg"} tracking-tight`,
	heading3: `${pointer ? "text-sm" : "text-base"}`,
	blockquote: "border-l-2 border-primary/40 pl-3 text-muted-foreground",
	code: `rounded-[5px] bg-fill px-1 py-0.5 font-mono ${pointer ? "text-xs" : "text-sm"}`,
	codeBlock: "rounded-(--radius) bg-fill",
	codeBlockCode: `p-3 font-mono leading-normal ${pointer ? "text-xs" : "text-sm"}`,
	listItem: "gap-1.5",
	list: "gap-1",
	taskMarker: "size-4 items-center justify-center rounded-[4px] border border-faint",
	taskMarkerChecked: "border-primary bg-primary text-primary-foreground",
	link: "text-accent-foreground",
	highlight: "rounded-[3px] bg-highlight px-0.5",
	table: "overflow-hidden rounded-(--radius) border border-hairline",
	tableHead: "bg-fill text-muted-foreground font-medium",
	tableCell: "px-3 py-2",
	rule: "border-t border-border my-1",
	image: "rounded-(--radius)",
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

/** A status dot in a state's color, with its words beside it. */
export function StatusDot(props: { tone: "success" | "warning" | "destructive" | "muted" | "primary"; label: string }) {
	const bg = () => ({ success: "bg-success", warning: "bg-warning", destructive: "bg-destructive", muted: "bg-faint", primary: "bg-primary" })[props.tone];
	return (
		<View class="flex-row items-center gap-1.5">
			<View class={`size-2 rounded-full ${bg()}`} />
			<Text class="text-xs text-muted-foreground">{props.label}</Text>
		</View>
	);
}
