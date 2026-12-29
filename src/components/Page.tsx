// Every pushed page: the system header on the page's ground on phones; on the desktops a title row that drags the
// window (`PageHeader`), with Back when the page sits above another. And `SidePanel`, a page's content beside another.

import { cleanup, context, effect, type JSX, keyboardFrame, safeArea, Scroll, signal, Text, untracked, View, type ViewRef } from "nsh";
import { currentWindow, isAvailable as desktopAvailable } from "nsh/desktop";
import { NavPage } from "nsh/base";
import { t } from "nsh/i18n";
import { back, placeNav, wide } from "../nav";
import { currentBotFace, severalBots, spaceView } from "../agent";
import { SpaceAway } from "./SpaceAway";
import { SpaceLine } from "./SpaceLine";
import { type Action, IconButton, liquidGlass, pointer, ScrollEdge, StandingContext } from "../ui";

export const TITLE_BAR = 52;
/** The iOS navigation bar's height under the status bar. */
export const NAV_BAR_HEIGHT = 54;
/** Where the Thread starts under its transparent phone header. Every other page has an opaque one, on its own ground: the
 * system draws a transparent header over a pale material of its own. */
export const topClearance = () => (liquidGlass && !wide() ? safeArea().top + NAV_BAR_HEIGHT : 0);

export function PageHeader(props: { title: string; /** In the title's place, before what drags the window. */ leading?: JSX.Element; trailing?: JSX.Element; canGoBack?: boolean; onBack?: () => void; backRef?: (button: ViewRef) => void }) {
	const win = desktopAvailable ? currentWindow() : null;
	const trail = TrailContext();
	return (
		<View class="flex-row items-center gap-2 px-4" style={{ height: win?.titleBar().height || TITLE_BAR + safeArea().top, paddingTop: win ? 0 : safeArea().top }}>
			<If when={trail} else={
				<If when={props.canGoBack}>
					<IconButton ref={props.backRef} icon="chevron-left" label={t("common.back")} onPress={props.onBack ?? back} />
				</If>
			}>
				<View class="flex-row rounded-full bg-well p-0.5">
					<IconButton icon="chevron-left" label={t("common.back")} size="sm" shape="round" disabled={!trail!.canBack()} onPress={trail!.back} />
					<IconButton icon="chevron-right" label={t("common.forward")} size="sm" shape="round" disabled={!trail!.canForward()} onPress={trail!.forward} />
				</View>
			</If>
			{props.leading}
			{/* Only the title drags the window, so the header's buttons always take presses. */}
			<View desktop={{ windowDrag: true }} class="h-full flex-1 justify-center">
				<If when={props.title}>
					<Text role="header" class="truncate text-[15px] font-semibold text-foreground">{props.title}</Text>
				</If>
			</View>
			{props.trailing}
		</View>
	);
}

/** The commands of a page as iOS's own bar button and menu, from the same actions its "…" button takes elsewhere. */
export function headerMenu(label: string, actions: Action[]): import("nsh/types").HeaderItem {
	return {
		key: "more",
		symbol: "ellipsis",
		label,
		menu: actions.flatMap((a) => [...(a.separated ? [{ type: "separator" } as const] : []), { id: a.id, label: a.label, symbol: a.symbol, checked: a.checked, disabled: a.disabled, destructive: a.destructive, onSelect: a.onSelect }]),
	};
}

/** Back and forward through what the Mac's Settings window showed. Its pages draw them in their title bar. */
export type Trail = { canBack: () => boolean; canForward: () => boolean; back: () => void; forward: () => void };
export const TrailContext = context<Trail | null>(null);

const groundOf = (grouped?: boolean) => (grouped && !pointer ? "bg-grouped" : "bg-background");

/** A page's content in a column beside what it is about, with Back inside it and its own Close. `takeFocus`: it replaces
 * a page that had the keyboard's focus, which goes to its first button. */
export function SidePanel(props: { title: string; children: JSX.Element; onBack?: () => void; onClose: () => void; takeFocus?: boolean; testID?: string }) {
	let backButton: ViewRef | undefined;
	let closeButton: ViewRef | undefined;
	effect(() => {
		if (untracked(() => props.takeFocus)) (backButton ?? closeButton)?.focus();
	});
	return (
		<View class={`flex-1 ${groundOf(true)}`} testID={props.testID}>
			<PageHeader title={props.title} canGoBack={props.onBack !== undefined} onBack={props.onBack} backRef={(button) => (backButton = button)} trailing={<IconButton ref={(button) => (closeButton = button)} icon="x" label={t("common.close")} onPress={props.onClose} testID="close-panel" />} />
			<Scroll class="flex-1" contentClass="gap-6 px-4 pt-2" contentStyle={{ paddingBottom: Math.max(safeArea().bottom, 24) + keyboardFrame().height }} keyboardShouldPersistTaps="handled">
				{props.children}
			</Scroll>
		</View>
	);
}

/** A page's content in one scrolling column. A page that also has a part that scrolls by itself (a note's text while it is
 * edited) uses it inside `scroll={false}`. */
export function PageScroll(props: { children: JSX.Element; wide?: boolean }) {
	return (
		<Scroll class="flex-1" contentClass={`gap-6 ${pointer ? "px-6 pt-2 pb-10" : "px-4 pt-3"}`}
			// On phones the content clears the home indicator and, while it shows, the keyboard, so a focused field can scroll above it.
			// Turned on its side, a phone's camera is beside the content too.
			contentStyle={{ paddingTop: pointer ? 8 : 12, paddingBottom: pointer ? undefined : Math.max(safeArea().bottom, 24) + keyboardFrame().height, ...(pointer ? {} : { paddingLeft: Math.max(safeArea().left, 16), paddingRight: Math.max(safeArea().right, 16) }) }} keyboardShouldPersistTaps="handled">
			<View class={`w-full gap-6 ${pointer ? `${props.wide ? "max-w-[1080px]" : "max-w-[720px]"} self-center` : ""}`}>{props.children}</View>
		</Scroll>
	);
}

export function Page(props: {
	title: string;
	children: JSX.Element;
	/** Trailing commands: icon buttons on the desktops and other phones. */
	trailing?: JSX.Element;
	/** The iOS bar's own buttons (Liquid Glass), when the page has commands. */
	iosItems?: import("nsh/types").HeaderItem[];
	/** Settings and lists: the grouped ground on phones. */
	grouped?: boolean;
	/** As wide as 1080pt on the desktops, for a page of tiles (720pt otherwise). */
	wide?: boolean;
	/** Scrolls as one column (default true). */
	scroll?: boolean;
	/** One of a bot's places: its title where there are several bots, saying whose it is (`BotTitle`). */
	heading?: () => JSX.Element;
	/** What it asks the space for, where that isn't part of what the space sends by itself: how old it is shows on top. */
	reads?: string;
	/** What it holds scrolls under the header (default: as `scroll`), for a page that lays out its own scrolling. */
	underHeader?: boolean;
	testID?: string;
	/** Back for a page that isn't on a stack (an editor inside the Mac's Settings window). */
	onBack?: () => void;
}) {
	const ground = () => groundOf(props.grouped);
	const fromSpace = () => props.heading !== undefined || props.reads !== undefined;
	const content = () =>
		props.scroll === false ? (
			<View class="flex-1">
				<If when={fromSpace()}><SpaceLine reads={props.reads} class="px-4" /></If>
				{props.children}
			</View>
		) : (
			<PageScroll wide={props.wide}>
				<If when={fromSpace()}><SpaceLine reads={props.reads} /></If>
				{/* A place has nothing to show, not even that it is empty, until the space has sent it. */}
				<If when={props.heading !== undefined && spaceView() === null} else={props.children}>
					<SpaceAway />
				</If>
			</PageScroll>
		);
	// It stands once its transition ended.
	const stands = signal(false);
	// One that never says so doesn't keep its field from the keys.
	const late = setTimeout(() => stands.set(true), 1000);
	cleanup(() => clearTimeout(late));
	/** A bot's place above the results of a search, which can't turn to another bot's there: whose it is follows its name. */
	const title = () => (props.heading !== undefined && !headed() && severalBots() ? t("settings.bots.pageOf", { page: props.title, bot: currentBotFace().name }) : props.title);
	const headed = () => props.heading !== undefined && (!wide() || placeNav.routes().length === 1) && severalBots();
	// One branch only: each read of a JSX prop builds new views, so the header's commands and the content exist once.
	return wide() ? (
		<View class={`flex-1 ${ground()}`} testID={props.testID}>
			<PageHeader title={headed() ? "" : title()} leading={<If when={headed()}>{props.heading!()}</If>} trailing={props.trailing} canGoBack={props.onBack !== undefined || placeNav.routes().length > 1} onBack={props.onBack} />
			{content()}
		</View>
	) : (
		<NavPage
			title={props.title}
			headerTitle={headed() ? props.heading!() : undefined}
			headerTitleAlign={headed() ? "center" : undefined}
			headerClass={`${ground()} text-foreground tint-primary`}
			headerShadowVisible={false}
			ios={{ headerRightItems: props.iosItems }}
			headerRight={props.trailing}
			onTransitionEnd={({ closing }) => !closing && stands.set(true)}
			testID={props.testID}
		>
			<View class={`flex-1 ${ground()}`}>
				<StandingContext.Provider value={{ stands }}>{content()}</StandingContext.Provider>
				{/* What scrolls under the bar dissolves into the page instead of being cut at a line. */}
				<ScrollEdge height={0} fade={12} ground={props.grouped ? "grouped" : "background"} visible={props.underHeader ?? props.scroll !== false} />
			</View>
		</NavPage>
	);
}
