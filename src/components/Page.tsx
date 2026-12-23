// Every pushed page: the system header on the page's ground on phones; on the desktops a title row that drags the
// window (`PageHeader`), with Back when the page sits above another. And `SidePanel`, a page's content beside another.

import { effect, type JSX, keyboardFrame, safeArea, Scroll, Text, untracked, View, type ViewRef } from "nsh";
import { currentWindow, isAvailable as desktopAvailable } from "nsh/desktop";
import { NavPage } from "nsh/base";
import { t } from "nsh/i18n";
import { back, phoneNav, placeNav, wide } from "../nav";
import { IconButton, liquidGlass, pointer } from "../ui";

export const TITLE_BAR = 52;
/** The iOS navigation bar's height under the status bar. */
export const NAV_BAR_HEIGHT = 54;
/** Where content starts under a transparent (Liquid Glass) phone header. */
export const topClearance = () => (liquidGlass && !wide() ? safeArea().top + NAV_BAR_HEIGHT : 0);

export function PageHeader(props: { title: string; /** In the title's place, before what drags the window. */ leading?: JSX.Element; trailing?: JSX.Element; canGoBack?: boolean; onBack?: () => void; backRef?: (button: ViewRef) => void }) {
	const win = desktopAvailable ? currentWindow() : null;
	return (
		<View class="flex-row items-center gap-2 px-4" style={{ height: win?.titleBar().height || TITLE_BAR }}>
			<If when={props.canGoBack}>
				<IconButton ref={props.backRef} icon="chevron-left" label={t("common.back")} onPress={props.onBack ?? back} />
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

export function Page(props: {
	title: string;
	children: JSX.Element;
	/** Trailing commands: icon buttons on the desktops and other phones. */
	trailing?: JSX.Element;
	/** The iOS bar's own buttons (Liquid Glass), when the page has commands. */
	iosItems?: import("nsh/types").HeaderItem[];
	/** Settings and lists: the grouped ground on phones. */
	grouped?: boolean;
	/** Scrolls as one column (default true). */
	scroll?: boolean;
	testID?: string;
	/** Back for a page that isn't on a stack (an editor inside the Mac's Settings window). */
	onBack?: () => void;
}) {
	const ground = () => groundOf(props.grouped);
	const content = () =>
		props.scroll === false ? (
			<View class="flex-1" style={{ paddingTop: topClearance() }}>{props.children}</View>
		) : (
			<Scroll class="flex-1" contentClass={`gap-6 ${pointer ? "px-6 pt-2 pb-10" : "px-4 pt-3"}`}
				// On phones the content clears the home indicator and, while it shows, the keyboard, so a focused field can scroll above it.
				contentStyle={{ paddingTop: topClearance() + (pointer ? 8 : 12), paddingBottom: pointer ? undefined : Math.max(safeArea().bottom, 24) + keyboardFrame().height }} keyboardShouldPersistTaps="handled">
				<View class={`w-full gap-6 ${pointer ? "max-w-[720px] self-center" : ""}`}>{props.children}</View>
			</Scroll>
		);
	// One branch only: each read of a JSX prop builds new views, so the header's commands and the content exist once.
	return wide() ? (
		<View class={`flex-1 ${ground()}`} testID={props.testID}>
			<PageHeader title={props.title} trailing={props.trailing} canGoBack={props.onBack !== undefined || placeNav.routes().length > 1} onBack={props.onBack} />
			{content()}
		</View>
	) : (
		<NavPage
			title={props.title}
			headerClass={`${ground()} text-foreground tint-primary`}
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
			ios={props.iosItems ? { headerRightItems: props.iosItems } : undefined}
			headerRight={props.trailing}
			testID={props.testID}
		>
			<View class={`flex-1 ${ground()}`}>{content()}</View>
		</NavPage>
	);
}

export { phoneNav };
