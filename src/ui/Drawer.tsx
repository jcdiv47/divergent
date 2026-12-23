// A page with a drawer at its left edge (the phone's Places): the page slides aside under the finger and shows it.
//
// The drag is native. The platform moves `x` with the finger, and the page, the drawer and the scrim are bound to it, so
// none of them waits for the app's code. Letting go hands the finger's speed to a spring; a drag that starts while it
// still moves takes over from where it is.

import { createAnimatedValue, effect, type JSX, Keyboard, reduceMotion, signal, untracked, View, windowSize } from "nsh";
import { BackHandler } from "nsh/mobile";
import { t } from "nsh/i18n";
import { distance, spring } from "./motion";

/** The most a drawer covers, and the least of the page it leaves in view: enough to see it and to tap it. */
const MAX_WIDTH = 360;
const PAGE_LEFT = 48;
/** How far ahead (seconds) a release looks: a short flick opens or closes as a long drag does. */
const LOOK_AHEAD = 0.2;
/** Sideways travel before the drag starts. More than a scroll view's own 10 points, so a table or a code block that
 * scrolls sideways under the finger keeps its drags. */
const START = 14;
/** When a closing drawer is closed to the eye: under half a point from its end, however fast it was let go (ms). Its
 * spring runs on for as long again before it says it rests, and what waits for the drawer would wait for nothing. */
const CLOSED = 500;

export function Drawer(props: {
	open: boolean;
	onOpenChange: (open: boolean) => void;
	/** A swipe to the right opens it (default true). Off on a page whose swipe to the right goes back. */
	swipe?: boolean;
	/** It is all the way closed, and out of the view. */
	onClosed?: () => void;
	/** What screen readers call the drawer. */
	label: string;
	/** What it holds: made each time it opens. */
	drawer: () => JSX.Element;
	/** The page. */
	children: JSX.Element;
	testID?: string;
}) {
	const width = () => Math.min(MAX_WIDTH, windowSize().width - PAGE_LEFT);
	/** How far the page stands to the right, in points. A drag can take it past either end: `at` stays between them. */
	const x = createAnimatedValue(0);
	/** The drawer is in the view: open, or a finger or a spring moves it. */
	const shown = signal(false);
	/** Where it was last sent. A drag that already sent it there leaves nothing for `open`'s change to do. */
	let aimed = 0;
	/** Counts what moves it, so a move that another took over from closes nothing. */
	let move = 0;

	const send = (to: number, velocity = 0) => {
		aimed = to;
		const mine = ++move;
		const settled = () => {
			if (move !== mine || to !== 0) return;
			move += 1;
			shown.set(false);
			props.onClosed?.();
		};
		if (to !== 0) {
			shown.set(true);
			Keyboard.dismiss();
		}
		if (untracked(reduceMotion)) {
			x.set(to);
			settled();
			return;
		}
		void x.spring(to, { ...spring.gentle, velocity });
		if (to === 0) setTimeout(settled, CLOSED);
	};

	let placed = untracked(width);
	effect(() => {
		const to = props.open ? width() : 0;
		untracked(() => {
			// The window changed size around an open drawer: it keeps to its new edge at once.
			if (to !== 0 && placed !== width() && aimed === placed) {
				aimed = to;
				x.set(to);
			} else if (to !== aimed) send(to);
			placed = width();
		});
	});
	// Android's back button closes it before it leaves the page.
	BackHandler.on("press", () => {
		if (!untracked(() => props.open)) return false;
		props.onOpenChange(false);
		return true;
	});

	const at = () => x.interpolate({ inputRange: [0, width()], outputRange: [0, width()] });
	/** It keeps the drag until it is all the way closed, whatever page is under it by then: a finger can catch it on its
	 * way, and taking the drag off a view that moves would stop it short. */
	const swipes = () => shown() || props.swipe !== false;
	return (
		<View
			class="flex-1 overflow-hidden bg-grouped dark:bg-card"
			pan={swipes() ? { x } : undefined}
			panActivation={{ activeOffsetX: START, failOffsetY: START, direction: props.open ? "left" : "right" }}
			onPanStart={
				swipes()
					? () => {
							move += 1;
							shown.set(true);
							Keyboard.dismiss();
						}
					: undefined
			}
			onPanEnd={
				swipes()
					? (e) => {
							const from = Math.max(0, Math.min(width(), e.value?.x ?? 0));
							const open = e.cancelled ? props.open : from + e.velocity.x * LOOK_AHEAD > width() / 2;
							// Past an end, the spring starts from the end: what the finger did beyond it never showed.
							x.set(from);
							send(open ? width() : 0, e.cancelled ? 0 : e.velocity.x);
							if (open !== props.open) props.onOpenChange(open);
						}
					: undefined
			}
		>
			<If when={shown()}>
				{/* It comes from a little further left than its place, so it reads as lying under the page. */}
				<View
					role="dialog"
					accessibilityLabel={props.label}
					accessibilityElementsHidden={!props.open}
					class="absolute inset-y-0 left-0"
					style={{ width: width(), translate: [x.interpolate({ inputRange: [0, width()], outputRange: [reduceMotion() ? 0 : -distance.drawer, 0] }), 0] }}
					testID={props.testID}
				>
					{props.drawer()}
				</View>
			</If>
			<View
				class="flex-1 overflow-hidden bg-background"
				style={{ translate: [at(), 0] }}
			>
				<View class="flex-1" accessibilityElementsHidden={props.open}>{props.children}</View>
				<If when={shown()}>
					{/* The page dims as it moves; a tap on what is left of it closes the drawer. */}
					<View
						class="absolute inset-0 bg-scrim"
						style={{ opacity: x.interpolate({ inputRange: [0, width()], outputRange: [0, 1] }), pointerEvents: props.open ? "auto" : "none" }}
						role="button"
						accessibilityLabel={t("common.close")}
						onPress={() => props.onOpenChange(false)}
						testID={props.testID ? `${props.testID}-close` : undefined}
					/>
				</If>
			</View>
		</View>
	);
}
