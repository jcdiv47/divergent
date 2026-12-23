// A rail of short ticks beside a long page, one for each place worth jumping to (the Mac's message rail,
// docs/DESIGN.md "Message rail"). The ticks swell around the pointer, a card previews the one under it, a click jumps
// there and a drag scrubs. For the pointer: the page keeps a keyboard way to the same places.

import { computed, createMotion, type JSX, signal, Text, View } from "nsh";
import { duration, ease, transition } from "./motion";

/** Points between two ticks: this far apart while they fit, packed down to the least when there are many. */
const PITCH = { most: 9, least: 4 } as const;

/** How long a tick is against the one under the pointer, by its distance from it; the last is a tick at rest. */
const SWELL = [1, 0.68, 0.46, 0.35] as const;

/** A mouse wheel's notch, in points. */
const LINE = 40;

/** The rail's width, and the room it needs beside the page. */
export const tickRailWidth = 40;

export type Tick = { key: string; label: string };

export function TickRail(props: {
	ticks: Tick[];
	/** The place being read: its tick is brighter. */
	current: number;
	/** The page is moving, so the rail shows at full strength, as it does under the pointer. */
	awake?: boolean;
	/** The second paragraph of a tick's card. */
	detail: (index: number) => string;
	/** A tick was chosen; `scrub` while the pointer drags along the rail. */
	onSelect: (index: number, scrub: boolean) => void;
	/** The wheel turned over the rail, in points: it moves the page. */
	onWheel: (delta: number) => void;
	label: string;
	testID?: string;
}) {
	const height = signal(0);
	const cardHeight = signal(0);
	const pointed = signal<number | null>(null);
	const count = () => props.ticks.length;
	const pitch = () => Math.min(PITCH.most, Math.max(PITCH.least, height() / Math.max(1, count())));
	const shown = () => Math.min(height(), count() * pitch());
	const top = () => (height() - shown()) / 2;
	const hovered = () => {
		const i = pointed();
		return i !== null && i < count() ? i : null;
	};
	/** How far the ticks are moved up when even packed they don't fit: they follow the place being read, and hold still
	 * under the pointer. */
	const shift = computed((previous: number | undefined) => {
		const wanted = pointed() !== null && previous !== undefined ? previous : (props.current + 0.5) * pitch() - shown() / 2;
		return Math.max(0, Math.min(count() * pitch() - shown(), wanted));
	});
	const at = (y: number) => Math.min(count() - 1, Math.max(0, Math.floor((y + shift()) / pitch())));
	/** The tick the button went down on, where, and the last one a drag from it reached. */
	let held: { index: number; last: number; y: number } | undefined;
	let inside = false;
	/** The press became a drag, so letting go chooses nothing more: ticks are closer than a press may stray. */
	let dragged = false;
	const release = () => {
		held = undefined;
		if (!inside) pointed.set(null);
	};
	const length = (index: number) => {
		const h = hovered();
		return SWELL[h === null ? 3 : Math.min(3, Math.abs(index - h))]!;
	};
	const color = (index: number) => (index === props.current ? "bg-foreground" : index === hovered() ? "bg-muted-foreground" : "bg-faint");
	const cardTop = () => {
		const middle = top() + ((hovered() ?? 0) + 0.5) * pitch() - shift();
		return Math.max(0, Math.min(height() - cardHeight(), middle - cardHeight() / 2));
	};
	return (
		<View class="flex-1" style={{ pointerEvents: "box-none" }} onLayout={({ bounds }) => height.set(bounds.size.height)}>
			<View
				class={`absolute right-0 left-0 overflow-hidden ${transition.fade} ${props.awake || hovered() !== null ? "opacity-100" : "opacity-50"}`}
				style={{ top: top(), height: shown() }}
				role="group"
				accessibilityLabel={props.label}
				testID={props.testID}
				onMouseMove={(e) => {
					inside = true;
					if (!held) pointed.set(at(e.position.y));
				}}
				onMouseLeave={() => {
					inside = false;
					if (!held) pointed.set(null);
				}}
				// A drag follows the pointer off the rail too, as a scroll bar's does.
				onTouchMove={(e) => {
					if (!held) return;
					const index = Math.min(count() - 1, Math.max(0, held.index + Math.round((e.pageY - held.y) / pitch())));
					if (index === held.last) return;
					held.last = index;
					dragged = true;
					pointed.set(index);
					props.onSelect(index, true);
				}}
				onTouchEnd={release}
				onTouchCancel={release}
				onWheel={(e) => props.onWheel(e.deltaMode === "lines" ? e.delta.y * LINE : e.delta.y)}
			>
				<View class="absolute right-0 left-0" style={{ top: -shift() }}>
					<Each of={props.ticks} key={(t) => t.key}>
						{(tick, index) => (
							// Not a stop of the Tab key: a long page would be a hundred of them.
							<View
								role="button"
								focusable={false}
								accessibilityLabel={tick().label}
								accessibilityState={{ selected: index() === props.current }}
								onTouchStart={(e) => {
									dragged = false;
									held = { index: index(), last: index(), y: e.pageY };
								}}
								onPress={() => {
									if (!dragged) props.onSelect(index(), false);
									dragged = false;
								}}
								class="justify-center pl-1.5"
								style={{ height: pitch() }}
							>
								<View
									class={`h-[1.5px] w-[26px] rounded-full ${color(index())} transition ease-out motion-reduce:transition-none`}
									style={{ transformOrigin: "left", transform: [{ scaleX: length(index()) }], transitionDuration: duration.instant }}
								/>
							</View>
						)}
					</Each>
				</View>
			</View>
			<If when={hovered() !== null}>
				{/* One card that stays while the pointer moves along the ticks; it takes no pointer of its own. */}
				<PreviewCard top={cardTop()} onHeight={cardHeight.set} testID={props.testID ? `${props.testID}-card` : undefined}>
					<Text class="truncate text-[14px] font-medium text-popover-foreground">{props.ticks[hovered() ?? 0]?.label ?? ""}</Text>
					<If when={props.detail(hovered() ?? 0)}>
						<Text class="text-[13px] leading-[1.45] text-muted-foreground line-clamp-3">{props.detail(hovered() ?? 0)}</Text>
					</If>
				</PreviewCard>
			</If>
		</View>
	);
}

/** The card beside the ticks: it fades in once, then only moves. */
function PreviewCard(props: { top: number; onHeight: (height: number) => void; testID?: string; children: JSX.Element }) {
	const motion = createMotion({ enter: { keyframes: { opacity: [0, 1] }, duration: duration.instant, easing: ease.enter } });
	return (
		<View
			class="absolute left-full w-[340px] gap-1 rounded-(--radius-card) border border-popover-border bg-popover px-3.5 py-3 shadow-lg shadow-shadow"
			style={[motion.style, { top: props.top, borderCurve: "continuous", pointerEvents: "none" }]}
			accessibilityElementsHidden
			onLayout={({ bounds }) => props.onHeight(bounds.size.height)}
			testID={props.testID}
		>
			{props.children}
		</View>
	);
}
