// Values set in place: `Stepper`, `Slider` and `DateField`; and `ActionMenu`, the commands of an object behind one button.

import { type JSX, signal, Text, View } from "nsh";
import { type CalendarEntry, DatePicker, Slider as BaseSlider } from "nsh/base";
import { t } from "nsh/i18n";
import { formatLocale } from "../language";
import { IconButton } from "./Button";
import { haptics } from "./haptics";
import { Icon, type IconName } from "./Icon";
import { ContextMenu, Menu, MenuItem, MenuSeparator, popupMaterial, popupSurface, SystemMenu } from "./Menu";
import { popupMotion, transition } from "./motion";
import { pointer } from "./size";

const labelText = pointer ? "text-[13px]" : "text-base";

/** A number with a button to either side of it. */
export function Stepper(props: { label: string; value: number; step?: number; min?: number; max?: number; onChange: (value: number) => void; testID?: string }) {
	const step = () => props.step ?? 1;
	const set = (value: number) => {
		haptics.selection();
		// Steps of 0.1 add up to 0.30000000000000004 otherwise.
		props.onChange(Math.round(value * 1e6) / 1e6);
	};
	return (
		<View class={`flex-row items-center gap-1 ${pointer ? "min-h-8" : "min-h-11"}`} testID={props.testID}>
			<Text class={`flex-1 ${labelText} text-foreground`}>{props.label}</Text>
			<IconButton icon="minus" label={t("control.less", { name: props.label })} variant="secondary" shape="round" size="sm" tooltip={false} disabled={props.min !== undefined && props.value <= props.min} onPress={() => set(props.value - step())} />
			<Text class={`min-w-10 text-center ${labelText} font-medium tabular-nums text-foreground`}>{String(props.value)}</Text>
			<IconButton icon="plus" label={t("control.more", { name: props.label })} variant="secondary" shape="round" size="sm" tooltip={false} disabled={props.max !== undefined && props.value >= props.max} onPress={() => set(props.value + step())} />
		</View>
	);
}

/** A value along a track. The number follows the thumb; the value goes out when it is let go. */
export function Slider(props: { label: string; value: number; min?: number; max?: number; step?: number; onChange: (value: number) => void; testID?: string }) {
	const dragged = signal<number | null>(null);
	const shown = () => dragged() ?? props.value;
	return (
		<View class="gap-1">
			<View class="flex-row items-baseline justify-between gap-3">
				<Text class={`flex-1 ${labelText} text-foreground`}>{props.label}</Text>
				<Text class={`${labelText} tabular-nums text-muted-foreground`}>{String(shown())}</Text>
			</View>
			<BaseSlider
				value={shown()}
				min={props.min ?? 0}
				max={props.max ?? 100}
				step={props.step ?? 1}
				onChange={({ value }) => dragged.set(Number(value))}
				onChangeEnd={({ value }) => {
					props.onChange(Number(value));
					dragged.set(null);
				}}
				accessibilityLabel={props.label}
				testID={props.testID}
				trackClass={`justify-center ${pointer ? "h-6" : "h-11"}`}
				indicatorClass="h-1.5 rounded-full bg-fill"
				rangeClass="rounded-full bg-primary"
				thumbClass={`rounded-full bg-switch-thumb shadow-sm shadow-shadow ${pointer ? "size-4" : "size-6"} focus-visible:outline-2 focus-visible:outline-ring`}
			/>
		</View>
	);
}

/** What a calendar shows for each of its items: months and weekdays by name, today in the accent, the days of the months
 * around it muted. */
function CalendarItem(props: { entry: CalendarEntry }) {
	const { kind, value, today, outside } = props.entry;
	if (kind === "previous" || kind === "next") return <Icon name={kind === "previous" ? "chevron-left" : "chevron-right"} size={pointer ? 14 : 18} tone="primary" />;
	const named = (date: Date, how: Intl.DateTimeFormatOptions) => date.toLocaleDateString(formatLocale(), { ...how, timeZone: "UTC" });
	const words = () =>
		kind === "weekday"
			? named(new Date(Date.UTC(2023, 0, 1 + value)), { weekday: "short" }) // 1 January 2023 was a Sunday.
			: kind === "month" || kind === "monthToggle"
				? named(new Date(Date.UTC(2023, value - 1, 1)), { month: kind === "month" ? "short" : "long" })
				: String(value);
	const look =
		kind === "weekday"
			? `${pointer ? "text-[11px]" : "text-xs"} text-muted-foreground`
			: `${pointer ? "text-[13px]" : "text-base"} ${kind === "monthToggle" || kind === "yearToggle" ? "font-semibold text-foreground" : today ? "font-semibold text-primary" : outside ? "text-faint" : "text-foreground"} group-selected:text-primary-foreground`;
	return <Text class={`tabular-nums ${look}`}>{words()}</Text>;
}

/** A day, chosen from a calendar that grows out of the field, on phones too, as iOS's own does. Its value is an ISO date. */
export function DateField(props: { label: string; value: string | null; onChange: (value: string | null) => void; testID?: string }) {
	const words = () => (props.value ? new Date(`${props.value}T00:00:00Z`).toLocaleDateString(formatLocale(), { weekday: "short", year: "numeric", month: "short", day: "numeric", timeZone: "UTC" }) : t("control.chooseDate"));
	return (
		<View class={`flex-row items-center gap-3 ${pointer ? "min-h-8" : "min-h-11"}`}>
			<Text class={`flex-1 ${labelText} text-foreground`}>{props.label}</Text>
			<DatePicker
				value={props.value}
				onChange={({ value }) => {
					haptics.selection();
					props.onChange(typeof value === "string" ? value.slice(0, 10) : null);
				}}
				presentation="popover"
				align="end"
				offset={6}
				margin={12}
				accessibilityLabel={`${props.label}: ${words()}`}
				testID={props.testID}
				popupClass={`${popupSurface} p-3`}
				popupStyle={popupMaterial}
				popupStartingClass={popupMotion.starting}
				popupEndingClass={popupMotion.ending}
				headerClass="flex-row items-center justify-between pb-2 text-foreground"
				monthClass="gap-1"
				rowClass="flex-row justify-between"
				renderItem={(entry) => <CalendarItem entry={entry} />}
				itemClass={`group items-center justify-center rounded-full px-1 ${pointer ? "h-8 min-w-8" : "h-11 min-w-11"} ${transition.wash} hover:bg-hover focus-visible:outline-2 focus-visible:outline-ring selected:bg-primary selected:text-primary-foreground disabled:opacity-40`}
				trigger={
					<View class={`flex-row items-center gap-1.5 rounded-(--radius) bg-well ${pointer ? "min-h-7 px-2.5" : "min-h-9 px-3"} ${transition.wash} hover:bg-well-hover active:bg-well-active focus-visible:outline-2 focus-visible:outline-ring`}>
						<Icon name="calendar" size={14} tone="muted" />
						<Text class={`${labelText} ${props.value ? "text-foreground" : "text-muted-foreground"}`}>{words()}</Text>
					</View>
				}
			/>
		</View>
	);
}

export interface Action {
	id: string;
	label: string;
	icon?: IconName;
	/** Its icon in the system's menu on iOS, an SF Symbol's name. */
	symbol?: string;
	checked?: boolean;
	destructive?: boolean;
	disabled?: boolean;
	/** Starts a new group of the menu. */
	separated?: boolean;
	onSelect: () => void;
}

/** Actions as the system's menu takes them: a section for each group. */
function sections(actions: Action[]) {
	const groups: Action[][] = [[]];
	for (const action of actions) {
		if (action.separated && groups[groups.length - 1]!.length > 0) groups.push([]);
		groups[groups.length - 1]!.push(action);
	}
	return groups.map((group, i) => ({ id: `group${i}`, label: "", inline: true, items: group.map((a) => ({ id: a.id, label: a.label, icon: a.symbol, checked: a.checked, destructive: a.destructive, disabled: a.disabled })) }));
}

/** Actions as the items of the desktops' popup. */
function ActionItems(props: { actions: Action[] }) {
	return (
		<Each of={props.actions} key={(a) => a.id}>
			{(action, i) => (
				<>
					<If when={action().separated && i() > 0}>
						<MenuSeparator />
					</If>
					<MenuItem label={action().label} icon={action().icon} checked={action().checked} destructive={action().destructive} disabled={action().disabled} onSelect={() => action().onSelect()} testID={`menu-${action().id}`} />
				</>
			)}
		</Each>
	);
}

/** The commands of the object `children` draws, for a held finger or a right click: the system's menu on phones, with
 * the object lifted over the screen, and a popup at the pointer on the desktops. */
export function ObjectMenu(props: { actions: Action[]; children: JSX.Element; class?: string }) {
	return (
		<ContextMenu trigger={props.children} class={props.class} items={sections(props.actions)} onSelect={(id) => props.actions.find((a) => a.id === id)?.onSelect()}>
			<ActionItems actions={props.actions} />
		</ContextMenu>
	);
}

/** The commands of an object behind one button: the system's own menu on phones, a popup under the button with a
 * pointer. `trigger` replaces the "…" button (desktops only). */
export function ActionMenu(props: { label: string; actions: Action[]; icon?: IconName; trigger?: JSX.Element; size?: "sm" | "md"; /** Over the system's menu on phones. */ title?: string; testID?: string; class?: string }) {
	if (!pointer) {
		return (
			<SystemMenu
				label={props.label}
				title={props.title}
				icon={props.icon ?? "ellipsis"}
				items={sections(props.actions)}
				onSelect={(id) => props.actions.find((a) => a.id === id)?.onSelect()}
				testID={props.testID}
				class={props.class}
			/>
		);
	}
	return (
		<Menu trigger={props.trigger ?? <IconButton icon={props.icon ?? "ellipsis"} label={props.label} size={props.size ?? "sm"} tone="muted" hasPopup testID={props.testID} class={props.class} />}>
			<ActionItems actions={props.actions} />
		</Menu>
	);
}
