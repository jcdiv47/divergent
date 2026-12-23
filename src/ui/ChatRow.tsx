// A row of the list of bots (docs/DESIGN.md "The list of bots"): who it is, the last thing said there on one line, when,
// and a dot while it is unread. `compact` is the sidebar's, which has no room for the time; otherwise it is the drawer's.

import { Text, View } from "nsh";
import { BotAvatar, type Look } from "./BotAvatar";
import { Icon, type IconName } from "./Icon";
import { transition } from "./motion";
import { pointer } from "./size";

export function ChatRow(props: {
	title: string;
	avatar?: { name: string; look: Look };
	/** In the avatar's place, for a room. */
	icon?: IconName;
	line: string;
	/** The line says what it is doing now, not what was said. */
	active?: boolean;
	time?: string;
	unread?: boolean;
	pinned?: boolean;
	selected?: boolean;
	compact?: boolean;
	/** All of the row in words, for screen readers. */
	label: string;
	onPress: () => void;
	testID?: string;
}) {
	const slot = props.compact ? (pointer ? 32 : 36) : 48;
	const text = props.compact && pointer ? { title: "text-[13px]", line: "text-xs" } : props.compact ? { title: "text-base", line: "text-[13px]" } : { title: "text-[17px]", line: "text-[15px]" };
	return (
		<View
			role="button"
			accessibilityLabel={props.label}
			accessibilityState={{ selected: props.selected === true }}
			onPress={props.onPress}
			testID={props.testID}
			class={`flex-row items-center focus-visible:outline-2 focus-visible:outline-ring ${transition.wash} ${props.compact ? `gap-2.5 rounded-(--radius-sm) px-2.5 ${pointer ? "py-1.5" : "min-h-11 py-2"}` : "gap-3 rounded-(--radius-md) px-2.5 py-2"} ${props.selected ? (props.compact ? "bg-sidebar-selected" : "bg-primary-wash") : "hover:bg-hover active:bg-pressed"}`}
		>
			<If when={props.avatar} else={<View accessibilityElementsHidden class="shrink-0 items-center justify-center rounded-full bg-fill" style={{ width: slot, height: slot }}><Icon name={props.icon ?? "users"} size={Math.round(slot * 0.46)} tone="muted" /></View>}>
				<BotAvatar {...props.avatar!} size={props.compact ? "md" : "lg"} />
			</If>
			<View class={`min-w-0 flex-1 ${props.compact ? "" : "gap-0.5"}`}>
				<View class="flex-row items-center gap-1.5">
					<Text class={`shrink truncate ${text.title} font-semibold text-foreground`}>{props.title}</Text>
					<If when={props.pinned}>
						<Icon name="pin" size={props.compact ? 11 : 13} tone="faint" />
					</If>
					<View class="flex-1" />
					<If when={props.time}>
						<Text class="text-[13px] tabular-nums text-muted-foreground">{props.time}</Text>
					</If>
				</View>
				<View class="flex-row items-center gap-2">
					<Text class={`flex-1 truncate ${text.line} ${props.active ? "font-medium text-primary" : props.unread ? "text-foreground" : "text-muted-foreground"}`}>{props.line}</Text>
					{/* Its lane is always there, so the lines of all rows end alike. */}
					<View class={`${props.compact ? "size-2" : "size-2.5"} rounded-full ${props.unread ? "bg-primary" : ""}`} />
				</View>
			</View>
		</View>
	);
}
