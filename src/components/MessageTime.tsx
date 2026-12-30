// The day and time under a message (docs/DESIGN.md "Times in the Thread"), in a Thread and in a room.

import { cleanup, signal, Text } from "nsh";
import { dayAndTime } from "../format";
import { pointer } from "../ui";

/** Today, as the screen last looked: "Today" beside a message turns to "Yesterday" while the app stays open. */
const today = signal(new Date().toDateString());

/** Keeps the days in a screen's times right for as long as the screen is there. */
export function followDays() {
	today.set(new Date().toDateString());
	const days = setInterval(() => today.set(new Date().toDateString()), 60_000);
	cleanup(() => clearInterval(days));
}

/** Nothing for a message whose time isn't known. */
export function MessageTime(props: { at?: number; class?: string; testID?: string }) {
	/** Written anew when the day changes. */
	const words = (at: number) => {
		today();
		return dayAndTime(at);
	};
	return (
		<If when={props.at}>
			{(at) => <Text class={`${pointer ? "text-[11px]" : "text-xs"} tabular-nums text-muted-foreground ${props.class ?? ""}`} testID={props.testID}>{words(at())}</Text>}
		</If>
	);
}
