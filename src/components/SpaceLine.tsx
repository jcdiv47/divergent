// One line under the Thread's header and on top of each place while the space can't be reached: how old what shows is, or
// why nothing newer comes (docs/DESIGN.md "Connection"). It says nothing while all is well, and for the first two seconds
// of connecting, since this device's copy is there already.

import { cleanup, effect, linkedSignal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { awayTitle, readAt, space, spaceStatus, spaceView } from "../agent";
import { clock, dayAndTime } from "../format";
import { Button } from "nsh-ui";
import { Arrive, Icon, pointer } from "../ui";
import { UpdateButton } from "./UpdateButton";

const LATE = 2000;

/** `reads`: what the page asks the space for, whose copy can be older than the rest. */
export function SpaceLine(props: { reads?: string; class?: string }) {
	const reach = () => spaceStatus().reach;
	const waiting = () => reach() === "connecting" || reach() === "unlocking";
	const late = linkedSignal(() => (reach(), false));
	effect(() => {
		if (!waiting()) return;
		const timer = setTimeout(() => late.set(true), LATE);
		cleanup(() => clearTimeout(timer));
	});
	const locked = () => reach() === "locked" || reach() === "no-key";
	/** In milliseconds; the older of the two. */
	const updated = () => {
		const times = [spaceStatus().lastSeen, props.reads ? readAt()[props.reads] : undefined].filter((at) => typeof at === "number");
		return times.length > 0 ? Math.min(...times) * 1000 : undefined;
	};
	const text = () => {
		if (reach() === "connected") return "";
		if (waiting()) return late() ? (reach() === "unlocking" ? t("space.unlocking") : t("common.connecting")) : "";
		if (reach() !== "unreachable") return awayTitle();
		const at = updated();
		return at ? t("space.offline", { time: new Date(at).toDateString() === new Date().toDateString() ? clock(at) : dayAndTime(at) }) : awayTitle();
	};
	return (
		// Without anything to show yet, the page says why instead (`SpaceAway`).
		<If when={spaceStatus().member && spaceView() !== null && text()}>
			{(line) => (
				<Arrive from={0} class={props.class}>
					<View class="min-h-7 flex-row items-center justify-center gap-1.5" testID="space-line">
						<Icon name={locked() ? "lock" : "history"} size={pointer ? 12 : 14} tone="muted" />
						<Text class={`${pointer ? "text-xs" : "text-[13px]"} shrink text-muted-foreground`}>{line()}</Text>
						<If when={locked()}>
							<Button variant="ghost" size="sm" onPress={() => void space.unlock()} testID="space-line-unlock">{t("space.unlock")}</Button>
						</If>
						<UpdateButton quiet />
					</View>
				</Arrive>
			)}
		</If>
	);
}
