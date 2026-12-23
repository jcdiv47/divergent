// What leads away from the Thread and the pages chosen in Places, at the leading end of the phone's header: Places (the
// bots, the rooms and the places), and
// on a chosen page the Thread beside it (docs/DESIGN.md "Navigation and Settings").

import { View } from "nsh";
import { t } from "nsh/i18n";
import type { HeaderItem } from "nsh/types";
import { appState, deviceState, hubState } from "../agent";
import { plural } from "../language";
import { openPlace, placesOpen } from "../nav";
import { IconButton } from "../ui";

export const runningTasks = () => (appState()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;

/** The bots with something you haven't seen, this device's and a paired Mac's. The one whose Thread shows never has. */
const newBots = () => [deviceState(), hubState()].flatMap((s) => s?.bots ?? []).filter((b) => b.unread).length;
const placesLabel = () => (newBots() > 0 ? t(`places.titleNew.${plural(newBots())}`, { count: newBots() }) : t("places.title"));

/** The iOS bar's own button for Places, with a badge that counts the bots with something new. */
export function placesItem(): HeaderItem {
	const count = newBots();
	return {
		key: "places",
		symbol: count > 0 ? "square.grid.2x2.fill" : "square.grid.2x2",
		badge: count > 0 ? String(count) : undefined,
		label: placesLabel(),
		onPress: () => placesOpen.set(true),
	};
}

export const PlacesButton = () => <IconButton icon="layout-grid" label={placesLabel()} onPress={() => placesOpen.set(true)} testID="open-places" />;

export const homeItems = (): HeaderItem[] => [placesItem(), { key: "thread", symbol: "bubble.left", label: t("place.thread"), onPress: () => openPlace("thread") }];

export function HomeButtons() {
	return (
		<View class="flex-row gap-1">
			<PlacesButton />
			<IconButton icon="message-circle" label={t("place.thread")} onPress={() => openPlace("thread")} testID="open-thread" />
		</View>
	);
}
