// What leads away from the Thread and the pages chosen in Places, at the leading end of the phone's header: Places, and
// on a chosen page the Thread beside it (docs/DESIGN.md "Navigation and Settings").

import { View } from "nsh";
import { t } from "nsh/i18n";
import type { HeaderItem } from "nsh/types";
import { appState } from "../agent";
import { openPlace, placesOpen } from "../nav";
import { IconButton } from "../ui";

export const runningTasks = () => (appState()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;

/** The iOS bar's own button for Places, with a badge that counts the running tasks. */
export function placesItem(): HeaderItem {
	const running = runningTasks();
	return {
		key: "places",
		symbol: running > 0 ? "square.grid.2x2.fill" : "square.grid.2x2",
		badge: running > 0 ? String(running) : undefined,
		label: running > 0 ? t("places.titleRunning", { count: running }) : t("places.title"),
		onPress: () => placesOpen.set(true),
	};
}

export const PlacesButton = () => <IconButton icon="layout-grid" label={t("places.title")} onPress={() => placesOpen.set(true)} testID="open-places" />;

export const homeItems = (): HeaderItem[] => [placesItem(), { key: "thread", symbol: "bubble.left", label: t("place.thread"), onPress: () => openPlace("thread") }];

export function HomeButtons() {
	return (
		<View class="flex-row gap-1">
			<PlacesButton />
			<IconButton icon="message-circle" label={t("place.thread")} onPress={() => openPlace("thread")} testID="open-thread" />
		</View>
	);
}
