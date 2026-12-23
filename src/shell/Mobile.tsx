// The phone (and compact iPad) shell: the Thread, or the page chosen in Places that stands in its place, with Places in a
// drawer to the left that a swipe to the right (or the header's button) uncovers. Every page opened from another is pushed
// with the system's transition, and a swipe to the right goes back to it (docs/DESIGN.md "Navigation and Settings").

import { cleanup, safeArea, Scroll, Text, View } from "nsh";
import { NavPage, NavStack } from "nsh/base";
import { t } from "nsh/i18n";
import { appState, currentBotRecord, currentBotTitle, liveState } from "../agent";
import { BotTitleMenu } from "../components/BotMenu";
import { PlacesButton, placesItem, runningTasks } from "../components/PlacesButton";
import { besidePlaces, choose, isChosen, openPlace, pagesAtOnce, phoneNav, placesOpen, push, type Route } from "../nav";
import { Board } from "../screens/Board";
import { ArtifactPage, NoteEditor, Notes, Routines, SearchPage, TaskDetail, Tasks } from "../screens/places";
import { SettingsContent, SettingsIndex } from "../screens/Settings";
import { McpEditor } from "../screens/McpServers";
import { SshEditor } from "../screens/SshHosts";
import { ModelTierPage } from "../screens/ModelTier";
import { RoomPage } from "../screens/Room";
import { MessagePage } from "../screens/Message";
import { ThreadView } from "../screens/Thread";
import { ChosenContext, topClearance } from "../components/Page";
import { Drawer, Icon, type IconName, IconButton, largeText, liquidGlass, Pressable, ScrollEdge } from "../ui";

function PlaceTile(props: { label: string; icon: IconName; detail: string; selected: boolean; /** Across the drawer. */ full?: boolean; onPress: () => void; testID?: string }) {
	return (
		<Pressable
			label={`${props.label}, ${props.detail}`}
			selected={props.selected}
			onPress={props.onPress}
			testID={props.testID}
			class={`gap-2 rounded-(--radius-xl) p-4 ${props.selected ? "bg-primary-wash" : "bg-card dark:bg-raised"} ${props.full || largeText() ? "w-full" : "min-w-[45%] flex-1"}`}
		>
			<Icon name={props.icon} size={22} tone="primary" />
			<View class="gap-0.5">
				<Text class="text-base font-semibold text-foreground">{props.label}</Text>
				<Text class="text-[13px] text-muted-foreground">{props.detail}</Text>
			</View>
		</Pressable>
	);
}

/** What the drawer holds: Search and Settings, then the Thread and the four places with their live state, the one that
 * shows beside the drawer selected. */
function Places() {
	const s = () => appState();
	const running = runningTasks;
	const shows = () => phoneNav.routes().at(-1)?.name;
	const activity = () => (s()?.approvals.length || s()?.decisions.length ? t("bots.activity.waiting") : liveState().busy ? t("bots.activity.working") : undefined);
	const pinned = () => (s()?.artifacts ?? []).filter((a) => a.pin && a.status === "active").length;
	const routines = () => (s()?.routines ?? []).filter((r) => r.status === "enabled").length;
	return (
		<View class="flex-1">
			<Scroll class="flex-1" contentClass="gap-3 px-4" contentStyle={{ paddingTop: safeArea().top + 8, paddingBottom: Math.max(safeArea().bottom, 20) }} testID="places">
				<View class="flex-row gap-3">
					<Pressable label={t("place.search")} onPress={() => openPlace("search")} class="h-11 flex-1 flex-row items-center gap-2 rounded-full bg-fill px-4 dark:bg-raised" testID="places-search">
						<Icon name="search" size={17} tone="muted" />
						<Text class="text-base text-muted-foreground">{t("place.search")}</Text>
					</Pressable>
					<IconButton icon="settings" label={t("settings.title")} variant="secondary" shape="round" selected={shows() === "settings"} onPress={() => choose({ name: "settings" })} testID="places-settings" />
				</View>
				<PlaceTile full label={t("place.thread")} icon="message-circle" detail={[currentBotTitle(), activity()].filter(Boolean).join(" · ")} selected={shows() === "thread"} onPress={() => openPlace("thread")} testID="place-thread" />
				<View class="flex-row flex-wrap gap-3">
					<PlaceTile label={t("place.board")} icon="layout-grid" detail={t("places.pinned", { count: pinned() })} selected={shows() === "board"} onPress={() => openPlace("board")} testID="place-board" />
					<PlaceTile label={t("place.tasks")} icon="send" detail={running() > 0 ? t("places.running", { count: running() }) : t("places.noneRunning")} selected={shows() === "tasks"} onPress={() => openPlace("tasks")} testID="place-tasks" />
					<PlaceTile label={t("place.routines")} icon="alarm-clock" detail={t("places.routinesOn", { count: routines() })} selected={shows() === "routines"} onPress={() => openPlace("routines")} testID="place-routines" />
					<PlaceTile label={t("place.notes")} icon="notebook" detail={t("places.notesDetail")} selected={shows() === "notes"} onPress={() => openPlace("notes")} testID="place-notes" />
				</View>
			</Scroll>
			{/* What scrolls under the status bar dissolves into the drawer. */}
			<ScrollEdge height={safeArea().top} fade={12} ground="drawer" visible />
		</View>
	);
}

function ThreadPage() {
	return (
		<NavPage
			title={currentBotRecord()?.name ?? "Jarvis"}
			headerTitle={<BotTitleMenu onManage={() => push({ name: "settings-page", page: "bots" })} />}
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
			ios={{
				headerLeftItems: [placesItem()],
				headerRightItems: [{ key: "search", symbol: "magnifyingglass", label: t("place.search"), onPress: () => push({ name: "search" }) }],
			}}
			headerLeft={<PlacesButton />}
			headerRight={<IconButton icon="search" label={t("place.search")} onPress={() => push({ name: "search" })} testID="open-search" />}
			testID="thread-page"
		>
			<View class="flex-1 bg-background">
				<ThreadView topInset={topClearance()} />
			</View>
		</NavPage>
	);
}

function page(route: Route) {
	switch (route.name) {
		case "thread":
			return <ThreadPage />;
		case "search":
			return <SearchPage />;
		case "message":
			return <MessagePage citation={route.citation} match={route.match} />;
		case "board":
			return <Board />;
		case "artifact":
			return <ArtifactPage id={route.id} />;
		case "tasks":
			return <Tasks />;
		case "task":
			return <TaskDetail id={route.id} />;
		case "routines":
			return <Routines />;
		case "notes":
			return <Notes />;
		case "note":
			return <NoteEditor id={route.id} />;
		case "settings":
			return <SettingsIndex open={(p) => push({ name: "settings-page", page: p })} />;
		case "settings-page":
			return <SettingsContent page={route.page} />;
		case "room":
			return <RoomPage id={route.id} />;
		case "mcp-server":
			return <McpEditor id={route.id} kind={route.kind} />;
		case "ssh-host":
			return <SshEditor id={route.id} />;
		case "model-tier":
			return <ModelTierPage tier={route.tier} />;
	}
}

export function MobileShell() {
	// An iPad's window that grew into the sidebar layout leaves no drawer open behind it.
	cleanup(() => {
		placesOpen.set(false);
		pagesAtOnce.set(false);
	});
	return (
		<Drawer
			open={placesOpen()}
			onOpenChange={placesOpen.set}
			// On a page opened from another a swipe to the right goes back there instead.
			swipe={besidePlaces()}
			// The page it uncovered came at once; the next one moves as usual.
			onClosed={() => setTimeout(() => pagesAtOnce.set(false), 50)}
			label={t("places.title")}
			drawer={() => <Places />}
			testID="places-drawer"
		>
			<NavStack state={phoneNav} class="flex-1">
				{(route) => <ChosenContext.Provider value={isChosen(route)}>{page(route)}</ChosenContext.Provider>}
			</NavStack>
		</Drawer>
	);
}

export { liveState };
