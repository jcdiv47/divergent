// The phone (and compact iPad) shell: the Thread at the root of the stack, Places in a drawer a swipe to the right (or
// the header's button) uncovers, every page pushed with the system's transition (docs/DESIGN.md "Navigation and Settings").

import { cleanup, safeArea, Scroll, Text, View } from "nsh";
import { NavPage, NavStack } from "nsh/base";
import { t } from "nsh/i18n";
import { appState, currentBotRecord, liveState } from "../agent";
import { BotTitleMenu } from "../components/BotMenu";
import { ArtifactBody } from "../components/ArtifactView";
import { openPlace, pagesAtOnce, phoneNav, placesOpen, push, type Route } from "../nav";
import { artifactIcon, ArtifactPage, Board, NoteEditor, Notes, Routines, SearchPage, TaskDetail, Tasks } from "../screens/places";
import { SettingsContent, SettingsIndex } from "../screens/Settings";
import { McpEditor } from "../screens/McpServers";
import { SshEditor } from "../screens/SshHosts";
import { ModelTierPage } from "../screens/ModelTier";
import { RoomPage } from "../screens/Room";
import { MessagePage } from "../screens/Message";
import { ThreadView } from "../screens/Thread";
import { topClearance } from "../components/Page";
import { Drawer, Icon, type IconName, IconButton, liquidGlass, Pressable, ScrollEdge } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

function PlaceTile(props: { label: string; icon: IconName; detail: string; onPress: () => void; testID?: string }) {
	return (
		<Pressable label={`${props.label}, ${props.detail}`} onPress={props.onPress} testID={props.testID} class="min-w-[45%] flex-1 gap-2 rounded-(--radius-xl) bg-card p-4 dark:bg-raised">
			<Icon name={props.icon} size={22} tone="primary" />
			<View class="gap-0.5">
				<Text class="text-base font-semibold text-foreground">{props.label}</Text>
				<Text class="text-[13px] text-muted-foreground">{props.detail}</Text>
			</View>
		</Pressable>
	);
}

/** What the drawer holds: Search and Settings, the four places with their live state, then the pinned pages. */
function Places() {
	const s = () => appState();
	const running = () => (s()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
	const pinned = () => (s()?.artifacts ?? []).filter((a) => a.pin && a.status === "active").sort((a, b) => a.pin!.order - b.pin!.order).slice(0, 8);
	const routines = () => (s()?.routines ?? []).filter((r) => r.status === "enabled").length;
	return (
		<View class="flex-1">
			<Scroll class="flex-1" contentClass="gap-3 px-4" contentStyle={{ paddingTop: safeArea().top + 8, paddingBottom: Math.max(safeArea().bottom, 20) }} testID="places">
				<View class="flex-row gap-3">
					<Pressable label={t("place.search")} onPress={() => openPlace("search")} class="h-11 flex-1 flex-row items-center gap-2 rounded-full bg-fill px-4 dark:bg-raised" testID="places-search">
						<Icon name="search" size={17} tone="muted" />
						<Text class="text-base text-muted-foreground">{t("place.search")}</Text>
					</Pressable>
					<IconButton icon="settings" label={t("settings.title")} variant="secondary" shape="round" onPress={() => push({ name: "settings" })} testID="places-settings" />
				</View>
				<View class="flex-row flex-wrap gap-3">
					<PlaceTile label={t("place.board")} icon="layout-grid" detail={t("places.pinned", { count: pinned().length })} onPress={() => openPlace("board")} testID="place-board" />
					<PlaceTile label={t("place.tasks")} icon="send" detail={running() > 0 ? t("places.running", { count: running() }) : t("places.noneRunning")} onPress={() => openPlace("tasks")} testID="place-tasks" />
					<PlaceTile label={t("place.routines")} icon="alarm-clock" detail={t("places.routinesOn", { count: routines() })} onPress={() => openPlace("routines")} testID="place-routines" />
					<PlaceTile label={t("place.notes")} icon="notebook" detail={t("places.notesDetail")} onPress={() => openPlace("notes")} testID="place-notes" />
				</View>
				<Each of={pinned()} key={(a) => a.id}>
					{(a) => (
						<View class="gap-2.5 rounded-(--radius-xl) bg-card p-3.5 dark:bg-raised" style={continuous}>
							<Pressable label={t("artifact.open", { title: a().title })} onPress={() => openPlace(`artifact:${a().id}`)} class="gap-0.5">
								<View class="flex-row items-center gap-2">
									<Icon name={artifactIcon(a().icon)} size={17} tone="primary" />
									<Text class="flex-1 truncate text-base font-semibold text-foreground">{a().title}</Text>
								</View>
								<Text class="text-[13px] text-muted-foreground">{a().summary}</Text>
							</Pressable>
							<ArtifactBody artifact={a()} view="card" compact />
						</View>
					)}
				</Each>
			</Scroll>
			{/* What scrolls under the status bar dissolves into the drawer. */}
			<ScrollEdge height={safeArea().top} fade={12} ground="drawer" visible />
		</View>
	);
}

function ThreadPage() {
	const running = () => (appState()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
	return (
		<NavPage
			title={currentBotRecord()?.name ?? "Jarvis"}
			headerTitle={<BotTitleMenu onManage={() => push({ name: "settings-page", page: "bots" })} />}
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
			ios={{
				headerLeftItems: [{ key: "places", symbol: running() > 0 ? "square.grid.2x2.fill" : "square.grid.2x2", badge: running() > 0 ? String(running()) : undefined, label: running() > 0 ? t("places.titleRunning", { count: running() }) : t("places.title"), onPress: () => placesOpen.set(true) }],
				headerRightItems: [{ key: "search", symbol: "magnifyingglass", label: t("place.search"), onPress: () => openPlace("search") }],
			}}
			headerLeft={<IconButton icon="layout-grid" label={t("places.title")} onPress={() => placesOpen.set(true)} testID="open-places" />}
			headerRight={<IconButton icon="search" label={t("place.search")} onPress={() => openPlace("search")} testID="open-search" />}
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
			// Above the Thread a swipe to the right goes back instead.
			swipe={phoneNav.routes().length === 1}
			// The page it uncovered came at once; the next one moves as usual.
			onClosed={() => setTimeout(() => pagesAtOnce.set(false), 50)}
			label={t("places.title")}
			drawer={() => <Places />}
			testID="places-drawer"
		>
			<NavStack state={phoneNav} class="flex-1">
				{(route) => page(route)}
			</NavStack>
		</Drawer>
	);
}

export { liveState };
