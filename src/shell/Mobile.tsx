// The phone (and compact iPad) shell: the list of bots at the root of the stack, a bot's Thread above it with its places
// in a sheet from the header, and every page pushed with the system's transition (docs/DESIGN.md "Navigation and
// Settings").

import { safeArea, Scroll, Text, untracked, View } from "nsh";
import { NavPage, NavStack, Sheet } from "nsh/base";
import { t } from "nsh/i18n";
import { appState, currentBot, currentBotRecord, currentBotTitle, currentHub, currentHubReach, deviceState, liveState } from "../agent";
import { AddMenu, BotList } from "../components/BotList";
import { avatarOf } from "../components/look";
import { ArtifactBody } from "../components/ArtifactView";
import { openPlace, phoneNav, type Place, placesOpen, push, type Route } from "../nav";
import { artifactIcon, ArtifactPage, Board, NoteEditor, Notes, Routines, SearchPage, TaskDetail, Tasks } from "../screens/places";
import { SettingsContent, SettingsIndex } from "../screens/Settings";
import { McpEditor } from "../screens/McpServers";
import { SshEditor } from "../screens/SshHosts";
import { ModelTierPage } from "../screens/ModelTier";
import { aboutBot, BotPage, BotSheet, newBot, newRoom, RoomSheet } from "../screens/Bots";
import { RoomPage } from "../screens/Room";
import { MessagePage } from "../screens/Message";
import { ThreadView } from "../screens/Thread";
import { topClearance } from "../components/Page";
import { Icon, type IconName, IconButton, liquidGlass, TitleButton } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

function go(p: Place) {
	placesOpen.set(false);
	setTimeout(() => openPlace(p), 250);
}

function PlaceTile(props: { label: string; icon: IconName; detail: string; onPress: () => void; testID?: string }) {
	return (
		<View role="button" accessibilityLabel={`${props.label}, ${props.detail}`} onPress={props.onPress} testID={props.testID} class="min-w-[45%] flex-1 gap-2 rounded-(--radius-xl) bg-card dark:bg-raised p-4 active:opacity-80" style={continuous}>
			<Icon name={props.icon} size={22} tone="primary" />
			<View class="gap-0.5">
				<Text class="text-base font-semibold text-foreground">{props.label}</Text>
				<Text class="text-[13px] text-muted-foreground">{props.detail}</Text>
			</View>
		</View>
	);
}

function PlacesSheet() {
	const s = () => appState();
	const running = () => (s()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
	const pinned = () => (s()?.artifacts ?? []).filter((a) => a.pin && a.status === "active").sort((a, b) => a.pin!.order - b.pin!.order).slice(0, 8);
	const routines = () => (s()?.routines ?? []).filter((r) => r.status === "enabled").length;
	return (
		<Sheet
			open={placesOpen()}
			onOpenChange={({ open }) => placesOpen.set(open)}
			side="bottom"
			detents={pinned().length > 0 ? ["medium", "large"] : ["medium"]}
			grabber
			accessibilityLabel={t("places.title")}
			popupClass="rounded-t-(--radius-xl) bg-grouped dark:bg-card"
			backdropClass="bg-scrim"
		>
			<Scroll class="flex-1" contentClass="gap-4 px-4 pt-4" contentStyle={{ paddingBottom: Math.max(safeArea().bottom, 20) }}>
				<View role="button" accessibilityLabel={t("place.search")} onPress={() => go("search")} class="h-11 flex-row items-center gap-2 rounded-full bg-fill dark:bg-raised px-4" testID="places-search">
					<Icon name="search" size={17} tone="muted" />
					<Text class="text-base text-muted-foreground">{t("place.search")}</Text>
				</View>
				<View class="flex-row flex-wrap gap-3">
					<PlaceTile label={t("place.board")} icon="layout-grid" detail={t("places.pinned", { count: pinned().length })} onPress={() => go("board")} testID="place-board" />
					<PlaceTile label={t("place.tasks")} icon="send" detail={running() > 0 ? t("places.running", { count: running() }) : t("places.noneRunning")} onPress={() => go("tasks")} testID="place-tasks" />
					<PlaceTile label={t("place.routines")} icon="alarm-clock" detail={t("places.routinesOn", { count: routines() })} onPress={() => go("routines")} testID="place-routines" />
					<PlaceTile label={t("place.notes")} icon="notebook" detail={t("places.notesDetail")} onPress={() => go("notes")} testID="place-notes" />
				</View>
				<Each of={pinned()} key={(a) => a.id}>
					{(a) => (
						<View class="gap-2.5 rounded-(--radius-xl) bg-card dark:bg-raised p-4" style={continuous}>
							<View role="button" accessibilityLabel={t("artifact.open", { title: a().title })} onPress={() => go(`artifact:${a().id}`)} class="flex-row items-center gap-2">
								<Icon name={artifactIcon(a().icon)} size={17} tone="primary" />
								<Text class="flex-1 text-base font-semibold text-foreground">{a().title}</Text>
								<Text class="text-[13px] text-muted-foreground">{a().summary}</Text>
							</View>
							<ArtifactBody artifact={a()} view="card" compact />
						</View>
					)}
				</Each>
			</Scroll>
		</Sheet>
	);
}

/** The list of bots, the phone's first page: Settings, and New Bot or New Room. */
function HomePage() {
	const add = () => [
		{ label: t("bots.new"), symbol: "plus.bubble", onSelect: newBot },
		{ label: t("bots.newRoom"), symbol: "person.2.badge.plus", onSelect: newRoom },
	];
	return (
		<NavPage
			title={t("bots.title")}
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
			ios={{
				headerLeftItems: [{ key: "settings", symbol: "gearshape", label: t("settings.title"), onPress: () => push({ name: "settings" }) }],
				headerRightItems: [{ key: "add", systemItem: "add", label: t("bots.add"), menu: add() }],
			}}
			headerLeft={<IconButton icon="settings" label={t("settings.title")} onPress={() => push({ name: "settings" })} testID="open-settings" />}
			headerRight={<AddMenu />}
			testID="home"
		>
			{/* The ground is behind the scroll view, not its own: the header's edge would keep the old one when the appearance changes. */}
			<View class="flex-1 bg-background">
				<Scroll class="flex-1" contentStyle={{ paddingTop: topClearance() + 4, paddingBottom: Math.max(safeArea().bottom, 24) }}>
					<BotList />
				</Scroll>
			</View>
		</NavPage>
	);
}

function ThreadPage() {
	const running = () => (appState()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
	const places = () => (running() > 0 ? t("places.titleRunning", { count: running() }) : t("places.title"));
	const name = () => currentBotTitle();
	return (
		<NavPage
			title={name()}
			headerTitle={<TitleButton title={name()} avatar={avatarOf(currentBotRecord() ?? { id: currentBot(), name: name() })} label={t("bots.about", { bot: name() })} onPress={() => aboutBot(currentBot(), currentHub())} testID="about-bot" />}
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
			ios={{
				headerRightItems: [
					{ key: "places", symbol: running() > 0 ? "square.grid.2x2.fill" : "square.grid.2x2", label: places(), onPress: () => placesOpen.set(true) },
					{ key: "search", symbol: "magnifyingglass", label: t("place.search"), onPress: () => openPlace("search") },
				],
			}}
			headerRight={
				<View class="flex-row">
					<IconButton icon="search" label={t("place.search")} onPress={() => openPlace("search")} testID="open-search" />
					<IconButton icon="layout-grid" label={places()} onPress={() => placesOpen.set(true)} testID="open-places" />
				</View>
			}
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
		case "home":
			return <HomePage />;
		case "thread":
			return <ThreadPage />;
		case "search":
			return <SearchPage />;
		case "message":
			return <MessagePage citation={route.citation} />;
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
		case "bot":
			return <BotPage id={route.id} hub={route.hub} page={route.page} />;
		case "mcp-server":
			return <McpEditor id={route.id} kind={route.kind} />;
		case "ssh-host":
			return <SshEditor id={route.id} />;
		case "model-tier":
			return <ModelTierPage tier={route.tier} />;
	}
}

export function MobileShell() {
	// With one bot there is nothing to choose: the app opens in its Thread, the list a step back.
	untracked(() => {
		if (phoneNav.routes().length === 1 && deviceState()?.bots.length === 1 && currentHubReach() === null) openPlace("thread");
	});
	return (
		<View class="flex-1 bg-background">
			<NavStack state={phoneNav} class="flex-1">
				{(route) => page(route)}
			</NavStack>
			<PlacesSheet />
			<BotSheet />
			<RoomSheet />
		</View>
	);
}

export { liveState };
