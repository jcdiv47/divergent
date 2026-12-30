// The phone (and compact iPad) shell: the list of bots, the Thread of the one chosen above it, and above that the bot's page
// with its places. Every page is pushed with the system's transition, and a swipe to the right goes back
// (docs/DESIGN.md "Navigation and Settings").

import { Keyboard, platform, safeArea, Scroll, View } from "nsh";
import { createNavStack, NavPage, NavStack } from "nsh/base";
import { t } from "nsh/i18n";
import { currentBotFace } from "../agent";
import { FileSheet } from "../components/Attachments";
import { PdfReview } from "../components/PdfReview";
import { AddMenu, addActions, BotList, unseenBots } from "../components/BotList";
import { ThreadTitle } from "../components/BotTitle";
import { headerMenu, topClearance } from "../components/Page";
import { openPlace, phoneNav, push, type Route } from "../nav";
import { Board } from "../screens/Board";
import { Library } from "../screens/Library";
import { ArtifactPage, NotePage, Notes, Routines, TaskDetail, Tasks } from "../screens/places";
import { SearchPage } from "../screens/Search";
import { BotPage, BotSheet, RoomSheet } from "../screens/Bots";
import { SettingsContent, SettingsIndex } from "../screens/Settings";
import { McpEditor } from "../screens/McpServers";
import { SshEditor } from "../screens/SshHosts";
import { ModelTierPage } from "../screens/ModelTier";
import { AiServicePage } from "../screens/AiService";
import { PhotoSearchPage } from "../screens/PhotoSearch";
import { RoomPage } from "../screens/Room";
import { MessagePage } from "../screens/Message";
import { ThreadView } from "../screens/Thread";
import { IconButton, liquidGlass, ScrollEdge } from "../ui";

/** The first page: the bots and the rooms, Search over everything and + above them, and Settings at its foot. */
function BotsPage() {
	const foot = () => Math.max(safeArea().bottom, 16);
	const search = () => openPlace("search");
	return (
		<NavPage
			title={t("bots.title")}
			// Beside Back on the Thread: how many bots have something new, as in Messages, and else nothing, which leaves the
			// Thread's title its room.
			headerBackTitle={unseenBots() > 0 ? String(unseenBots()) : ""}
			headerTitleAlign="center"
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			ios={{
				headerLeftItems: [{ key: "search", symbol: "magnifyingglass", label: t("place.search"), onPress: search }],
				headerRightItems: addActions().length > 0 ? [{ ...headerMenu(t("bots.add"), addActions()), key: "add", symbol: "plus" } as import("nsh/types").HeaderItem] : [],
			}}
			headerLeft={<IconButton icon="search" label={t("place.search")} onPress={search} testID="open-search" />}
			headerRight={<AddMenu />}
			testID="bots-page"
		>
			<View class="flex-1 bg-background">
				<Scroll class="flex-1" contentStyle={{ paddingTop: 8, paddingBottom: foot() + 48 + 24, paddingLeft: safeArea().left, paddingRight: safeArea().right }} testID="bots-scroll">
					<BotList />
				</Scroll>
				<ScrollEdge height={0} fade={12} visible />
				<ScrollEdge edge="bottom" height={foot() + 24} fade={28} visible />
				<View class="absolute right-0 bottom-0 left-0 items-start" style={{ paddingBottom: foot(), paddingLeft: Math.max(safeArea().left, 16), paddingRight: Math.max(safeArea().right, 16), pointerEvents: "box-none" }}>
					<IconButton icon="settings" label={t("settings.title")} variant="glass" size="lg" shape="round" onPress={() => push({ name: "settings" })} testID="open-settings" />
				</View>
			</View>
		</NavPage>
	);
}

function ThreadPage() {
	return (
		<NavPage
			title={currentBotFace().name}
			headerTitle={<ThreadTitle />}
			// iOS centers a title by itself; Android would put it against Back.
			headerTitleAlign="center"
			headerClass="bg-background text-foreground tint-primary"
			headerShadowVisible={false}
			headerTransparent={liquidGlass}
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
			return <BotsPage />;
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
			return <Routines id={route.id} />;
		case "notes":
			return <Notes />;
		case "note":
			return <NotePage id={route.id} />;
		case "library":
			return <Library />;
		case "settings":
			return <SettingsIndex open={(p) => push({ name: "settings-page", page: p })} />;
		case "settings-page":
			return <SettingsContent page={route.page} />;
		case "room":
			return <RoomPage id={route.id} />;
		case "bot":
			return <BotPage id={route.id} page={route.page} />;
		case "mcp-server":
			return <McpEditor id={route.id} kind={route.kind} />;
		case "ssh-host":
			return <SshEditor id={route.id} />;
		case "model-tier":
			return <ModelTierPage tier={route.tier} />;
		case "ai-service":
			return <AiServicePage service={route.service} />;
		case "photo-search":
			return <PhotoSearchPage ask={route.ask} />;
	}
}

/** Android leaves the keyboard up over a page that comes or goes, where nothing takes what is typed; iOS puts it away. A
 * page's own field takes the focus after this, once the page stands. */
const putKeyboardAway = platform.os === "android" ? () => Keyboard.dismiss() : undefined;

export function MobileShell() {
	return (
		<View class="flex-1">
			<NavStack state={phoneNav} onChange={putKeyboardAway} class="flex-1">
				{(route) => page(route)}
			</NavStack>
			<FileSheet />
			<PdfReview />
			<BotSheet />
			<RoomSheet />
		</View>
	);
}
