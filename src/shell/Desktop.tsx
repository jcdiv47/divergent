// The Mac (and wide iPad) workspace: a glass sidebar with the assistant, the places and the pinned pages, the Thread in
// a centred column beside it, and Settings in a window of its own (docs/DESIGN.md "Targets").

import { batch, effect, keymap, Scroll, signal, Text, untracked, View } from "nsh";
import { currentWindow, isAvailable as desktopAvailable, Menu as AppMenu, type MenuItem, Window } from "nsh/desktop";
import { NavPage, NavStack } from "nsh/base";
import { t } from "nsh/i18n";
import { appState, currentBotRecord, deviceState, selectBot } from "../agent";
import { BotCard } from "../components/BotMenu";
import { PageHeader, type Trail, TrailContext } from "../components/Page";
import { back, messageStep, onThread, openPlace, setSettingsOpener, openRoom, type Place, place, placeNav, push, type Route, type SettingsPage, settingsPage } from "../nav";
import { Board } from "../screens/Board";
import { artifactIcon, ArtifactPage, NoteEditor, Notes, Routines, SearchPage, TaskDetail, Tasks } from "../screens/places";
import { IdentityCard, searchSettings, SETTINGS_GROUPS, SettingsContent, SettingsIndex } from "../screens/Settings";
import { McpEditor, mcpEditing } from "../screens/McpServers";
import { SshEditor, sshEditing } from "../screens/SshHosts";
import { ModelTierPage, tierEditing } from "../screens/ModelTier";
import { RoomPage } from "../screens/Room";
import { MessagePage } from "../screens/Message";
import { ThreadView } from "../screens/Thread";
import { checkForUpdates } from "../updates";
import { Icon, type IconName, IconTile, pointer, SearchField, Toaster, transition } from "../ui";

/** `symbol`: its SF Symbol in the Go menu. */
const PLACES: { place: Exclude<Place, `artifact:${string}`>; icon: IconName; symbol: string; key?: string }[] = [
	{ place: "thread", icon: "message-circle", symbol: "bubble.left", key: "mod+1" },
	{ place: "search", icon: "search", symbol: "magnifyingglass", key: "mod+f" },
	{ place: "board", icon: "layout-grid", symbol: "square.grid.2x2", key: "mod+2" },
	{ place: "tasks", icon: "send", symbol: "paperplane", key: "mod+3" },
	{ place: "routines", icon: "alarm-clock", symbol: "alarm", key: "mod+4" },
	{ place: "notes", icon: "notebook", symbol: "note.text", key: "mod+5" },
];

function SidebarRow(props: { label: string; icon: IconName; selected: boolean; detail?: string; onPress: () => void; testID?: string }) {
	return (
		<View
			role="button"
			accessibilityLabel={props.label}
			accessibilityState={{ selected: props.selected }}
			onPress={props.onPress}
			testID={props.testID}
			class={`flex-row items-center gap-2.5 rounded-(--radius-sm) px-2.5 ${pointer ? "h-8" : "h-11"} ${transition.wash} ${props.selected ? "bg-sidebar-selected" : "hover:bg-hover active:bg-pressed"} focus-visible:outline-2 focus-visible:outline-ring`}
		>
			<Icon name={props.icon} size={pointer ? 15 : 18} tone={props.selected ? "primary" : "muted"} />
			<Text class={`flex-1 truncate ${pointer ? "text-[13px]" : "text-base"} text-foreground`}>{props.label}</Text>
			<If when={props.detail}>
				<Text class="text-xs tabular-nums text-muted-foreground">{props.detail}</Text>
			</If>
		</View>
	);
}

export function openSettings(page: SettingsPage = "running") {
	settingsPage.set(page);
	if (!desktopAvailable) {
		push({ name: "settings-page", page });
		return;
	}
	Window.open(() => <SettingsWindow />, {
		id: "settings",
		title: t("settings.title"),
		defaultSize: { width: 820, height: 620 },
		minSize: { width: 680, height: 460 },
		defaultPosition: "center",
		restoreBounds: true,
		titleBar: { style: "hidden", height: 52, controlsOffset: { x: 20, y: 19 } },
	});
}

if (desktopAvailable) setSettingsOpener(openSettings);

function Sidebar() {
	const win = desktopAvailable ? currentWindow() : null;
	const running = () => (appState()?.tasks ?? []).filter((t) => t.status === "running" || t.status === "queued").length;
	const pinned = () => (appState()?.artifacts ?? []).filter((a) => a.pin && a.status === "active").sort((a, b) => a.pin!.order - b.pin!.order).slice(0, 8);
	return (
		<View class="w-60 border-r border-sidebar-border bg-sidebar" accessibilityLabel={t("sidebar.label")} testID="sidebar">
			<View desktop={{ windowDrag: true }} style={{ minHeight: win?.titleBar().height || 52 }} />
			<View class="px-2.5 pb-2">
				<BotCard onManage={() => openSettings("bots")} />
			</View>
			<Scroll class="flex-1" contentClass="gap-5 px-2.5 pb-3">
				<View class="gap-0.5">
					<Each of={PLACES}>
						{(p) => (
							<SidebarRow
								label={t(`place.${p().place}`)}
								icon={p().icon}
								selected={place() === p().place}
								detail={p().place === "tasks" && running() > 0 ? String(running()) : undefined}
								onPress={() => openPlace(p().place)}
								testID={`nav-${p().place}`}
							/>
						)}
					</Each>
				</View>
				<If when={pinned().length > 0}>
					<View class="gap-0.5">
						<Text class="px-2.5 pb-1 text-[11px] font-semibold text-muted-foreground">{t("sidebar.pinned")}</Text>
						<Each of={pinned()} key={(a) => a.id}>
							{(a) => <SidebarRow label={a().title} icon={artifactIcon(a().icon)} selected={place() === `artifact:${a().id}`} onPress={() => openPlace(`artifact:${a().id}`)} />}
						</Each>
					</View>
				</If>
			</Scroll>
			<View class="px-2.5 pb-3">
				<SidebarRow label={t("settings.title")} icon="settings" selected={false} onPress={() => openSettings()} testID="nav-settings" />
			</View>
		</View>
	);
}

function PlacePage(props: { route: Route }) {
	const r = props.route;
	switch (r.name) {
		case "search":
			return <SearchPage />;
		case "message":
			return <MessagePage citation={r.citation} match={r.match} />;
		case "board":
			return <Board />;
		case "artifact":
			return <ArtifactPage id={r.id} />;
		case "tasks":
			return <Tasks />;
		case "task":
			return <TaskDetail id={r.id} />;
		case "routines":
			return <Routines />;
		case "notes":
			return <Notes />;
		case "note":
			return <NoteEditor id={r.id} />;
		case "settings-page":
			return <SettingsContent page={r.page} />;
		case "room":
			return <RoomPage id={r.id} />;
		case "mcp-server":
			return <McpEditor id={r.id} kind={r.kind} />;
		case "ssh-host":
			return <SshEditor id={r.id} />;
		case "model-tier":
			return <ModelTierPage tier={r.tier} />;
		case "settings":
			return <SettingsIndex open={(page) => push({ name: "settings-page", page })} />;
		default:
			return <ThreadPane />;
	}
}

function ThreadPane() {
	return (
		<View class="flex-1 bg-background">
			<PageHeader title={currentBotRecord()?.name ?? "Jarvis"} />
			<ThreadView />
		</View>
	);
}

let menuKey = "";

function setApplicationMenu(bots: { id: string; name: string }[], rooms: { id: string; name: string }[], thread: boolean) {
	if (!desktopAvailable) return;
	AppMenu.setApplicationMenu([
		{
			label: "Divergent",
			submenu: [
				{ role: "about" },
				{ label: t("menu.checkForUpdates"), onSelect: () => { openSettings("updates"); void checkForUpdates(true); } },
				{ type: "separator" },
				{ label: t("menu.settings"), symbol: "gearshape", shortcut: "mod+,", onSelect: () => openSettings() },
				{ type: "separator" },
				{ role: "hide" },
				{ role: "hideOthers" },
				{ role: "showAll" },
				{ type: "separator" },
				{ role: "quit" },
			],
		},
		{ label: t("menu.edit"), submenu: [{ role: "undo" }, { role: "redo" }, { type: "separator" }, { role: "cut" }, { role: "copy" }, { role: "paste" }, { role: "selectAll" }] },
		{
			label: t("menu.go"),
			submenu: [
				...PLACES.map((p) => ({ label: t(`place.${p.place}`), symbol: p.symbol, shortcut: p.key, onSelect: () => openPlace(p.place) })),
				{ type: "separator" },
				{ label: t("menu.previousMessage"), symbol: "chevron.up", shortcut: "mod+alt+up", disabled: !thread, onSelect: () => messageStep.set({ to: "previous" }) },
				{ label: t("menu.nextMessage"), symbol: "chevron.down", shortcut: "mod+alt+down", disabled: !thread, onSelect: () => messageStep.set({ to: "next" }) },
			],
		},
		{
			label: t("menu.bot"),
			submenu: [
				...bots.slice(0, 9).map((b, i) => ({ label: b.name, shortcut: `ctrl+${i + 1}`, onSelect: () => selectBot(b.id) })),
				...(rooms.length ? [{ type: "separator" } satisfies MenuItem, ...rooms.map((r) => ({ label: r.name, onSelect: () => openRoom(r.id) }))] : []),
				{ type: "separator" },
				{ label: t("bots.menu.manage"), onSelect: () => openSettings("bots") },
			],
		},
		{ label: t("menu.window"), submenu: [{ role: "minimize" }, { role: "zoom" }] },
	]);
}

export function DesktopShell() {
	// The Bot menu lists the bots by their place in the list (⌃1–⌃9), so it follows the list; the Go menu steps through
	// your messages only while the Thread shows. Both follow the language.
	effect(() => {
		const bots = (deviceState()?.bots ?? [{ id: "jarvis", name: "Jarvis" }]).map((b) => ({ id: b.id, name: b.name }));
		const rooms = (deviceState()?.rooms ?? []).map((r) => ({ id: r.id, name: r.name }));
		const thread = onThread();
		const key = JSON.stringify([bots, rooms, thread, t("locale")]);
		if (key === menuKey) return;
		menuKey = key;
		setApplicationMenu(bots, rooms, thread);
	});
	return (
		<View class="flex-1 flex-row bg-background">
			<View focusable accessibilityElementsHidden class="absolute top-0 left-0 size-px opacity-0" />
			<Sidebar />
			{/* A mouse's back button goes back a page, as the header's Back does. */}
			<View class="flex-1" onAuxClick={(e) => e.button === "back" && placeNav.routes().length > 1 && back()}>
				<NavStack state={placeNav} class="flex-1">
					{/* On the Mac pages swap in place, and so do the places on an iPad, where a page above one slides as iPadOS's
					    do. The pages draw the header here too: without this the iPad's own, empty, sits above it. */}
					{(route, index) => <NavPage headerVisible={false} animation={desktopAvailable || index() === 0 ? "none" : "default"}><View class="flex-1"><PlacePage route={route} /></View></NavPage>}
				</NavStack>
			</View>
		</View>
	);
}

// ---- the Mac Settings window --------------------------------------------------

/** What the Settings window shows: a category, or an editor in its place. */
const spotNow = () => ({ page: settingsPage(), mcp: mcpEditing(), ssh: sshEditing(), tier: tierEditing() });
type Spot = ReturnType<typeof spotNow>;

/** Follows what the window shows, so Back and Forward walk all of it. Leaving an editor for the page it came from is a
 * step back, not a new place. */
function settingsTrail(): Trail {
	const trail = signal<{ spots: Spot[]; at: number }>({ spots: [untracked(spotNow)], at: 0 });
	const same = (a: Spot | undefined, b: Spot) => JSON.stringify(a) === JSON.stringify(b);
	effect(() => {
		const spot = spotNow();
		untracked(() => {
			const { spots, at } = trail();
			if (same(spots[at], spot)) return;
			if (same(spots[at - 1], spot)) trail.set({ spots: spots.slice(0, at), at: at - 1 });
			else trail.set({ spots: [...spots.slice(0, at + 1), spot].slice(-50), at: Math.min(at + 1, 49) });
		});
	});
	const go = (by: number) => {
		const { spots, at } = untracked(trail);
		const spot = spots[at + by];
		if (!spot) return;
		batch(() => {
			trail.set({ spots, at: at + by });
			settingsPage.set(spot.page);
			mcpEditing.set(spot.mcp);
			sshEditing.set(spot.ssh);
			tierEditing.set(spot.tier);
		});
	};
	return { canBack: () => trail().at > 0, canForward: () => trail().at < trail().spots.length - 1, back: () => go(-1), forward: () => go(1) };
}

/** Shows a category from its top, leaving any editor that was open. */
function showCategory(page: SettingsPage) {
	batch(() => {
		mcpEditing.set(null);
		sshEditing.set(null);
		tierEditing.set(null);
		settingsPage.set(page);
	});
}

function SettingsWindow() {
	const query = signal("");
	const trail = settingsTrail();
	const win = desktopAvailable ? currentWindow() : null;
	const shown = () => searchSettings(query()).filter((c) => c.page !== "running" || query());
	return (
		<View class="flex-1 flex-row bg-background" testID="settings-window">
			<View class="w-56 border-r border-sidebar-border bg-sidebar">
				<View desktop={{ windowDrag: true }} style={{ minHeight: win?.titleBar().height || 52 }} />
				<View class="gap-3 px-2.5 pb-2">
					<SearchField value={query()} onChange={query.set} placeholder={t("settings.search")} label={t("settings.search")} />
					<IdentityCard compact selected={settingsPage() === "running"} onPress={() => showCategory("running")} />
				</View>
				<Scroll class="flex-1" contentClass="gap-4 px-2.5 pb-4">
					<If when={shown().length > 0} else={<Text class="px-2 text-xs text-muted-foreground">{t("settings.noResults")}</Text>}>
						<Each of={[...SETTINGS_GROUPS]}>
							{(group) => (
								<View class="gap-0.5">
									<Each of={shown().filter((c) => c.group === group())} key={(c) => c.page}>
										{(c) => (
											<View
												role="button"
												accessibilityLabel={c().title}
												accessibilityState={{ selected: settingsPage() === c().page }}
												onPress={() => showCategory(c().page)}
												class={`h-8 flex-row items-center gap-2.5 rounded-(--radius-sm) px-2 ${transition.wash} ${settingsPage() === c().page ? "bg-sidebar-selected" : "hover:bg-hover active:bg-pressed"} focus-visible:outline-2 focus-visible:outline-ring`}
											>
												<IconTile icon={c().icon} color={c().color} size="sm" />
												<Text class="flex-1 truncate text-[13px] text-foreground">{c().title}</Text>
											</View>
										)}
									</Each>
								</View>
							)}
						</Each>
					</If>
				</Scroll>
			</View>
			<View class="flex-1">
				<TrailContext.Provider value={trail}>
					{/* A view of its own: only a view's child is drawn again when the category changes. */}
					<View class="flex-1">
						{(() => {
							const page = settingsPage();
							return <SettingsContent page={page} />;
						})()}
					</View>
				</TrailContext.Provider>
			</View>
			<Toaster window="settings" />
		</View>
	);
}

export { keymap };
