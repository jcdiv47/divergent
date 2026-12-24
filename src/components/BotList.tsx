// The list of bots (docs/DESIGN.md "The list of bots"): this device's bots, the primary one first and then by when their
// Threads last moved, a paired Mac's under its name, and the rooms. The phone's first page, where the pinned ones stand
// large above the rest, and at the top of the sidebar on the Mac and a wide iPad (`compact`). A press opens the Thread; a
// long press or a right click has the commands for the bot.

import { computed, type JSX, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type AppState, type Bot, currentBot, currentHub, currentHubReach, deviceState, deviceWording, hubState, inOrder, macAway, macBots } from "../agent";
import { listTime, plainStart } from "../format";
import { marksBot, openRoom, shownRoom, showBot } from "../nav";
import { isPinned, pinBot, pinnedBots } from "../pins";
import { say } from "../said";
import { aboutBot, editBot, makePrimary, newBot, newRoom } from "../screens/Bots";
import { type Action, ChatHead, ChatRow, Icon, IconButton, type IconName, Menu, MenuItem, ObjectMenu } from "../ui";
import { avatarOf, botActivity, macTitle } from "./look";

/** The last thing said in its Thread; before there is one, what the bot is for. */
function lineOf(bot: Bot, s: AppState | null): string {
	if (bot.last) {
		const text = plainStart(say(bot.last.text), 120);
		if (text) return bot.last.mine ? t("bots.you", { text }) : text;
	}
	if (s?.keyed.length === 0) return t("settings.status.needsKey");
	return bot.description || t("bots.empty");
}

/** One bot with its commands: a row, or pinned (`head`) its avatar over its name. */
function BotEntry(props: { bot: Bot; state: AppState | null; hub?: string; compact?: boolean; head?: boolean }) {
	const bot = () => props.bot;
	const hub = () => props.hub ?? null;
	/** This device's: the one that answers its Talk and widgets. A paired Mac's is first in its section, with no star. */
	const primary = () => !props.hub && props.state?.primary === bot().id;
	const away = () => props.hub !== undefined && macAway();
	const activity = () => (away() ? undefined : botActivity(bot(), props.state));
	const line = () => activity() ?? (props.hub && !props.state ? t(away() ? "bots.notLoaded" : "bots.connecting") : lineOf(bot(), props.state));
	const time = () => (bot().last ? listTime(bot().last!.at) : undefined);
	const label = () => [bot().name, primary() && t("bots.primary"), bot().unread && t("bots.unread"), line(), time()].filter(Boolean).join(t("list.separator"));
	// The only bot a device has is its primary one, which goes without saying.
	const avatar = () => avatarOf(bot(), props.hub !== undefined, primary() && (props.state?.bots.length ?? 0) > 1);
	const open = () => showBot(bot().id, hub());
	const testID = () => (props.hub ? `hub-bot-${bot().id}` : `bot-${bot().id}`);
	// A paired Mac's bot is changed on the Mac: here it only has its page. The sidebar has every bot in view.
	const actions = (): Action[] => [
		{ id: "about", label: t("bots.about", { bot: bot().name }), icon: "info", symbol: "info.circle", onSelect: () => aboutBot(bot().id, props.hub) },
		...(props.compact ? [] : [pinAction(bot().id, hub())]),
		...(props.hub || primary() ? [] : [{ id: "primary", label: t("bots.makePrimary"), icon: "star", symbol: "star", onSelect: () => makePrimary(bot().id) } as const]),
		...(props.hub ? [] : [{ id: "edit", label: t("settings.bots.edit"), icon: "pencil", symbol: "pencil", onSelect: () => editBot(bot()) } as const]),
	];
	return (
		<ObjectMenu actions={actions()}>
			<If
				when={props.head}
				else={
					<ChatRow
						title={bot().name}
						avatar={avatar()}
						line={line()}
						active={activity() !== undefined}
						time={props.compact ? undefined : time()}
						unread={bot().unread}
						dimmed={away()}
						selected={props.compact && currentHub() === hub() && currentBot() === bot().id && marksBot()}
						compact={props.compact}
						label={label()}
						onPress={open}
						testID={testID()}
					/>
				}
			>
				<ChatHead title={bot().name} avatar={avatar()} activity={activity()} unread={bot().unread} dimmed={away()} label={label()} onPress={open} testID={testID()} />
			</If>
		</ObjectMenu>
	);
}

/** Pin to Top, or for a pinned bot Unpin: the phone's list and the bot's page have it. */
export const pinAction = (id: string, hub: string | null): Action =>
	isPinned(id, hub)
		? { id: "pin", label: t("bots.unpin"), icon: "pin-off", symbol: "pin.slash", onSelect: () => pinBot(id, hub, false) }
		: { id: "pin", label: t("bots.pin"), icon: "pin", symbol: "pin", onSelect: () => pinBot(id, hub, true) };

/** How many bots have something you haven't seen, this device's and a paired Mac's. */
export const unseenBots = () => [deviceState(), hubState()].flatMap((s) => s?.bots ?? []).filter((b) => b.unread).length;

function Section(props: { title?: string; icon?: IconName; compact?: boolean; children: JSX.Element }) {
	return (
		<View class={props.compact ? "gap-0.5" : "px-1.5"}>
			<If when={props.title}>
				<View class={`flex-row items-center gap-1.5 px-2.5 ${props.compact ? "pb-1" : "min-h-8"}`}>
					<If when={props.icon}>
						<Icon name={props.icon!} size={props.compact ? 12 : 14} tone="muted" />
					</If>
					<Text role="header" class={`flex-1 font-semibold text-muted-foreground ${props.compact ? "text-[11px]" : "text-[13px]"}`}>{props.title}</Text>
				</View>
			</If>
			{props.children}
		</View>
	);
}

export function BotList(props: { compact?: boolean }) {
	const paired = computed(() => currentHubReach()?.paired === true);
	const hubId = () => currentHubReach()?.hubId;
	const rooms = () => deviceState()?.rooms ?? [];
	/** The sidebar shows every bot where it stands. */
	const listed = (bots: Bot[], hub: string | null) => (props.compact ? bots : bots.filter((b) => !isPinned(b.id, hub)));
	const own = () => listed(inOrder(deviceState()), null);
	const onMac = () => (paired() ? listed(macBots(), hubId() ?? null) : []);
	/** The pinned bots there are, in the order they were pinned. */
	const heads = () =>
		props.compact
			? []
			: pinnedBots().flatMap(({ id, hub }) => {
					const bot = hub === null ? deviceState()?.bots.find((b) => b.id === id) : paired() && hub === hubId() ? macBots().find((b) => b.id === id) : undefined;
					return bot ? [{ bot, hub: hub ?? undefined }] : [];
				});
	return (
		<View class={props.compact ? "gap-4" : "gap-5"} testID="bot-list">
			<If when={heads().length > 0}>
				<View class="flex-row flex-wrap justify-center gap-x-1 gap-y-2 px-4" testID="pinned-bots">
					<Each of={heads()} key={(h) => `${h.hub ?? ""}/${h.bot.id}`}>
						{(h) => <BotEntry head bot={h().bot} state={h().hub ? hubState() : deviceState()} hub={h().hub} />}
					</Each>
				</View>
			</If>
			<If when={own().length > 0}>
				<Section title={paired() ? t(`bots.here.${deviceWording()}`) : undefined} compact={props.compact}>
					<Each of={own()} key={(b) => b.id}>
						{(b) => <BotEntry bot={b()} state={deviceState()} compact={props.compact} />}
					</Each>
				</Section>
			</If>
			{/* A Mac that has sent no bots yet is there by its title, which says when it can't be reached. */}
			<If when={paired() && (onMac().length > 0 || macBots().length === 0)}>
				{/* The sign its bots carry on their avatars stands by its name. */}
				<Section title={macTitle()} icon="monitor" compact={props.compact}>
					<Each of={onMac()} key={(b) => b.id}>
						{(b) => <BotEntry bot={b()} state={hubState()} hub={hubId()} compact={props.compact} />}
					</Each>
				</Section>
			</If>
			<If when={rooms().length > 0}>
				<Section title={t("settings.rooms.title")} compact={props.compact}>
					<Each of={rooms()} key={(r) => r.id}>
						{(r) => {
							const line = () => r().members.map((m) => say(m.name)).join(t("list.separator"));
							const talking = () => (r().discussion?.status === "running" ? t("bots.talking") : undefined);
							return (
								<ChatRow
									title={r().name}
									icon="users"
									line={talking() ?? line()}
									active={talking() !== undefined}
									selected={props.compact && shownRoom() === r().id}
									compact={props.compact}
									label={[r().name, talking() ?? line()].join(t("list.separator"))}
									onPress={() => openRoom(r().id)}
									testID={`room-${r().id}`}
								/>
							);
						}}
					</Each>
				</Section>
			</If>
		</View>
	);
}

/** **+**: a new bot, or a new room. */
export const addActions = (): Action[] => [
	{ id: "new-bot", label: t("bots.new"), icon: "message-circle", symbol: "message", onSelect: newBot },
	{ id: "new-room", label: t("bots.newRoom"), icon: "users", symbol: "person.2", onSelect: newRoom },
];

export function AddMenu() {
	return (
		<Menu trigger={<IconButton icon="plus" label={t("bots.add")} hasPopup testID="add" />}>
			<Each of={addActions()} key={(a) => a.id}>{(a) => <MenuItem label={a().label} icon={a().icon} onSelect={a().onSelect} testID={a().id} />}</Each>
		</Menu>
	);
}
