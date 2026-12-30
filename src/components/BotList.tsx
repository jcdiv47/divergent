// The list of bots (docs/DESIGN.md "The list of bots"): the primary one first and then by when their Threads last moved, and
// the rooms. The phone's first page, where the pinned ones stand large above the rest, and at the top of the sidebar on the
// Mac and a wide iPad (`compact`). A press opens the Thread; a long press or a right click has the commands for the bot.

import { type JSX, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type AppState, type Bot, currentBot, inOrder, offers, spaceAway, spaceView } from "../agent";
import { listTime, plainStart } from "../format";
import { marksBot, openRoom, shownRoom, showBot } from "../nav";
import { isPinned, pinBot, pinnedBots } from "../pins";
import { say } from "../said";
import { aboutBot, editBot, makePrimary, newBot, newRoom } from "../screens/Bots";
import { DropdownMenu } from "nsh-ui";
import { type Action, ChatHead, ChatRow, Icon, IconButton, type IconName, MenuItem, ObjectMenu } from "../ui";
import { avatarOf, botActivity } from "./look";
import { SpaceAway } from "./SpaceAway";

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
function BotEntry(props: { bot: Bot; state: AppState | null; compact?: boolean; head?: boolean }) {
	const bot = () => props.bot;
	const primary = () => props.state?.primary === bot().id;
	const away = spaceAway;
	const activity = () => (away() ? undefined : botActivity(bot(), props.state));
	const line = () => activity() ?? lineOf(bot(), props.state);
	const time = () => (bot().last ? listTime(bot().last!.at) : undefined);
	const label = () => [bot().name, primary() && t("bots.primary"), bot().unread && t("bots.unread"), line(), time()].filter(Boolean).join(t("list.separator"));
	// The only bot there is is its primary one, which goes without saying.
	const avatar = () => avatarOf(bot(), primary() && (props.state?.bots.length ?? 0) > 1);
	const open = () => showBot(bot().id);
	const testID = () => `bot-${bot().id}`;
	// The sidebar has every bot in view.
	const actions = (): Action[] => [
		{ id: "about", label: t("bots.about", { bot: bot().name }), icon: "info", symbol: "info.circle", onSelect: () => aboutBot(bot().id) },
		...(props.compact ? [] : [pinAction(bot().id)]),
		...(!offers("bots") || primary() ? [] : [{ id: "primary", label: t("bots.makePrimary"), icon: "star", symbol: "star", onSelect: () => makePrimary(bot().id) } as const]),
		...(!offers("bots") ? [] : [{ id: "edit", label: t("settings.bots.edit"), icon: "pencil", symbol: "pencil", onSelect: () => editBot(bot()) } as const]),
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
						selected={props.compact && currentBot() === bot().id && marksBot()}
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
export const pinAction = (id: string): Action =>
	isPinned(id)
		? { id: "pin", label: t("bots.unpin"), icon: "pin-off", symbol: "pin.slash", onSelect: () => pinBot(id, false) }
		: { id: "pin", label: t("bots.pin"), icon: "pin", symbol: "pin", onSelect: () => pinBot(id, true) };

/** How many bots have something you haven't seen. */
export const unseenBots = () => (spaceView()?.bots ?? []).filter((b) => b.unread).length;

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
	const rooms = () => spaceView()?.rooms ?? [];
	/** The sidebar shows every bot where it stands. */
	const listed = () => inOrder(spaceView()).filter((b) => props.compact || !isPinned(b.id));
	/** The pinned bots there are, in the order they were pinned. */
	const heads = () => (props.compact ? [] : pinnedBots().flatMap((id) => spaceView()?.bots.find((b) => b.id === id) ?? []));
	return (
		<View class={props.compact ? "gap-4" : "gap-5"} testID="bot-list">
			<If when={heads().length > 0}>
				<View class="flex-row flex-wrap justify-center gap-x-1 gap-y-2 px-4" testID="pinned-bots">
					<Each of={heads()} key={(b) => b.id}>{(b) => <BotEntry head bot={b()} state={spaceView()} />}</Each>
				</View>
			</If>
			<If when={listed().length > 0} else={<If when={spaceView() === null}><SpaceAway /></If>}>
				<Section compact={props.compact}>
					<Each of={listed()} key={(b) => b.id}>{(b) => <BotEntry bot={b()} state={spaceView()} compact={props.compact} />}</Each>
				</Section>
			</If>
			<If when={rooms().length > 0}>
				<Section title={t("settings.rooms.title")} compact={props.compact}>
					<Each of={rooms()} key={(r) => r.id}>
						{(r) => {
							const line = () => r().members.map((m) => say(m.name)).join(t("list.separator"));
							const talking = () => (!spaceAway() && r().discussion?.status === "running" ? t("bots.talking") : undefined);
							return (
								<ChatRow
									title={r().name}
									icon="users"
									line={talking() ?? line()}
									active={talking() !== undefined}
									dimmed={spaceAway()}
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

/** **+**: a new bot, or a new room, where the server takes them. */
export const addActions = (): Action[] => [
	...(offers("bots") ? [{ id: "new-bot", label: t("bots.new"), icon: "message-circle", symbol: "message", onSelect: newBot } as const] : []),
	...(offers("rooms") ? [{ id: "new-room", label: t("bots.newRoom"), icon: "users", symbol: "person.2", onSelect: newRoom } as const] : []),
];

export function AddMenu() {
	return (
		<If when={addActions().length > 0}>
		<DropdownMenu trigger={<IconButton icon="plus" label={t("bots.add")} testID="add" />}>
			<Each of={addActions()} key={(a) => a.id}>{(a) => <MenuItem label={a().label} icon={a().icon} onSelect={a().onSelect} testID={a().id} />}</Each>
		</DropdownMenu>
		</If>
	);
}
