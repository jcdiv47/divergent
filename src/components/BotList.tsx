// The list of bots (docs/DESIGN.md "The list of bots"): this device's bots, the primary one first and then by when their
// Threads last moved, a paired Mac's under its name, and the rooms. In the phone's Places drawer, and at the top of the
// sidebar on the Mac and a wide iPad (`compact`). A press opens the Thread; a long press or a right click has the commands for the bot.

import { computed, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type AppState, type Bot, currentBot, currentHub, currentHubReach, deviceState, hubState, inOrder } from "../agent";
import { ago, listTime, plainStart } from "../format";
import { openRoom, shownRoom, showBot, showsBot } from "../nav";
import { say } from "../said";
import { aboutBot, editBot, makePrimary, newBot, newRoom } from "../screens/Bots";
import { ChatRow, ContextMenu, IconButton, Menu, MenuItem } from "../ui";
import { avatarOf, botActivity } from "./look";

/** The last thing said in its Thread; before there is one, what the bot is for. */
function lineOf(bot: Bot, s: AppState | null): string {
	if (bot.last) {
		const text = plainStart(say(bot.last.text), 120);
		if (text) return bot.last.mine ? t("bots.you", { text }) : text;
	}
	if (s?.keyed.length === 0) return t("settings.status.needsKey");
	return bot.description || t("bots.empty");
}

function BotRow(props: { bot: Bot; state: AppState | null; hub?: string; compact?: boolean }) {
	const bot = () => props.bot;
	const primary = () => props.state?.primary === bot().id;
	const activity = () => botActivity(bot(), props.state);
	const line = () => activity() ?? lineOf(bot(), props.state);
	const time = () => (bot().last ? listTime(bot().last!.at) : undefined);
	const selected = () => showsBot() && currentHub() === (props.hub ?? null) && currentBot() === bot().id;
	const label = () => [bot().name, primary() && t("bots.primary"), bot().unread && t("bots.unread"), line(), time()].filter(Boolean).join(t("list.separator"));
	const row = () => (
		<ChatRow
			title={bot().name}
			avatar={avatarOf(bot())}
			line={line()}
			active={activity() !== undefined}
			time={props.compact ? undefined : time()}
			unread={bot().unread}
			pinned={primary()}
			selected={selected()}
			compact={props.compact}
			label={label()}
			onPress={() => showBot(bot().id, props.hub ?? null)}
			testID={props.hub ? `hub-bot-${bot().id}` : `bot-${bot().id}`}
		/>
	);
	const about = () => aboutBot(bot().id, props.hub);
	// A paired Mac's bot is changed on the Mac: here it only has its page.
	return (
		<ContextMenu
			trigger={row()}
			items={[
				{ id: "about", label: t("bots.about", { bot: bot().name }), icon: "info.circle" },
				...(props.hub || primary() ? [] : [{ id: "primary", label: t("bots.makePrimary"), icon: "pin" }]),
				...(props.hub ? [] : [{ id: "edit", label: t("settings.bots.edit"), icon: "pencil" }]),
			]}
			onSelect={(id) => (id === "about" ? about() : id === "primary" ? makePrimary(bot().id) : editBot(bot()))}
		>
			<MenuItem label={t("bots.about", { bot: bot().name })} icon="info" onSelect={about} testID="menu-about" />
			<If when={!props.hub && !primary()}>
				<MenuItem label={t("bots.makePrimary")} icon="pin" onSelect={() => makePrimary(bot().id)} testID="menu-primary" />
			</If>
			<If when={!props.hub}>
				<MenuItem label={t("settings.bots.edit")} icon="pencil" onSelect={() => editBot(bot())} testID="menu-edit" />
			</If>
		</ContextMenu>
	);
}

function Section(props: { title?: string; /** At the end of the title's line. */ trailing?: import("nsh").JSX.Element; compact?: boolean; children: import("nsh").JSX.Element }) {
	return (
		<View class={props.compact ? "gap-0.5" : "px-1.5"}>
			<If when={props.title}>
				<View class={`flex-row items-center ${props.compact ? "px-2.5 pb-1" : "min-h-8 px-2.5"}`}>
					<Text role="header" class={`flex-1 font-semibold text-muted-foreground ${props.compact ? "text-[11px]" : "text-[13px]"}`}>{props.title}</Text>
					{props.trailing}
				</View>
			</If>
			{props.children}
		</View>
	);
}

export function BotList(props: { compact?: boolean }) {
	const bots = () => inOrder(deviceState());
	const rooms = () => deviceState()?.rooms ?? [];
	const paired = computed(() => currentHubReach()?.paired === true);
	const mac = () => currentHubReach()?.hubName ?? "Mac";
	/** Its name, and in words when it can't be reached. */
	const hubTitle = () => {
		const reach = currentHubReach();
		const on = t("bots.onHub", { mac: mac() });
		if (reach?.reach === "connected" || reach?.reach === "connecting") return on;
		return `${on} · ${reach?.lastSeen ? t("bots.awaySeen", { ago: ago(reach.lastSeen * 1000).toLowerCase() }) : t("bots.away")}`;
	};
	return (
		<View class={props.compact ? "gap-4" : "gap-3"} testID="bot-list">
			{/* The sidebar has + in its title bar. */}
			<Section title={props.compact ? undefined : t("bots.title")} trailing={props.compact ? undefined : <AddMenu />} compact={props.compact}>
				<Each of={bots()} key={(b) => b.id}>
					{(b) => <BotRow bot={b()} state={deviceState()} compact={props.compact} />}
				</Each>
			</Section>
			<If when={paired()}>
				<Section title={hubTitle()} compact={props.compact}>
					<Each of={inOrder(hubState())} key={(b) => b.id}>
						{(b) => <BotRow bot={b()} state={hubState()} hub={currentHubReach()?.hubId} compact={props.compact} />}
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
									selected={shownRoom() === r().id}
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
export function AddMenu() {
	return (
		<Menu trigger={<IconButton icon="plus" label={t("bots.add")} hasPopup testID="add" />}>
			<MenuItem label={t("bots.new")} icon="message-circle" onSelect={newBot} testID="new-bot" />
			<MenuItem label={t("bots.newRoom")} icon="users" onSelect={newRoom} testID="new-room" />
		</Menu>
	);
}
