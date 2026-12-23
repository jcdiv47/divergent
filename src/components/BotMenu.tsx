// The bot menu (docs/DESIGN.md "Switching bots and reading handoffs"): the bots, the current one checked, one waiting
// on you or working says so in words, then, on a device paired to a Mac, the Mac's bots under On <Mac name> (an
// unreachable Mac says so, with when it was last seen), then About <bot>, New Bot… and Manage Bots…. On phones the
// Thread title opens it as the system's menu; on the desktops the assistant card at the top of the sidebar opens it as a popup under the
// card.

import { Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type Bot, currentBot, currentBotRecord, currentBotTitle, currentHub, currentHubReach, deviceState, hubState, selectBot } from "../agent";
import { ago } from "../format";
import { openRoom } from "../nav";
import { avatarOf, sfSymbolOf } from "./look";
import { BotAvatar, Icon, Menu, MenuItem, MenuSeparator, pointer, TitleMenu } from "../ui";

/** What a bot is doing that needs words in the menu: waiting on you comes first. */
export function botActivity(bot: Bot): string | undefined {
	const s = deviceState();
	if (s?.approvals.some((a) => a.botId === bot.id) || s?.decisions.some((d) => d.botId === bot.id)) return t("bots.activity.waiting");
	if (bot.busy) return t("bots.activity.working");
	return undefined;
}

/** The paired Mac's section: its name, and in words when it can't be reached. */
function hubSection(): { id: string; title: string; bots: Bot[] } | null {
	const reach = currentHubReach();
	if (!reach?.paired || !reach.hubId) return null;
	const name = reach.hubName ?? "Mac";
	const on = t("bots.onHub", { mac: name });
	const away = reach.reach === "connected" || reach.reach === "connecting" ? null : reach.lastSeen ? t("bots.menu.awaySeen", { ago: ago(reach.lastSeen * 1000).toLowerCase() }) : t("bots.menu.away");
	// Nothing is kept: before the Mac was reached this session, its default bot stands for it.
	const bots = hubState()?.bots ?? [{ id: "jarvis", name: "Jarvis", description: "", persona: "", handoffs: false, access: {}, busy: false, folder: "Jarvis" }];
	return { id: reach.hubId, title: away ? `${on} · ${away}` : on, bots };
}

function botLabel(bot: Bot): string {
	const activity = botActivity(bot);
	return activity ? `${bot.name} · ${activity}` : bot.name;
}

/** `onAbout`: the page of the bot the window shows. */
type BotMenuActions = { onAbout: () => void; onNew: () => void; onManage: () => void };

/** What the title and the card show of the current bot, before its record came too. */
const shownAvatar = () => avatarOf(currentBotRecord() ?? { id: currentBot(), name: currentBotTitle() });
const about = () => t("bots.menu.about", { bot: currentBotRecord()?.name ?? "Jarvis" });

/** The phone's Thread title: the bot's name, opening the bot menu. */
export function BotTitleMenu(props: BotMenuActions) {
	const bots = () => deviceState()?.bots ?? [];
	const rooms = () => deviceState()?.rooms ?? [];
	const hub = () => hubSection();
	return (
		<TitleMenu
			title={currentBotTitle()}
			avatar={shownAvatar()}
			label={t("bots.menu.switch", { bot: currentBotTitle() })}
			items={[
				{ id: "bots", label: "", inline: true, items: bots().map((b) => ({ id: `bot:${b.id}`, label: botLabel(b), icon: sfSymbolOf(b), checked: !currentHub() && b.id === currentBot() })) },
				...(rooms().length ? [{ id: "rooms", label: t("settings.rooms.title"), inline: true, items: rooms().map((r) => ({ id: `room:${r.id}`, label: r.name, icon: "person.3" })) }] : []),
				...(hub() ? [{ id: "hub", label: hub()!.title, inline: true, items: hub()!.bots.map((b) => ({ id: `hub:${hub()!.id}:${b.id}`, label: b.name, icon: sfSymbolOf(b), checked: currentHub() === hub()!.id && b.id === currentBot() })) }] : []),
				{ id: "about", label: about(), icon: "info.circle" },
				{ id: "new", label: t("bots.menu.new"), icon: "plus" },
				{ id: "manage", label: t("bots.menu.manage"), icon: "gearshape" },
			]}
			onSelect={(id) => {
				if (id === "manage") props.onManage();
				else if (id === "about") props.onAbout();
				else if (id === "new") props.onNew();
				else if (id.startsWith("bot:")) selectBot(id.slice(4));
				else if (id.startsWith("hub:")) {
					const [, hubId, botId] = id.split(":");
					if (hubId && botId) selectBot(botId, hubId);
				}
				else if (id.startsWith("room:")) openRoom(id.slice(5));
			}}
			testID="bot-menu"
		/>
	);
}

/** The desktop sidebar's assistant card: the bot's name alone, opening the bot menu under it. */
export function BotCard(props: BotMenuActions) {
	const bots = () => deviceState()?.bots ?? [];
	const rooms = () => deviceState()?.rooms ?? [];
	const name = () => currentBotTitle();
	const hub = () => hubSection();
	return (
		<Menu
			align="start"
			placement="bottom"
			popupWidth="w-56"
			trigger={
				<View
					role="button"
					accessibilityLabel={t("bots.menu.switch", { bot: name() })}
					testID="bot-card"
					class={`flex-row items-center gap-2.5 rounded-(--radius) px-2 ${pointer ? "py-2" : "py-2.5"} hover:bg-hover active:bg-pressed transition-colors duration-120 motion-reduce:transition-none`}
				>
					<BotAvatar {...shownAvatar()} size="md" />
					<Text class="flex-1 truncate text-[14px] font-semibold text-foreground">{name()}</Text>
					<Icon name="chevrons-up-down" size={13} tone="faint" />
				</View>
			}
		>
			<Each of={bots()} key={(b) => b.id}>
				{(b, i) => <MenuItem label={botLabel(b())} avatar={avatarOf(b())} checked={!currentHub() && b().id === currentBot()} shortcut={i() < 9 ? `⌃${i() + 1}` : undefined} onSelect={() => selectBot(b().id)} testID={`bot-${b().id}`} />}
			</Each>
			<If when={hub()}>
				<MenuSeparator />
				<Text class="px-2 py-1 text-xs text-muted-foreground">{hub()!.title}</Text>
				<Each of={hub()!.bots} key={(b) => b.id}>
					{(b) => <MenuItem label={b().name} avatar={avatarOf(b())} checked={currentHub() === hub()!.id && b().id === currentBot()} onSelect={() => selectBot(b().id, hub()!.id)} testID={`hub-bot-${b().id}`} />}
				</Each>
			</If>
			<If when={rooms().length > 0}>
				<MenuSeparator />
				<Each of={rooms()} key={(r) => r.id}>
					{(r) => <MenuItem label={r().name} icon="users" lane="avatar" onSelect={() => openRoom(r().id)} testID={`room-${r().id}`} />}
				</Each>
			</If>
			<MenuSeparator />
			<MenuItem label={about()} icon="info" lane="avatar" onSelect={props.onAbout} testID="about-bot" />
			<MenuItem label={t("bots.menu.new")} icon="plus" lane="avatar" onSelect={props.onNew} testID="menu-new-bot" />
			<MenuItem label={t("bots.menu.manage")} icon="settings" lane="avatar" onSelect={props.onManage} testID="manage-bots" />
		</Menu>
	);
}
