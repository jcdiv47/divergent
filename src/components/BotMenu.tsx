// The bot menu (docs/DESIGN.md "Switching bots and reading handoffs"): the bots, the current one checked, one waiting
// on you or working says so in words, then Manage Bots…. On phones the Thread title opens it as the system's menu; on
// the desktops the assistant card at the top of the sidebar opens it as a popup under the card.

import { Text, View } from "nsh";
import { type Bot, currentBot, currentBotRecord, deviceState, selectBot } from "../agent";
import { openRoom } from "../nav";
import { Icon, Menu, MenuItem, MenuSeparator, pointer, TitleMenu } from "../ui";

/** What a bot is doing that needs words in the menu: waiting on you comes first. */
export function botActivity(bot: Bot): string | undefined {
	const s = deviceState();
	if (s?.approvals.some((a) => a.botId === bot.id) || s?.decisions.some((d) => d.botId === bot.id)) return "waits on you";
	if (bot.busy) return "working";
	return undefined;
}

function botLabel(bot: Bot): string {
	const activity = botActivity(bot);
	return activity ? `${bot.name} · ${activity}` : bot.name;
}

/** The phone's Thread title: the bot's name, opening the bot menu. */
export function BotTitleMenu(props: { onManage: () => void }) {
	const bots = () => deviceState()?.bots ?? [];
	const rooms = () => deviceState()?.rooms ?? [];
	return (
		<TitleMenu
			title={currentBotRecord()?.name ?? "Jarvis"}
			label={`${currentBotRecord()?.name ?? "Jarvis"}, switch bot`}
			items={[
				{ id: "bots", label: "", inline: true, items: bots().map((b) => ({ id: `bot:${b.id}`, label: botLabel(b), checked: b.id === currentBot() })) },
				...(rooms().length ? [{ id: "rooms", label: "Rooms", inline: true, items: rooms().map((r) => ({ id: `room:${r.id}`, label: r.name, icon: "person.3" })) }] : []),
				{ id: "manage", label: "Manage Bots…", icon: "gearshape" },
			]}
			onSelect={(id) => {
				if (id === "manage") props.onManage();
				else if (id.startsWith("bot:")) selectBot(id.slice(4));
				else if (id.startsWith("room:")) openRoom(id.slice(5));
			}}
			testID="bot-menu"
		/>
	);
}

/** The desktop sidebar's assistant card: the bot's name alone, opening the bot menu under it. */
export function BotCard(props: { onManage: () => void }) {
	const bots = () => deviceState()?.bots ?? [];
	const rooms = () => deviceState()?.rooms ?? [];
	const name = () => currentBotRecord()?.name ?? "Jarvis";
	return (
		<Menu
			align="start"
			placement="bottom"
			popupWidth="w-56"
			trigger={
				<View
					role="button"
					accessibilityLabel={`${name()}, switch bot`}
					testID="bot-card"
					class={`flex-row items-center gap-2.5 rounded-(--radius) px-2 ${pointer ? "py-2" : "py-2.5"} hover:bg-hover active:bg-pressed transition-colors duration-120 motion-reduce:transition-none`}
				>
					<View class="size-8 items-center justify-center rounded-full bg-primary">
						<Text class="text-sm font-semibold text-primary-foreground">{name().slice(0, 1)}</Text>
					</View>
					<Text class="flex-1 truncate text-[14px] font-semibold text-foreground">{name()}</Text>
					<Icon name="chevrons-up-down" size={13} tone="faint" />
				</View>
			}
		>
			<Each of={bots()} key={(b) => b.id}>
				{(b, i) => <MenuItem label={botLabel(b())} checked={b().id === currentBot()} shortcut={i() < 9 ? `⌃${i() + 1}` : undefined} onSelect={() => selectBot(b().id)} testID={`bot-${b().id}`} />}
			</Each>
			<If when={rooms().length > 0}>
				<MenuSeparator />
				<Each of={rooms()} key={(r) => r.id}>
					{(r) => <MenuItem label={r().name} icon="users" onSelect={() => openRoom(r().id)} testID={`room-${r().id}`} />}
				</Each>
			</If>
			<MenuSeparator />
			<MenuItem label="Manage Bots…" icon="settings" onSelect={props.onManage} testID="manage-bots" />
		</Menu>
	);
}
