// The title of a page that is one bot's (docs/DESIGN.md "Whose page it is"): its Thread, or one of its places. On a phone
// the Thread's opens the bot's page, and a place, which Back leads to that page from, only says whose it is. In the sidebar
// layout a place's title turns to another bot without leaving the place.

import { t } from "nsh/i18n";
import { type Bot, currentBot, currentBotFace, currentBotTitle, currentBotWhere, currentHub, currentHubReach, deviceState, deviceWording, inOrder, macBots } from "../agent";
import { switchBot, wide } from "../nav";
import { aboutBot } from "../screens/Bots";
import { Menu, MenuItem, MenuLabel, MenuSeparator, PlaceTitle, TitleButton } from "../ui";
import { avatarOf, macTitle } from "./look";

const avatar = () => avatarOf(currentBotFace(), currentHub() !== null);
const about = () => aboutBot(currentBot(), currentHub());

/** The phone's Thread: named after its bot, whose page it opens. */
export function ThreadTitle() {
	return <TitleButton leads glass title={currentBotFace().name} subtitle={currentBotWhere()} avatar={avatar()} label={t("bots.about", { bot: currentBotTitle() })} onPress={about} testID="about-bot" />;
}

/** A place of the bot shown, where there are several. */
export function BotTitle(props: { place: string }) {
	const name = () => currentBotFace().name;
	return (
		// Beside a phone's bar buttons there is room for the name; that it runs on the Mac shows on its avatar.
		<If when={wide()} else={<PlaceTitle title={props.place} subtitle={name()} avatar={avatar()} testID="place-title" />}>
			<Menu
				align="start"
				trigger={<TitleButton hasPopup title={props.place} subtitle={currentBotTitle()} avatar={avatar()} label={[props.place, name(), currentBotWhere()].filter(Boolean).join(t("list.separator"))} hint={t("bots.switch")} testID="switch-bot" />}
			>
				<Choices />
				<MenuSeparator />
				<MenuItem label={t("bots.about", { bot: name() })} icon="info" lane="avatar" onSelect={about} testID="switch-about" />
			</Menu>
		</If>
	);
}

/** This device's bots and a paired Mac's, as the list has them, the one shown checked. */
function Choices() {
	const onMac = () => (currentHubReach() || currentHub() ? macBots() : []);
	const choice = (bot: () => Bot, hub: string | null) => (
		<MenuItem
			label={bot().name}
			avatar={avatarOf(bot(), hub !== null)}
			checked={currentHub() === hub && currentBot() === bot().id}
			onSelect={() => switchBot(bot().id, hub)}
			testID={hub === null ? `switch-${bot().id}` : `switch-hub-${bot().id}`}
		/>
	);
	return (
		<>
			<If when={onMac().length > 0}>
				<MenuLabel label={t(`bots.here.${deviceWording()}`)} />
			</If>
			<Each of={inOrder(deviceState())} key={(b) => b.id}>
				{(b) => choice(b, null)}
			</Each>
			<If when={onMac().length > 0}>
				<MenuLabel label={macTitle()} />
				<Each of={onMac()} key={(b) => b.id}>
					{(b) => choice(b, currentHubReach()?.hubId ?? currentHub())}
				</Each>
			</If>
		</>
	);
}
