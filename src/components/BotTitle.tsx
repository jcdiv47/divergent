// The title of a page that is one bot's (docs/DESIGN.md "Whose page it is"): its Thread, or one of its places. On a phone
// the Thread's opens the bot's page, and a place, which Back leads to that page from, only says whose it is. In the sidebar
// layout a place's title turns to another bot without leaving the place.

import { t } from "nsh/i18n";
import { currentBot, currentBotFace, inOrder, spaceView } from "../agent";
import { switchBot, wide } from "../nav";
import { aboutBot } from "../screens/Bots";
import { DropdownMenu, DropdownMenuSeparator } from "nsh-ui";
import { MenuItem, PlaceTitle, TitleButton } from "../ui";
import { avatarOf } from "./look";

const avatar = () => avatarOf(currentBotFace());
const about = () => aboutBot(currentBot());

/** The phone's Thread: named after its bot, whose page it opens. */
export function ThreadTitle() {
	return <TitleButton glass title={currentBotFace().name} avatar={avatar()} label={t("bots.about", { bot: currentBotFace().name })} onPress={about} testID="about-bot" />;
}

/** A place of the bot shown, where there are several. */
export function BotTitle(props: { place: string }) {
	const name = () => currentBotFace().name;
	return (
		<If when={wide()} else={<PlaceTitle title={props.place} subtitle={name()} avatar={avatar()} testID="place-title" />}>
			<DropdownMenu align="start" trigger={<TitleButton menu title={props.place} subtitle={currentBotFace().name} avatar={avatar()} label={[props.place, name()].join(t("list.separator"))} hint={t("bots.switch")} testID="switch-bot" />}>
				<Choices />
				<DropdownMenuSeparator />
				<MenuItem label={t("bots.about", { bot: name() })} icon="info" lane="avatar" onSelect={about} testID="switch-about" />
			</DropdownMenu>
		</If>
	);
}

/** The bots as the list has them, the one shown checked. */
function Choices() {
	return (
		<Each of={inOrder(spaceView())} key={(b) => b.id}>
			{(b) => <MenuItem label={b().name} avatar={avatarOf(b())} checked={currentBot() === b().id} onSelect={() => switchBot(b().id)} testID={`switch-${b().id}`} />}
		</Each>
	);
}
