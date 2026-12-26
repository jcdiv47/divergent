// In place of a Mac's bot's Thread or place before the Mac has sent anything: a spinner while it is dialed, and when it can't
// be reached, that, with a way to go on with this device's own bot (devices.md "Using a hub's bots").

import { cleanup, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { awayTitle, currentBotFace, deviceWording, hasModelKey, inSpace, macAway, primaryBot, space, spaceStatus } from "../agent";
import { showBot } from "../nav";
import { Button, Empty, Spinner } from "../ui";

/** What is there soon shows no spinner. */
const LATE = 1500;

export function MacAway() {
	const late = signal(false);
	const timer = setTimeout(() => late.set(true), LATE);
	cleanup(() => clearTimeout(timer));
	/** Without a model key this device's bots can't answer either. */
	const own = () => (hasModelKey() ? primaryBot() : undefined);
	const reach = () => (inSpace() ? spaceStatus().reach : undefined);
	const locked = () => reach() === "locked";
	const detail = () => {
		const why = reach();
		if (why === "locked" || why === "no-key" || why === "replaced" || why === "tampered") return t(`space.reach.${why}.detail`);
		return inSpace() ? t("space.awayDetail", { bot: currentBotFace().name }) : t("thread.macAwayDetail", { bot: currentBotFace().name });
	};
	return (
		<View class="flex-1 items-center justify-center py-8">
			<If when={macAway()} else={<If when={late()}><Spinner size={22} label={t("bots.connecting")} /></If>}>
				<View testID="mac-away">
					<Empty
						icon={locked() ? "lock" : "monitor"}
						title={awayTitle()}
						description={detail()}
						action={<If when={!locked()} else={<Button label={t("space.unlock")} variant="primary" onPress={() => void space.unlock()} testID="space-unlock-here" />}><If when={own()}>{(bot) => <Button label={t(`thread.useHere.${deviceWording()}`, { bot: bot().name })} onPress={() => showBot(bot().id)} testID="use-own-bot" />}</If></If>}
					/>
				</View>
			</If>
		</View>
	);
}
