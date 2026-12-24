// In place of a Mac's bot's Thread or place before the Mac has sent anything: a spinner while it is dialed, and when it can't
// be reached, that, with a way to go on with this device's own bot (devices.md "Using a hub's bots").

import { cleanup, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { currentBotFace, deviceWording, hasModelKey, macAway, macName, primaryBot } from "../agent";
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
	return (
		<View class="flex-1 items-center justify-center py-8">
			<If when={macAway()} else={<If when={late()}><Spinner size={22} label={t("bots.connecting")} /></If>}>
				<View testID="mac-away">
					<Empty
						icon="monitor"
						title={t("thread.unreachable", { mac: macName() })}
						description={t("thread.macAwayDetail", { bot: currentBotFace().name })}
						action={<If when={own()}>{(bot) => <Button label={t(`thread.useHere.${deviceWording()}`, { bot: bot().name })} onPress={() => showBot(bot().id)} testID="use-own-bot" />}</If>}
					/>
				</View>
			</If>
		</View>
	);
}
