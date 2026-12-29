// In place of a Thread, a place or the list before the space has sent it: a spinner while it is dialed or unlocked, and when
// it can't be used, why, with Unlock where that helps (docs/DESIGN.md "Connection").

import { cleanup, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { awayTitle, explained, space, spaceAway, spaceStatus } from "../agent";
import { errorText } from "../errors";
import { Button, Empty, Spinner, toastError } from "../ui";
import { UpdateButton } from "./UpdateButton";

/** What is there soon shows no spinner. */
const LATE = 1500;

export function SpaceAway() {
	const late = signal(false);
	const timer = setTimeout(() => late.set(true), LATE);
	cleanup(() => clearTimeout(timer));
	const reach = () => spaceStatus().reach;
	const locked = () => reach() === "locked" || reach() === "no-key";
	const detail = () => {
		const why = reach();
		return explained(why) ? t(`space.reach.${why}.detail`) : t("space.awayDetail");
	};
	/** A month without the space: what this device has shows only to its owner. */
	const shut = () => spaceStatus().copyShut === true;
	const openCopy = () => void space.openCopy().catch((error) => toastError(t("space.copy.openFailed"), errorText(error)));
	return (
		<View class="flex-1 items-center justify-center py-8">
			<If when={spaceAway()} else={<If when={late()}><Spinner size={22} label={reach() === "unlocking" ? t("space.unlocking") : t("common.connecting")} /></If>}>
				<View testID="space-away">
					<Empty
						icon={locked() ? "lock" : "monitor"}
						title={awayTitle()}
						description={shut() ? t("space.copy.shut") : detail()}
						action={<If when={locked()} else={<If when={shut()} else={<UpdateButton />}><Button label={t("space.copy.open")} variant="primary" onPress={openCopy} testID="open-copy" /></If>}><Button label={t("space.unlock")} variant="primary" onPress={() => void space.unlock()} testID="space-unlock-here" /></If>}
					/>
				</View>
			</If>
		</View>
	);
}
