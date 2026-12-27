// Update, where this app is too old for its server and this device can bring a newer one (docs/DESIGN.md "Connection").

import { t } from "nsh/i18n";
import { spaceStatus } from "../agent";
import { Button } from "../ui";
import { canUpdate, checkForUpdates, restartIntoUpdate, updateState } from "../updates";

export function UpdateButton(props: { quiet?: boolean }) {
	const busy = () => updateState().step === "checking" || updateState().step === "downloading";
	return (
		<If when={spaceStatus().reach === "app-old" && canUpdate()}>
			<Button label={t("space.update")} size={props.quiet ? "sm" : undefined} variant={props.quiet ? "ghost" : "primary"} loading={busy()} onPress={() => void (updateState().step === "ready" ? restartIntoUpdate() : checkForUpdates(true))} testID="space-update" />
		</If>
	);
}
