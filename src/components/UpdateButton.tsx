// Update, where this app is too old for its server and this device can bring a newer one (docs/DESIGN.md "Connection").

import { t } from "nsh/i18n";
import { spaceStatus } from "../agent";
import { Button } from "nsh-ui";
import { canUpdate, checkForUpdates, restartIntoUpdate, updateReady, updating } from "../updates";

export function UpdateButton(props: { quiet?: boolean }) {
	return (
		<If when={spaceStatus().reach === "app-old" && canUpdate()}>
			<Button variant={props.quiet ? "ghost" : "default"} size={props.quiet ? "sm" : undefined} loading={updating()} onPress={() => void (updateReady() ? restartIntoUpdate() : checkForUpdates(true))} testID="space-update">{t("space.update")}</Button>
		</If>
	);
}
