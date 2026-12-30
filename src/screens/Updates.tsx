// Settings → Updates: the version that runs, whether a newer one waits, and Check for Updates.

import { platform } from "nsh";
import { t } from "nsh/i18n";
import { Page } from "../components/Page";
import { Button } from "nsh-ui";
import { Group, Row } from "../ui";
import { canUpdate, checkForUpdates, restartIntoUpdate, runningVersion, updateState, waitsForInstall } from "../updates";

export function UpdatesPage() {
	const busy = () => updateState().step === "checking" || updateState().step === "downloading";
	const status = (): { title: string; detail?: string } => {
		const s = updateState();
		switch (s.step) {
			case "checking":
				return { title: t("updates.checking") };
			case "downloading":
				return { title: t("updates.downloading", { version: s.version }), detail: s.progress === null ? undefined : `${Math.round(s.progress * 100)}%` };
			case "ready":
				return { title: t("updates.ready", { version: s.version }), detail: t(waitsForInstall() ? "updates.readyInstall" : platform.desktop ? "updates.readyMac" : "updates.readyMobile") };
			case "current":
				return { title: t("updates.current") };
			case "failed":
				return { title: t("updates.failed"), detail: s.message };
			default:
				return { title: t("updates.idle"), detail: t("updates.idleDetail") };
		}
	};
	return (
		<Page title={t("settings.category.updates")} grouped testID="updates">
			<Group
				note={t(canUpdate() ? `updates.note.${platform.desktop ? "desktop" : platform.os === "android" ? "android" : "mobile"}` : "updates.installedOnly")}
			>
				<Row first title={t("updates.version")} value={runningVersion() ?? t("updates.development")} icon="info" />
				<If when={canUpdate()}>
					<Row
						title={status().title}
						detail={status().detail}
						icon={updateState().step === "failed" ? "triangle-alert" : updateState().step === "ready" ? "circle-check" : "refresh-cw"}
						iconTone={updateState().step === "failed" ? "destructive" : updateState().step === "ready" ? "success" : "muted"}
						action={
							updateState().step === "ready" ? (
								waitsForInstall() ? (
									<Button size="sm" onPress={() => void restartIntoUpdate()} testID="update-install">{t("updates.install")}</Button>
								) : platform.desktop ? <Button size="sm" onPress={() => void restartIntoUpdate()} testID="update-restart">{t("updates.restart")}</Button> : undefined
							) : (
								<Button variant="secondary" size="sm" loading={busy()} onPress={() => void checkForUpdates(true)} testID="update-check">{t("updates.check")}</Button>
							)
						}
						testID="update-status"
					/>
				</If>
			</Group>
		</Page>
	);
}
