// Settings → Updates: the version that runs, whether a newer one waits, and Check for Updates.

import { platform } from "nsh";
import { Page } from "../components/Page";
import { Button, Group, Row } from "../ui";
import { canUpdate, checkForUpdates, restartIntoUpdate, runningVersion, updateState } from "../updates";

export function UpdatesPage() {
	const busy = () => updateState().step === "checking" || updateState().step === "downloading";
	const status = (): { title: string; detail?: string } => {
		const s = updateState();
		switch (s.step) {
			case "checking":
				return { title: "Checking for updates…" };
			case "downloading":
				return { title: `Downloading ${s.version}…`, detail: s.progress === null ? undefined : `${Math.round(s.progress * 100)}%` };
			case "ready":
				return { title: `${s.version} is ready`, detail: platform.desktop ? "Restart to use it now, or it starts the next time Divergent opens." : "It starts the next time Divergent opens. Close it in the app switcher to do that now." };
			case "current":
				return { title: "Divergent is up to date" };
			case "failed":
				return { title: "The check didn't finish", detail: s.message };
			default:
				return { title: "Checked automatically", detail: "Every six hours while Divergent is open" };
		}
	};
	return (
		<Page title="Updates" grouped testID="updates">
			<Group
				note={
					canUpdate()
						? `Updates download by themselves and start when Divergent does. Each is checked against Divergent's signature before it runs.${platform.desktop ? "" : " Larger ones come through TestFlight or the App Store."}`
						: "Updates work in the installed app."
				}
			>
				<Row first title="Version" value={runningVersion() ?? "Development build"} icon="info" />
				<If when={canUpdate()}>
					<Row
						title={status().title}
						detail={status().detail}
						icon={updateState().step === "failed" ? "triangle-alert" : updateState().step === "ready" ? "circle-check" : "refresh-cw"}
						iconTone={updateState().step === "failed" ? "destructive" : updateState().step === "ready" ? "success" : "muted"}
						action={
							updateState().step === "ready" ? (
								platform.desktop ? <Button label="Restart" variant="primary" size="sm" onPress={() => void restartIntoUpdate()} testID="update-restart" /> : undefined
							) : (
								<Button label="Check for Updates" size="sm" loading={busy()} onPress={() => void checkForUpdates(true)} testID="update-check" />
							)
						}
						testID="update-status"
					/>
				</If>
			</Group>
		</Page>
	);
}
