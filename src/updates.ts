// Updates of the app itself (docs/architecture/platforms.md "Updates"). A signed package of the UI's code comes first;
// on the Mac a whole new app when the change needs one. Either is downloaded by itself and waits for a restart: nothing
// changes under someone who is working. On iPhone and iPad a new app comes from TestFlight or the App Store.

import { effect, lifecycle, platform, signal, untracked } from "nsh";
import { checkForPackage, checkForUpdate, downloadPackage, downloadUpdate, installAndRestart, installOnQuit, restartToPackage, runningPackage, shellInfo } from "nsh/updater";
import { t } from "nsh/i18n";
import { deviceState } from "./agent";
import { errorText } from "./errors";
import { confirm, toast, toastError } from "./ui";

export type UpdateState =
	| { step: "idle" }
	| { step: "checking" }
	| { step: "current" }
	| { step: "downloading"; version: string; progress: number | null }
	/** Downloaded and checked. It runs from the next start. */
	| { step: "ready"; version: string; kind: "code" | "app" }
	| { step: "failed"; message: string };

const state = signal<UpdateState>({ step: "idle" });
export const updateState = () => state();

/** Only the installed app updates itself; a development run doesn't, nor an Android app, which a new APK replaces. */
export const canUpdate = () => shellInfo().packages && platform.os !== "android";

/** The version whose code runs now, as `0.0.2 (5)`; null in a development run. */
export function runningVersion(): string | null {
	const running = runningPackage() ?? shellInfo();
	return running.version ? `${running.version} (${running.build ?? 0})` : null;
}

const HOURS = 3_600_000;
const EVERY = 6 * HOURS;
let checkedAt = 0;

/** Looks for an update and downloads it. `asked`: someone chose Check for Updates, so a failure is said. */
export async function checkForUpdates(asked = false) {
	const { step } = untracked(updateState);
	if (!canUpdate() || step === "checking" || step === "downloading" || step === "ready") return;
	checkedAt = Date.now();
	state.set({ step: "checking" });
	try {
		const code = await checkForPackage();
		if (code) {
			state.set({ step: "downloading", version: code.version, progress: null });
			await downloadPackage(progressOf(code.version));
			ready(code.version, "code");
			return;
		}
		const app = platform.os === "macos" ? await checkForUpdate() : null;
		if (app?.canInstall) {
			state.set({ step: "downloading", version: app.version, progress: null });
			await downloadUpdate(progressOf(app.version));
			// Quitting installs it too, for someone who never chooses Restart.
			await installOnQuit();
			ready(app.version, "app");
			return;
		}
		state.set({ step: "current" });
	} catch (error) {
		// A check nobody asked for fails quietly: offline, or nothing published yet. The next one tries again.
		console.warn("update check", error);
		state.set(asked ? { step: "failed", message: errorText(error) } : { step: "idle" });
	}
}

const progressOf = (version: string) => (p: { received: number; total?: number | null }) =>
	state.set({ step: "downloading", version, progress: p.total ? p.received / p.total : null });

function ready(version: string, kind: "code" | "app") {
	state.set({ step: "ready", version, kind });
	// iPhone and iPad can't restart an app: the new code runs the next time it starts.
	if (platform.desktop) toast({ title: t("updates.readyToast"), description: t("updates.readyToastDetail"), action: { label: t("updates.restart"), onPress: () => void restartIntoUpdate() }, duration: 10_000 });
}

/** Restarts the Mac app into the update, asking first while the assistant works. */
export async function restartIntoUpdate() {
	const update = untracked(updateState);
	if (update.step !== "ready") return;
	const device = untracked(deviceState);
	const working = device?.bots.some((b) => b.busy) || device?.tasks.some((t) => t.status === "running" || t.status === "queued");
	if (working && !(await confirm({ title: t("updates.restartTitle"), description: t("updates.restartDetail"), action: t("updates.restart") }))) return;
	try {
		await (update.kind === "code" ? restartToPackage() : installAndRestart());
	} catch (error) {
		toastError(t("updates.startFailed"), errorText(error));
	}
}

/** Checks once the app has started, then every six hours while it is open and when it comes back after that long. */
export function startUpdates() {
	if (!canUpdate()) return;
	const due = () => {
		if (Date.now() - checkedAt >= EVERY) void checkForUpdates();
	};
	setTimeout(due, 15_000);
	setInterval(due, HOURS);
	effect(() => {
		if (lifecycle() === "active" && checkedAt > 0) untracked(due);
	});
}
