// Updates of the app itself (docs/architecture/platforms.md "Updates"). A signed package of the UI's code comes first;
// on the Mac and Android a whole new app when the change needs one. Either is downloaded by itself and waits, for a restart
// or, for a new Android app, for Install: nothing changes under someone who is working. On iPhone and iPad a new app comes
// from TestFlight or the App Store.

import { computed, effect, lifecycle, platform, signal, untracked } from "nsh";
import { checkForPackage, checkForUpdate, downloadPackage, downloadUpdate, installAndRestart, installOnQuit, restartToPackage, runningPackage, shellInfo } from "nsh/updater";
import { t } from "nsh/i18n";
import { inSpace, spaceView } from "./agent";
import { errorText } from "./errors";
import { FEEDS } from "./feeds";
import { toast } from "nsh-ui";
import { confirm, toastError } from "./ui";

export type UpdateState =
	| { step: "idle" }
	| { step: "checking" }
	| { step: "current" }
	| { step: "downloading"; version: string; progress: number | null }
	/** Downloaded and checked. It runs from the next start; a new Android app once it is installed. */
	| { step: "ready"; version: string; kind: "code" | "app" }
	| { step: "failed"; message: string };

const state = signal<UpdateState>({ step: "idle" });
export const updateState = () => state();

/** Whether it looks for an update or downloads one. Computed, as `updateReady` is, so it changes only with the answer and
 * not with each step of the download's progress: what is built from it stays, and a button's spinner turns on. */
export const updating = computed(() => state().step === "checking" || state().step === "downloading");

/** Whether an update waits for its restart or its install. */
export const updateReady = computed(() => state().step === "ready");

/** Only the installed app updates itself; a development run doesn't. */
export const canUpdate = () => shellInfo().packages;

/** Whether what waits is an Android app, which the system's installer puts in place when asked. */
export const waitsForInstall = () => {
	const s = state();
	return platform.os === "android" && s.step === "ready" && s.kind === "app";
};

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
	let failure: unknown;
	for (const feed of FEEDS) {
		state.set({ step: "checking" });
		try {
			if (!(await updateFrom(feed))) state.set({ step: "current" });
			return;
		} catch (error) {
			console.warn("update check", feed, error);
			failure = error;
		}
	}
	// A check nobody asked for fails quietly: offline, or nothing published yet. The next one tries again.
	state.set(asked ? { step: "failed", message: errorText(failure) } : { step: "idle" });
}

/** Downloads what a feed has for this app, if anything. */
async function updateFrom(url: string): Promise<boolean> {
	const code = await checkForPackage({ url });
	if (code) {
		state.set({ step: "downloading", version: code.version, progress: null });
		await downloadPackage(progressOf(code.version));
		ready(code.version, "code");
		return true;
	}
	const app = platform.os === "macos" || platform.os === "android" ? await checkForUpdate({ url }) : null;
	if (!app?.canInstall) return false;
	state.set({ step: "downloading", version: app.version, progress: null });
	await downloadUpdate(progressOf(app.version));
	// Quitting the Mac app installs it too, for someone who never chooses Restart.
	if (platform.desktop) await installOnQuit();
	ready(app.version, "app");
	return true;
}

/** What takes the progress of a version's download. */
export const progressOf = (version: string) => (p: { received: number; total?: number | null }) =>
	state.set({ step: "downloading", version, progress: p.total ? p.received / p.total : null });

function ready(version: string, kind: "code" | "app") {
	state.set({ step: "ready", version, kind });
}

/** Says once that an update is ready. A phone can't restart an app: there the new code runs the next time it starts. */
async function tell() {
	const install = untracked(waitsForInstall);
	if (!install && !platform.desktop) return;
	const { action } = await toast(t("updates.readyToast"), {
		description: t(install ? "updates.readyInstall" : "updates.readyToastDetail"),
		action: { id: "go", label: t(install ? "updates.install" : "updates.restart") },
		duration: 10_000,
	});
	if (action === "go") void restartIntoUpdate();
}

/** Whether Android doesn't let Divergent install apps yet. The download stays, so Install can be chosen again. */
export const installRefused = (error: unknown) => (error as { code?: string } | null)?.code === "ERR_NSH_UPDATE_PERMISSION_REQUIRED";

/** Restarts the Mac app into the update, or opens Android's installer, asking first while the assistant works. */
export async function restartIntoUpdate() {
	const update = untracked(updateState);
	if (update.step !== "ready") return;
	const device = untracked(spaceView);
	const working = device?.bots.some((b) => b.busy) || device?.tasks.some((t) => t.status === "running" || t.status === "queued");
	const install = untracked(waitsForInstall);
	const question = install
		? { title: t("updates.installTitle"), description: t("updates.installDetail"), action: t("updates.install") }
		: { title: t("updates.restartTitle"), description: t("updates.restartDetail"), action: t("updates.restart") };
	if (working && !(await confirm(question))) return;
	try {
		await (update.kind === "code" ? restartToPackage() : installAndRestart());
	} catch (error) {
		toastError(t(install ? "updates.installFailed" : "updates.startFailed"), installRefused(error) ? t("updates.installRefused") : errorText(error));
	}
}

/** Checks once the app has started, then every six hours while it is open and when it comes back after that long. */
export function startUpdates() {
	if (!canUpdate()) return;
	const due = () => {
		if (Date.now() - checkedAt >= EVERY) void checkForUpdates();
	};
	// Not over the welcome screen, whose buttons it would cover.
	let told = false;
	effect(() => {
		if (told || updateState().step !== "ready" || !inSpace()) return;
		told = true;
		untracked(tell);
	});
	setTimeout(due, 15_000);
	setInterval(due, HOURS);
	effect(() => {
		if (lifecycle() === "active" && checkedAt > 0) untracked(due);
	});
}
