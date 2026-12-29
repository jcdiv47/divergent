// What only Android does: reminders by the system's alarms, and notifications the native side shows.
import { expect, open, test } from "nsh/test";
import { installRefused } from "../src/updates";
import { agent, noSpace, state, twoBots } from "./agent";

const idle = { type: "live", live: null, busy: false, failure: null };
const empty = { type: "thread", items: [], hasEarlier: false };
const start = (shown: Record<string, unknown>) => {
	const a = agent({ deepseek: true }, [shown, empty, idle], () => undefined, "android");
	return { a, app: open("../App.tsx", { platform: "android", modules: a.modules }) };
};

test("Android gets each reminder to come with its bot, under the name its settings show", async () => {
	const reminder = { id: "r1@5", at: 5, title: "Stretch", body: "Time to stretch", botId: "jarvis" };
	const { a, app: opening } = start({ ...state, reminders: [reminder] });
	await (await opening).waitFor("id:composer");
	expect(a.system.filter((call) => call.name === "mirrorReminders").at(-1)?.args).toEqual([[reminder], "Reminders"]);
	a.close();
});

test("a pressed notification opens the Thread of its bot from any page, and what that bot showed is taken away", async () => {
	const { a, app: opening } = start(twoBots);
	const app = await opening;
	await app.back();
	await app.press("id:open-settings");
	await app.waitFor("id:settings");
	a.push({ type: "open-thread", botId: "homelab" });
	await app.waitUntil(() => app.accessibility("id:about-bot")?.label === "About Homelab");
	await app.waitUntil(() => a.system.some((call) => call.name === "clearAlerts" && call.args[0] === "homelab"));
	// One from a bot that is gone opens nothing.
	a.push({ type: "open-thread", botId: "gone" });
	a.push({ ...twoBots, reminders: [] });
	await app.waitUntil(() => app.accessibility("id:about-bot")?.label === "About Homelab");
	a.close();
});

const installed = { shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.11.0", packages: true }, runningPackage: null, checkForPackage: async () => null, downloadPackage: async () => undefined };

test("a new Android app downloads by itself and is installed when asked, which Android may refuse", async () => {
	const a = agent({ deepseek: true }, [{ ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "", status: "running", reports: [], createdAt: 1, updatedAt: 2 }] }, empty, idle], () => undefined, "android");
	let installs = 0;
	const updater = {
		...installed,
		checkForUpdate: async () => ({ version: "0.0.2", url: "", canInstall: true, shell: false }),
		downloadUpdate: async () => undefined,
		installOnQuit: async () => {
			throw new Error("only the desktop installs on quit");
		},
		installAndRestart: async () => {
			installs += 1;
			if (installs === 1) throw new Error("not granted");
		},
	};
	const app = await open("../App.tsx", { platform: "android", modules: { ...a.modules, "nsh/updater": updater } });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-updates");
	await app.press("id:update-check");
	await app.waitFor("0.0.2 is ready");
	// A running task: it asks first.
	app.onDialog((dialog) => (dialog.title === "Install now?" ? "Cancel" : null));
	await app.press("id:update-install");
	expect(installs).toBe(0);
	app.onDialog((dialog) => (dialog.title === "Install now?" ? "Install" : null));
	await app.press("id:update-install");
	await app.waitFor("The update wasn't installed");
	await app.press("id:update-install");
	await app.waitUntil(() => installs === 2);
	a.close();
});

test("Android refusing to let Divergent install apps is told from other failures", () => {
	// A faked module's errors reach the app without their code, so this is apart from the test above.
	expect(installRefused(Object.assign(new Error("no"), { code: "ERR_NSH_UPDATE_PERMISSION_REQUIRED" }))).toBe(true);
	expect(installRefused(new Error("no"))).toBe(false);
	expect(installRefused(null)).toBe(false);
});

test("Settings says what is so on Android: the system installs larger updates", async () => {
	const a = agent({ deepseek: true }, [state, empty, idle], () => undefined, "android");
	const app = await open("../App.tsx", { platform: "android", modules: { ...a.modules, "nsh/updater": { ...installed, checkForUpdate: async () => null } } });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-updates");
	await app.waitFor("text:/Android asks you to install it/");
	expect(app.texts().some((text) => /TestFlight|App Store/.test(text))).toBe(false);
	a.close();
});

test("a new Android app is offered once the device has a space, so nothing covers the welcome screen", async () => {
	const updater = { ...installed, checkForUpdate: async () => ({ version: "0.0.2", url: "", canInstall: true, shell: false }), downloadUpdate: async () => undefined };
	const offered = async (joined: boolean) => {
		const a = agent({ deepseek: true }, [state, empty, idle], () => undefined, "android");
		if (!joined) (a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceStatus"] = () => noSpace;
		const app = await open("../App.tsx", { platform: "android", clock: {}, modules: { ...a.modules, "nsh/updater": updater } });
		await app.waitFor(joined ? "id:composer" : "id:welcome");
		await app.clock!.runFor(16_000);
		const count = app.count("text:An update is ready");
		a.close();
		return count;
	};
	expect(await offered(false)).toBe(0);
	expect(await offered(true)).toBe(1);
});

test("Android doesn't stay connected while notifications are off, and takes away what was seen elsewhere", async () => {
	const { a, app: opening } = start(state);
	const app = await opening;
	const calls = (name: string) => a.system.filter((call) => call.name === name).map((call) => call.args[0]);
	await app.waitUntil(() => calls("stayConnected").at(-1) === false);
	a.push({ type: "notice", id: "n1", kind: "seen", botId: "homelab" });
	await app.waitUntil(() => calls("clearAlerts").includes("homelab") && calls("spaceNoticed").includes("n1"));
	// Nothing shows with notifications off, which is seen to as well: the space needn't send it another way.
	a.push({ type: "notice", id: "n2", kind: "answer", botId: "homelab", title: "Homelab", body: "Done." });
	await app.waitUntil(() => calls("spaceNoticed").includes("n2"));
	a.close();
});
