// What only Android does: reminders by the system's alarms, notifications the native side shows, and a run that goes on
// after you leave the app.
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

const idle = { type: "live", live: null, busy: false, failure: null };
const empty = { type: "thread", items: [], hasEarlier: false };
const start = (shown: Record<string, unknown>) => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, shown, empty, idle], () => undefined, "android");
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
	await app.press("id:open-places");
	await app.press("id:places-settings");
	await app.waitFor("id:settings");
	a.push({ type: "open-thread", botId: "homelab" });
	await app.waitFor("label:About Homelab");
	await app.waitUntil(() => a.system.some((call) => call.name === "clearAlerts" && call.args[0] === "homelab"));
	// One from a bot that is gone opens nothing.
	a.push({ type: "open-thread", botId: "gone" });
	a.push({ ...twoBots, reminders: [] });
	await app.waitFor("label:About Homelab");
	a.close();
});

test("a run goes on after you leave the app, and only a run", async () => {
	const { a, app: opening } = start(state);
	const app = await opening;
	await app.waitFor("id:composer");
	const kept = () => a.system.filter((call) => call.name === "keepWorking").map((call) => (call.args[0] as { title: string } | null)?.title ?? null);
	await app.setLifecycle("inactive");
	await app.setLifecycle("active");
	expect(kept()).toEqual([]);
	a.push({ ...state, bots: [{ ...state.bots[0], busy: true }] });
	await app.waitFor("id:composer");
	await app.setLifecycle("inactive");
	await app.waitUntil(() => kept().length === 1);
	expect(kept()).toEqual(["Jarvis is working"]);
	// It answered: nothing is left to run for.
	a.push(state);
	await app.waitUntil(() => kept().length === 2);
	expect(kept()).toEqual(["Jarvis is working", null]);
	a.close();
});

test("Settings says what is so on Android: a new version is an APK, and no other app opens the vault", async () => {
	const { a, app: opening } = start(state);
	const app = await opening;
	await app.press("id:open-places");
	await app.press("id:places-settings");
	await app.press("id:settings-updates");
	await app.waitFor("text:/^A new version comes as an APK/");
	expect(app.layout("id:update-check")).toBe(null);
	expect(app.texts().some((text) => /TestFlight|App Store/.test(text))).toBe(false);
	await app.back();
	await app.press("id:settings-vault");
	await app.waitFor("text:/which other apps can't open/");
	expect(app.texts().some((text) => /Edit them in any app|Import folder/.test(text))).toBe(false);
	a.close();
});
