// A run you leave: the phone's system stops an app that isn't on screen unless it is asked for time.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

for (const [where, platform, kind] of [["an iPhone", "ios", "phone"], ["an Android phone", "android", "android"]] as const) {
	test(`a run goes on after you leave the app on ${where}, and only a run`, async () => {
		const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, kind);
		const app = await open("../App.tsx", { platform, modules: a.modules });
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
}

test("an iPhone asks Apple for nothing until notifications are on, and takes away what was seen", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, "phone");
	const app = await open("../App.tsx", { platform: "ios", modules: a.modules });
	await app.waitFor("id:composer");
	const calls = (name: string) => a.system.filter((call) => call.name === name).map((call) => call.args[0]);
	// Asked for nothing before you turned them on. It says so again when the space's status comes after the permission.
	await app.waitUntil(() => calls("stayConnected").length > 0);
	expect(calls("stayConnected").filter((on) => on !== false)).toEqual([]);
	// The Thread on screen, and what another device has seen.
	await app.waitUntil(() => calls("clearAlerts").includes("jarvis"));
	a.push({ type: "notice", id: "seen-homelab", kind: "seen", botId: "homelab" });
	await app.waitUntil(() => calls("clearAlerts").includes("homelab") && calls("spaceNoticed").includes("seen-homelab"));
	// The app keeps its tunnel: iOS stops it by itself.
	await app.setLifecycle("inactive");
	expect(calls("spaceRest")).toEqual([]);
	a.close();
});
