// A run you leave: the phone's system stops an app that isn't on screen unless it is asked for time.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

for (const [where, platform, kind] of [["an iPhone", "ios", "phone"], ["an Android phone", "android", "android"]] as const) {
	test(`a run goes on after you leave the app on ${where}, and only a run`, async () => {
		const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined, kind);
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

test("an iPhone asks to be woken for the next routine, and no longer once there is none", async () => {
	const at = Date.now() + 8 * 3600_000;
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, refreshAt: at }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const app = await open("../App.tsx", { platform: "ios", modules: a.modules });
	await app.waitFor("id:composer");
	const asked = () => a.system.filter((call) => call.name === "refreshAt").map((call) => call.args[0]);
	await app.waitUntil(() => asked().length > 0);
	// The agent says all it knows with each change: iOS hears of a new time only.
	a.push({ ...state, refreshAt: at });
	a.push({ ...state, refreshAt: null });
	await app.waitUntil(() => asked().at(-1) === null);
	expect(asked()).toEqual([at, null]);
	a.close();
});
