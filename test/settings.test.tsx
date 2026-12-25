// Settings: the vault, appearance, keys, models and updates.
import { FEEDS } from "../src/feeds";
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

test("Settings → Vault lists each dataset, and says why one isn't being written", async () => {
	const datasetList = [
		{ name: "spending", title: "Spending", rows: 1204, bytes: 40960, tables: [{ name: "expenses", rows: 1204 }] },
		{ name: "weight", title: "Weight", rows: 0, bytes: 8192, tables: [], problem: "days has no kg column" },
	];
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "vault" ? { location: "/tmp/vault", datasets: "/tmp/data", datasetList, files: 3, bytes: 2048 } : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-vault");
	await app.waitFor("Spending");
	await app.waitFor("1,204 rows · 40.0 KB");
	await app.waitFor("Not being written: days has no kg column");
	a.close();
});

test("on the Mac, Settings opens in its own window with the categories", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("id:sidebar");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	expect(app.windowIds()).toContain("settings");
	await app.waitFor("Running and Keys");
	await app.press("Appearance");
	await app.waitFor("Automatic");
});

test("Settings → Appearance changes the language at once, with its dates, and keeps the choice", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const messages = [{ type: "ready" }, state, { type: "thread", items: [{ kind: "card", id: "c1", card: { type: "routine-result", routineId: "r1", name: "Brief", text: "All clear.", at } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const a = agent({ deepseek: true }, messages);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	await app.press("Appearance");
	await app.waitFor("Language");
	await app.press("简体中文");
	await app.waitFor("语言");
	await app.waitFor("浅色");
	await app.waitFor("1月5日周一 15:05");
	expect(app.storage().language).toBe("zh");
	await app.press("English");
	await app.waitFor("Light");
	expect(app.storage().language).toBe("en");

	// The next start shows the language chosen, whatever the device's.
	const b = agent({ deepseek: false }, [{ type: "ready" }]);
	const next = await open("../App.tsx", { locale: "en-US", storage: { language: "zh" }, modules: b.modules });
	await next.waitFor("设置 Jarvis");
	const c = agent({ deepseek: false }, [{ type: "ready" }]);
	const english = await open("../App.tsx", { locale: "zh-Hans-CN", storage: { language: "en" }, modules: c.modules });
	await english.waitFor("Set Up Jarvis");
});

test("a key is added in a secure field that saves it itself", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("id:device-card");
	await app.press("id:add-brave");
	await app.waitFor("Brave key");
	// Headless runs have no native views, so the field stays empty: Save Key asks for the key instead of saving.
	await app.press("Save Key");
	await app.waitFor("Paste the key first.");
	await app.press("Cancel");
	await app.waitFor("Brave key", { state: "gone" });
	expect(a.sent.some((m) => m.includes("key"))).toBe(false);
});

test("an Android device runs its own bots: it asks for a key, says the Keystore keeps it, and offers no pairing its build can't do", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	native["Agent.start"] = { ...(native["Agent.start"] as object), platform: "android", pairs: false };
	const app = await open("../App.tsx", { platform: "android", modules: a.modules });
	await app.waitFor("Jarvis runs here, on this Android device. Choose a model provider and paste its key.");
	await app.waitFor("The key goes straight to this device's Keystore and never leaves it.");
	// The native field draws its own text, so it is given the theme's colors.
	expect(app.nativeProps("id:welcome-key")).toMatchObject({ name: "divergent.key-field", props: { color: "#000000ff", hintColor: "#6e6e73ff" } });
	expect(app.layout("id:welcome-setup-link")).toBeTruthy();
	expect(app.layout("id:welcome-connect")).toBe(null);
	a.close();
});

test("the first key starts Jarvis: the secure field saves it itself and only says how that went", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }], (m) => (m.type === "setup" ? null : undefined));
	const app = await open("../App.tsx", { modules: a.modules });
	await app.waitFor("id:welcome-key");
	expect(app.nativeProps("id:welcome-key")).toMatchObject({ name: "divergent.key-field", props: { service: "deepseek", label: "DeepSeek API key" } });
	// The native view's own events, which a headless run plays: it holds something, then the Keychain answers.
	await app.nativeEvent("id:welcome-key", "filled", { filled: true });
	await app.press("id:start-jarvis");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"setup"')));
	await app.nativeEvent("id:welcome-key", "failed", { message: "The Keychain refused the key" });
	await app.waitFor("The Keychain refused the key");
	await app.press("id:start-jarvis");
	await app.waitFor("The Keychain refused the key", { state: "gone" });
	await app.waitUntil(() => a.sent.filter((m) => m.includes('"type":"setup"')).length === 2);
	await app.nativeEvent("id:welcome-key", "saved", { service: "deepseek" });
	a.close();
});

const flash1214 = { provider: "openrouter", id: "deepseek/deepseek-v4.1-flash-1214", name: "DeepSeek V4.1 Flash 1214", vendor: "DeepSeek", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.034, output: 0.6 } };

const modelState = {
	...state,
	keyed: ["openrouter", "deepseek"],
	tiers: {
		fast: { provider: "openrouter", modelId: "qwen/qwen4-35b-a3b", name: "Qwen4 35B A3B", saved: false, defaultName: "Qwen4 35B A3B" },
		smart: { provider: "openrouter", modelId: "deepseek/deepseek-v4.1-flash-1214", name: "DeepSeek V4.1 Flash 1214", saved: true, defaultName: "DeepSeek Flash Latest" },
		cheap: null,
		classifier: null,
	},
	models: {
		fast: [
			{ provider: "openrouter", id: "qwen/qwen4-35b-a3b", name: "Qwen4 35B A3B", vendor: "Qwen", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.02, output: 0.15 }, thinking: "low", providers: [] },
			{ ...flash1214, thinking: "low", providers: ["fireworks/spot", "primeintellect"] },
		],
		smart: [
			{ provider: "openrouter", id: "~deepseek/deepseek-flash-latest", name: "DeepSeek Flash Latest", vendor: "DeepSeek", reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.034, output: 0.6 }, thinking: "high", providers: [] },
			{ ...flash1214, thinking: "high", providers: ["deepinfra/fp8"] },
			{ provider: "deepseek", id: "deepseek-flash", name: "DeepSeek V4.1 Flash", vendor: null, reasoning: true, images: true, contextWindow: 1048576, cost: { input: 0.15, output: 0.6 }, thinking: "high", providers: [] },
		],
		cheap: [],
		classifier: [],
	},
};

test("a tier's model page lists what the tier offers from one provider at a time, searches within it, and saves a choice at once", async () => {
	const a = agent({ deepseek: true, openrouter: true }, [{ type: "ready" }, modelState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "preferences" ? null : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Models");
	await app.waitFor("DeepSeek V4.1 Flash 1214");
	await app.press("id:tier-smart");
	await app.waitFor("Smart Model");
	// The saved setup's provider opens first, checked, with its thinking and providers; Default is not checked.
	await app.waitFor("DeepSeek · 1M context · $0.034 in · $0.6 out per 1M · thinks high · via deepinfra/fp8");
	expect(app.accessibility("id:model-deepseek/deepseek-v4.1-flash-1214")?.selected).toBe(true);
	expect(app.accessibility("id:tier-default")?.selected).toBe(false);
	// Only this tier's setups: Fast's Qwen is not offered here.
	await app.waitFor("id:model-qwen/qwen4-35b-a3b", { state: "gone" });
	// Search narrows within the provider.
	await app.type("id:model-search", "latest");
	await app.waitFor("id:model-deepseek/deepseek-v4.1-flash-1214", { state: "gone" });
	await app.press("id:model-~deepseek/deepseek-flash-latest");
	const chosen = a.sent.find((m) => m.includes('"type":"preferences"') && m.includes("~deepseek/deepseek-flash-latest"));
	expect(chosen !== undefined && chosen.includes('"smart":{"provider":"openrouter"')).toBe(true);
	await app.type("id:model-search", "nothing like this");
	await app.waitFor("No matching models");
	// Another provider shows only its own setups; the search starts over.
	await app.press("DeepSeek");
	await app.waitFor("id:model-deepseek-flash");
	await app.waitFor("id:model-deepseek/deepseek-v4.1-flash-1214", { state: "gone" });
	await app.press("id:tier-default");
	expect(a.sent.some((m) => m.includes('"type":"preferences"') && m.includes('"smart":null'))).toBe(true);
	a.close();
});

test("Settings → Updates: a code update downloads by itself, waits, and restarts the Mac app when asked", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "", status: "running", reports: [], createdAt: 1, updatedAt: 2 }] }, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	let restarts = 0;
	let offered = false;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.11.0", packages: true },
		runningPackage: null,
		checkForPackage: async () => (offered ? { version: "0.0.1", build: 2 } : null),
		checkForUpdate: async () => null,
		downloadPackage: async () => undefined,
		restartToPackage: async () => {
			restarts += 1;
		},
	};
	const app = await open("../App.tsx", { platform: "macos", modules: { ...a.modules, "nsh/updater": updater } });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.waitFor("0.0.1 (1)");
	await app.press("id:update-check");
	await app.waitFor("Divergent is up to date");
	offered = true;
	await app.press("id:update-check");
	await app.waitFor("0.0.1 is ready");
	// A running task: it asks first.
	app.onDialog((dialog) => (dialog.title === "Restart now?" ? "Cancel" : null));
	await app.press("id:update-restart");
	expect(restarts).toBe(0);
	app.onDialog((dialog) => (dialog.title === "Restart now?" ? "Restart" : null));
	await app.press("id:update-restart");
	await app.waitUntil(() => restarts === 1);
	a.close();
});

test("a check goes on to the next feed when one can't be reached, and stops at the first that answers", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	const asked: string[] = [];
	let reachable = false;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.11.0", packages: true },
		runningPackage: null,
		checkForPackage: async ({ url }: { url: string }) => {
			asked.push(url);
			if (!reachable) throw new Error("unreachable");
			return null;
		},
		checkForUpdate: async () => null,
	};
	const app = await open("../App.tsx", { platform: "macos", modules: { ...a.modules, "nsh/updater": updater } });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.press("id:update-check");
	await app.waitFor("The check didn't finish");
	expect(asked).toEqual([...FEEDS]);
	reachable = true;
	await app.press("id:update-check");
	await app.waitFor("Divergent is up to date");
	expect(asked).toEqual([...FEEDS, FEEDS[0]!]);
	a.close();
});

test("a development run doesn't update itself, and Settings says so", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.waitFor("Development build");
	await app.waitFor("Updates work in the installed app.");
	a.close();
});

test("the Mac's Settings window goes back and forward through what it showed, and finds a page by what is in it", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], undefined, "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.waitFor("Model Keys");
	await app.press("Appearance");
	await app.waitFor("Automatic");
	await app.press("Models");
	await app.press("id:tier-fast");
	await app.waitFor("id:model-tier");
	await app.press("Back");
	await app.waitFor("id:tier-fast");
	await app.press("Back");
	await app.waitFor("Automatic");
	await app.press("Forward");
	await app.waitFor("id:tier-fast");
	// "OpenAI" names no category: its key is in Running and Keys.
	await app.type("label:Search Settings", "openai");
	await app.press("label:Running and Keys");
	await app.waitFor("Model Keys");
	expect(app.count("label:Appearance")).toBe(0);
});

test("Settings → Skills lists the device's skills and saves a new one for every bot", async () => {
	const skills = [{ name: "ferry-check", description: "Ferry times", body: "1. Look" }];
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots], (m) => {
		if (m.type === "skill-save") skills.push({ name: String(m.name), description: String(m.description), body: String(m.body) });
		return m.type === "skills" ? skills : m.type === "skill-save" ? {} : undefined;
	}, "mac");
	const app = await open("../App.tsx", { platform: "macos", height: 1200, modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Skills");
	await app.waitFor("id:skill-ferry-check");
	await app.press("id:new-skill");
	await app.type("id:skill-name", "backup");
	await app.type("id:skill-steps", "Run it");
	await app.press("id:skill-save");
	await app.waitFor("id:skill-backup");
	// It is the device's, not sent for any one bot.
	expect(a.sent.some((m) => m.includes('"skill-save"') && !m.includes("bot-request"))).toBe(true);
	a.close();
});

test("Settings shows what the system lets the app know of the location, and has no home area to type", async () => {
	for (const [access, value, detail] of [["default", "Ask", "The first request about where you are asks you"], ["granted", "Allowed", "Read only when a request needs it"], ["denied", "Off", "Off for Divergent, so your assistant asks which city"], ["unavailable", "Unavailable", null]] as const) {
		const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
		a.location.access = access;
		const app = await open("../App.tsx", { modules: a.modules });
		await app.back();
		await app.press("id:open-settings");
		await app.press("id:settings-tools");
		await app.waitFor("id:location-row");
		await app.waitFor(value);
		if (detail) await app.waitFor(detail);
		expect(app.count("id:location-settings")).toBe(access === "denied" ? 1 : 0);
		expect(app.count("Home Area")).toBe(0);
		a.close();
	}
});

test("on a phone, the Settings page changes its rows with the language, not only its groups", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-appearance");
	await app.press("简体中文");
	await app.back();
	await app.waitFor("通用");
	await app.waitFor("模型");
	expect(app.count("text:Models")).toBe(0);
	a.close();
});

test("with very large text, a row's value goes under its words instead of squeezing them", async () => {
	const a = agent({ openrouter: true, deepseek: true }, [{ type: "ready" }, modelState, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { fontScale: 2, modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-models");
	await app.waitFor("id:tier-fast");
	const row = app.layout("id:tier-fast")!;
	expect(app.layout("id:tier-fast >> text:Qwen4 35B A3B")!.y).toBeGreaterThan(app.layout("id:tier-fast >> text:Fast")!.y);
	expect(app.layout("id:tier-fast >> text:Your bots' answers, quick lookups, routines")!.width).toBeGreaterThan(row.width / 2);
	a.close();
});
