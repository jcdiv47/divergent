// Settings: the vault, appearance, keys, models and updates.
import { FEEDS } from "../src/feeds";
import { expect, open, test } from "nsh/test";
import { agent, noSpace, state, twoBots } from "./agent";

test("Settings → Vault lists each dataset, and says why one isn't being written", async () => {
	const datasetList = [
		{ name: "spending", title: "Spending", rows: 1204, bytes: 40960, tables: [{ name: "expenses", rows: 1204 }] },
		{ name: "weight", title: "Weight", rows: 0, bytes: 8192, tables: [], problem: "days has no kg column" },
	];
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "vault" ? { location: "/tmp/vault", datasets: "/tmp/data", datasetList, files: 3, bytes: 2048 } : undefined));
	const app = await open("./everything.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-vault");
	await app.waitFor("Spending");
	await app.waitFor("1,204 rows · 40.0 KB");
	await app.waitFor("Not being written: days has no kg column");
	a.close();
});

test("on the Mac, Settings opens in its own window with the categories", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.waitFor("id:sidebar");
	// The sidebar's button is its icon alone, still named for screen readers.
	expect(app.texts()).not.toContain("Settings");
	expect(app.count("label:Settings")).toBe(1);
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	expect(app.windowIds()).toContain("settings");
	await app.waitFor("Your Devices");
	await app.press("Look and Language");
	await app.waitFor("Automatic");
});

test("Settings → Appearance changes the language at once, with its dates, and keeps the choice", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const messages = [state, { type: "thread", items: [{ kind: "user", id: "u1", text: "All clear?", source: "typed", at }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const a = agent({ deepseek: true }, messages);
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	await app.press("Look and Language");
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
	const alone = () => ({ "divergent-native": { ...agent({}, []).modules["divergent-native"], "Agent.spaceStatus": () => noSpace } });
	const next = await open("./everything.tsx", { locale: "en-US", storage: { language: "zh" }, modules: alone() });
	await next.waitFor("设置服务器");
	const english = await open("./everything.tsx", { locale: "zh-Hans-CN", storage: { language: "en" }, modules: alone() });
	await english.waitFor("Set Up a Server");
});

test("Settings → Appearance writes times on a 12-hour or a 24-hour clock, the agent's too, and keeps the choice", async () => {
	const at = (hour: number) => new Date(2026, 0, 5, hour, 5).getTime();
	const card = { type: "notice", tone: "info", title: { parts: [{ key: "schedule.daily", values: { time: { time: "15:30" } } }] }, text: "" };
	const items = [{ kind: "user", id: "u1", text: "Midnight", source: "typed", at: at(0) }, { kind: "user", id: "u2", text: "Afternoon", source: "typed", at: at(15) }, { kind: "card", id: "c3", card }];
	const messages = () => [state, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const a = agent({ deepseek: true }, messages());
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	await app.press("Look and Language");
	await app.press("24-Hour");
	await app.waitFor("Mon, Jan 5, 15:05");
	await app.waitFor("text:/Jan 5, 0?0:05$/");
	await app.waitFor("text:/15:30/");
	expect(app.storage().hours).toBe("24");
	await app.press("12-Hour");
	await app.waitFor("Mon, Jan 5, 3:05 PM");
	await app.waitFor("Mon, Jan 5, 12:05 AM");
	await app.waitFor("text:/3:30 PM/");
	a.close();

	const b = agent({ deepseek: true }, messages());
	const next = await open("./everything.tsx", { width: 1180, platform: "macos", storage: { hours: "24" }, modules: b.modules });
	await next.waitFor("Mon, Jan 5, 15:05");
	b.close();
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
	const a = agent({ deepseek: true, openrouter: true }, [modelState, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "preferences" ? null : undefined));
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Models");
	await app.waitFor("DeepSeek V4.1 Flash 1214");
	await app.press("id:tier-smart");
	await app.waitFor("Smart Model");
	// The saved setup's provider opens first, checked, with its thinking and providers; Default is not checked.
	await app.waitFor("DeepSeek · 1M context · $0.034 in · $0.60 out per 1M · thinks high · via deepinfra/fp8");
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

test("the Classifier tier's page lists a System One model with its price, which has no thinking to show", async () => {
	const jev = { provider: "openrouter", id: "typesafe/jev-1.16", name: "Jev 1.16", vendor: "TypeSafe", reasoning: false, images: true, contextWindow: 262144, cost: { input: 0.021, output: 0 }, thinking: "off", providers: [] };
	const classifying = { ...modelState, tiers: { ...modelState.tiers, classifier: { provider: "openrouter", modelId: jev.id, name: jev.name, saved: false, defaultName: jev.name } }, models: { ...modelState.models, classifier: [jev] } };
	const a = agent({ openrouter: true }, [classifying, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "preferences" ? null : undefined));
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Models");
	await app.press("id:tier-classifier");
	await app.waitFor("Classifier Model");
	await app.waitFor("TypeSafe · 262K context · $0.021 in · $0 out per 1M");
	await app.press("id:model-typesafe/jev-1.16");
	expect(a.sent.some((m) => m.includes('"type":"preferences"') && m.includes('"classifier":{"provider":"openrouter","modelId":"typesafe/jev-1.16"}'))).toBe(true);
	a.close();
});

test("Settings → Updates: a code update downloads by itself, waits, and restarts the Mac app when asked", async () => {
	const a = agent({ deepseek: true }, [{ ...state, tasks: [{ id: "t1", botId: "jarvis", role: "researcher", tier: "fast", title: "Find ferries", brief: "", status: "running", reports: [], createdAt: 1, updatedAt: 2 }] }, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	let restarts = 0;
	let offered = false;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.12.0", packages: true },
		runningPackage: null,
		checkForPackage: async () => (offered ? { version: "0.0.1", build: 2 } : null),
		checkForUpdate: async () => null,
		downloadPackage: async () => undefined,
		restartToPackage: async () => {
			restarts += 1;
		},
	};
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: { ...a.modules, "nsh/updater": updater } });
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

test("a download's progress changes only the percentage, so the button's spinner turns on", async () => {
	let finish: () => void = () => undefined;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.12.0", packages: true },
		runningPackage: null,
		checkForPackage: async () => ({ version: "0.0.2", build: 2 }),
		checkForUpdate: async () => null,
		downloadPackage: () => new Promise<void>((resolve) => (finish = resolve)),
	};
	const app = await open("./updates.tsx", { width: 1180, platform: "macos", modules: { "nsh/updater": updater } });
	await app.press("id:update-check");
	await app.waitFor("Downloading 0.0.2…");
	await app.press("id:progress");
	await app.waitFor("41%");
	const before = app.workCounts().mountItems;
	await app.press("id:progress");
	await app.waitFor("42%");
	// The percentage alone. A button built again is dozens, and its spinner starts over.
	expect(app.workCounts().mountItems - before).toBe(1);
	finish();
	await app.waitFor("0.0.2 is ready");
	await app.waitFor("id:update-restart");
});

test("a check goes on to the next feed when one can't be reached, and stops at the first that answers", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	const asked: string[] = [];
	let reachable = false;
	const updater = {
		shellInfo: { version: "0.0.1", build: 1, nshVersion: "0.12.0", packages: true },
		runningPackage: null,
		checkForPackage: async ({ url }: { url: string }) => {
			asked.push(url);
			if (!reachable) throw new Error("unreachable");
			return null;
		},
		checkForUpdate: async () => null,
	};
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: { ...a.modules, "nsh/updater": updater } });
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
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }], () => undefined, "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Updates");
	await app.waitFor("Development build");
	await app.waitFor("Updates work in the installed app.");
	a.close();
});

test("the Mac's Settings window goes back and forward through what it showed, and finds a page by what is in it", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], undefined, "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("Look and Language");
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
	// "recovery" names no category: the code is in Devices.
	await app.type("label:Search Settings", "recovery");
	await app.press("label:Devices");
	await app.waitFor("New Recovery Code…");
	expect(app.count("label:Appearance")).toBe(0);
});

test("Settings has a page for all a server takes from a device", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.waitFor("id:settings-models");
	for (const page of ["usage", "vault", "skills", "mcp", "ssh", "tools", "always"]) expect(app.count(`id:settings-${page}`)).toBe(1);
	a.close();
});

test("Settings → Skills lists the device's skills and saves a new one for every bot", async () => {
	const skills = [{ name: "ferry-check", description: "Ferry times", body: "1. Look" }];
	const a = agent({ deepseek: true }, [twoBots], (m) => {
		if (m.type === "skill-save") skills.push({ name: String(m.name), description: String(m.description), body: String(m.body) });
		return m.type === "skills" ? skills : m.type === "skill-save" ? {} : undefined;
	}, "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", height: 1200, modules: a.modules });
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
		const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
		a.location.access = access;
		const app = await open("./everything.tsx", { modules: a.modules });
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

test("Settings → Tools has what the user's devices lend: a group's switch and policy are saved with authentication", async () => {
	const lent = { ...state, served: { "0101010101010101": ["calendar_list"], gone: ["reminders_list"] }, toolGroups: { calendar: true, reminders: true } };
	const a = agent({ deepseek: true }, [lent, { type: "thread", items: [], hasEarlier: false }], (m) => (m.type === "tools-save" ? {} : undefined));
	const app = await open("./everything.tsx", { modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-tools");
	await app.waitFor("id:tools-calendar");
	expect(app.count("id:tools-reminders")).toBe(0);
	await app.press("Always Ask Me");
	await app.press("id:tools-calendar-on");
	const saved = a.sent.map((m) => JSON.parse(m)).filter((m) => m.type === "tools-save");
	expect(saved.map(({ group, on, policy, authenticated }) => [group, on, policy, authenticated])).toEqual([["calendar", undefined, "ask", true], ["calendar", false, undefined, true]]);
	a.close();
});

test("on a phone, the Settings page changes its rows with the language, not only its groups", async () => {
	const a = agent({ deepseek: true }, [state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./everything.tsx", { modules: a.modules });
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
	const a = agent({ openrouter: true, deepseek: true }, [modelState, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("./everything.tsx", { fontScale: 2, modules: a.modules });
	await app.back();
	await app.press("id:open-settings");
	await app.press("id:settings-models");
	await app.waitFor("id:tier-fast");
	const row = app.layout("id:tier-fast")!;
	expect(app.layout("id:tier-fast >> text:Qwen4 35B A3B")!.y).toBeGreaterThan(app.layout("id:tier-fast >> text:Fast")!.y);
	expect(app.layout("id:tier-fast >> text:Your bots' answers, quick lookups, routines")!.width).toBeGreaterThan(row.width / 2);
	a.close();
});

test("Photo Search on an iPhone asks first, shows how far it is, and opens a photo; a bot's search opens with its words", async () => {
	const card = { type: "photos", count: 2, device: "Ana's iPhone", deviceId: "0101010101010101", ask: { query: "receipt", also: ["invoice"] } };
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [] }, { type: "thread", items: [{ kind: "card", id: "c1", card }, { kind: "card", id: "c2", card: { ...card, device: "Sam's iPad", deviceId: "other" } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const asks: { query: string; also?: string[]; ask: boolean }[] = [];
	let allowed = false;
	native["Agent.photosPage"] = async (ask: { query: string; ask: boolean }) => {
		asks.push(ask);
		allowed ||= ask.ask;
		return allowed ? { status: "limited", looked: 40, total: 1200, photos: ask.query ? [{ id: "p1", date: Date.UTC(2026, 11, 20, 12) }, { id: "p2", date: null }] : [] } : { status: "default", looked: 0, total: 0, photos: [] };
	};
	native["Agent.photosPicture"] = async (id: string, side: number) => (id === "p1" || side < 1000 ? "aGk=" : null);
	const app = await open("../App.tsx", { platform: "ios", modules: a.modules });
	await app.waitFor("Open this on Sam's iPad to see them.");
	expect(app.count("id:photos-show")).toBe(1);
	await app.press("id:photos-show");
	await app.waitFor("id:photos-allow");
	await app.press("id:photos-allow");
	await app.waitFor("Looked at 40 of 1,200 photos. Keep the app open to go on.");
	await app.waitFor("Only the photos you chose are searched.");
	expect(asks.at(-1)!.query === "receipt" && asks.at(-1)!.also?.[0] === "invoice").toBe(true);
	await app.press("id:photo-p1");
	await app.waitFor("id:photo-preview");
	await app.press("id:photo-close");
	await app.press("id:photo-p2");
	await app.waitFor("This photo is only in iCloud. Open it in Photos first.");
	await app.press("id:photo-close");
	// Other words are the person's own search.
	await app.type("id:photos-query", " tea");
	await app.waitUntil(() => asks.at(-1)!.query === "receipt tea" && asks.at(-1)!.also === undefined);
	a.close();
});

test("Music and maps have their switches, music its choice of asking, and a playback shows as a record", async () => {
	const tools = ["music_play", "music_control", "music_now", "maps_open", "health_query"];
	const a = agent({ deepseek: true }, [{ ...state, mcp: [], ssh: [], served: { "0101010101010101": tools }, toolPolicies: {} }, { type: "thread", items: [{ kind: "card", id: "c1", card: { type: "music", action: "play", title: "So What", artist: "Miles Davis", device: "Ana's iPhone" } }, { kind: "card", id: "c2", card: { type: "music", action: "pause", device: "Pixel" } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "tools-save" ? {} : undefined), "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.waitFor("Miles Davis · Ana's iPhone");
	await app.waitFor("Paused the music");
	await app.press("id:nav-settings");
	await app.press("Tools");
	await app.waitFor("Bots open directions on the device you ask from.");
	await app.waitFor("id:tools-health-on");
	expect(app.count("text:Before playing or pausing")).toBe(1);
	expect(app.count("text:Share for Routines")).toBe(0);
	await app.press("id:tools-maps-on");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"tools-save"') && m.includes('"maps"') && m.includes('"on":false')));
	a.close();
});
