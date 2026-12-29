// Settings → AI Service: the steps that connect one, the page of a saved key, and the way there from an empty Thread.
import { expect, open, test } from "nsh/test";
import { agent, chineseAgent, englishIn, inChinese, inSpace, state } from "./agent";

const none = { ...state, keyed: [] };
const quiet = [{ type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];

test("with no service connected, an empty Thread leads to AI Service, and a key saved there shows as connected", async () => {
	const a = agent({}, [none, ...quiet]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:connect-ai-service");
	await app.waitFor("Choose an AI Service");
	await app.waitFor("Recommended");
	await app.press("id:ai-openrouter");
	await app.waitFor("Connect OpenRouter");
	// Nothing to check before something was pasted.
	expect(app.accessibility("id:ai-check")?.disabled).toBe(true);
	// The space says so once it has the key.
	a.push({ ...none, keyed: ["openrouter"] });
	await app.waitFor("id:ai-connected");
	await app.waitFor("id:ai-remove");
	await app.back();
	await app.waitFor("Add Another");
	expect(a.sent.some((m) => m.includes("secret"))).toBe(false);
	a.close();
});

test("a key is removed after a question, by the native side", async () => {
	const removed: string[] = [];
	const a = agent({}, [state, ...quiet]);
	const native = { ...a.modules["divergent-native"], "Agent.spaceRemoveKey": async (service: string) => removed.push(service) > 0 };
	const app = await open("../App.tsx", { width: 1180, platform: "macos", modules: { "divergent-native": native } });
	const asked: string[] = [];
	app.onDialog((dialog) => {
		asked.push(dialog.title ?? "");
		return "Remove";
	});
	await app.press("id:nav-settings");
	await app.press("AI Service");
	await app.press("id:ai-deepseek");
	await app.press("id:ai-replace");
	await app.waitFor("Connect DeepSeek");
	await app.press("id:ai-keep");
	await app.press("id:ai-remove");
	await app.waitFor("DeepSeek key removed");
	expect({ asked, removed }).toEqual({ asked: ["Remove the DeepSeek key?"], removed: ["deepseek"] });
	a.close();
});

test("without the space, a key can't be changed", async () => {
	const a = agent({}, [state, ...quiet]);
	const app = await open("../App.tsx", { width: 1180, platform: "macos", modules: a.modules });
	await app.press("id:nav-settings");
	await app.press("AI Service");
	await app.press("id:ai-deepseek");
	await app.waitFor("id:ai-remove");
	a.push({ type: "space-status", status: { ...inSpace, reach: "unreachable" } });
	await app.waitFor("id:ai-away");
	await app.waitFor("id:ai-remove", { state: "gone" });
	a.close();
});

test("AI Service in Chinese has no English left", async () => {
	const a = chineseAgent({ state: { keyed: ["deepseek"] } }, "mac");
	const app = await open("../App.tsx", { ...inChinese, width: 1180, platform: "macos", modules: a.modules });
	const names = ["DeepSeek", "OpenRouter", "OpenAI", "ChatGPT", "sk-or-…", "sk-…"];
	await app.press("id:nav-settings");
	await app.press("AI 服务");
	await app.waitFor("再添加一个");
	const left = englishIn(app, names);
	await app.press("id:ai-openai");
	await app.waitFor("连接 OpenAI");
	expect([...left, ...englishIn(app, names)]).toEqual([]);
	a.close();
});
