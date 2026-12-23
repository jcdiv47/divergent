// Settings in Simplified Chinese has no English left.
import { expect, open, test } from "nsh/test";
import { agent, englishIn, state } from "./agent";

/** Opens Settings on a Mac in Simplified Chinese, visits each page by its label, then opens what `then` names on the last
 * one, and fails with the English left on any of them. */
async function chineseSettings(pages: string[], then: { press: string; shows: string }[] = []) {
	const own = {
		mcp: [{ id: "ha", name: "Home Assistant", kind: "http", builtin: null, url: "https://ha.local/mcp", description: "", policy: "ask", enabled: true, status: "online", toolCount: 1, hasToken: true, tools: [{ name: "lights", title: null, readOnly: true }] }],
		ssh: [{ id: "studio", alias: "studio.local", user: "sam", policy: "read", rev: 1 }],
	};
	const vault = { location: "/tmp/vault", datasets: "/tmp/data", files: 3, bytes: 2048, datasetList: [{ name: "lunch", title: "Lunch", rows: 1, bytes: 512, tables: [] }] };
	const memory = { facts: [{ id: "f1", tag: "perishable", until: "2026-01-09", date: "2026-01-05", text: "Peanuts" }], directions: "", revision: "1", skills: [] };
	const answers: Record<string, unknown> = { vault, memory, usage: { models: { "deepseek-chat": { cost: { total: 0.01 }, input: 10, output: 5 } } } };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, ...own }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => answers[m.type], "mac");
	const app = await open("../App.tsx", { platform: "macos", locale: "zh-Hans-CN", modules: a.modules });
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	/** Names, addresses and what the user typed; and the tool groups, which the agent names (DESIGN.md "Language"). */
	const names = [...state.accessGroups.flatMap((g) => [g.title, g.detail]), "OpenAI", "OpenRouter", "DeepSeek", "deepseek-chat", "Brave Search", "Brave", "Amap", "Home Assistant", "lights", "Peanuts", "Lunch", "studio.local", "sam@", "Facts.md", "Directions.md", "Open-Meteo", "Import", "Finder", "divergent-relay token", "divergent-shell", "Webhook", "Shell", "known_hosts", "printf", "Bash", "Bearer <token>", "Token", "token", "Option-Command-J", "Control-C", "Touch ID", "Face ID", "TestFlight", "App Store", "SHA256", "/tmp/vault", "https://ha.local/mcp", "Studio", "Old iPad", "Android", "English"];
	const english = () => englishIn(app, names);
	const left: Record<string, string[]> = {};
	const look = (page: string) => {
		const found = english();
		if (found.length > 0) left[page] = found;
	};
	await app.waitFor("模型密钥");
	look("运行与密钥");
	for (const page of pages) {
		await app.press(`label:${page}`);
		look(page);
	}
	for (const { press, shows } of then) {
		await app.press(press);
		await app.waitFor(shows);
		look(press);
	}
	a.close();
	expect(left).toEqual({});
}

test("Settings in Chinese has no English left: the assistant", () => chineseSettings(["指令", "记忆", "用量与预算"]));

test("Settings in Chinese has no English left: bots", () => chineseSettings(["机器人"], [{ press: "id:new-room", shows: "创建讨论组" }, { press: "id:new-bot", shows: "创建机器人" }]));

test("Settings in Chinese has no English left: the Mac", () => chineseSettings(["资料库", "备份", "这台 Mac 的工具", "设备"], [{ press: "id:kit-make", shows: "制作配置包" }]));

test("Settings in Chinese has no English left: the app", () => chineseSettings(["始终允许", "外观", "通知", "快速提问与快捷键", "更新", "Webhook"]));

test("Settings in Chinese has no English left: Quick Ask and its window", () => chineseSettings(["快速提问与快捷键"], [{ press: "id:open-quick-ask", shows: "回答会显示在对话中。" }]));

test("Settings in Chinese has no English left: a model tier", () => chineseSettings(["个性与模型"], [{ press: "id:tier-fast", shows: "快速档位的模型" }]));

test("Settings in Chinese has no English left: an MCP server", () => chineseSettings(["MCP 服务器"], [{ press: "id:mcp-ha", shows: "写入策略" }]));

test("Settings in Chinese has no English left: an SSH host", () => chineseSettings(["SSH 主机"], [{ press: "id:ssh-studio", shows: "测试连接" }]));
