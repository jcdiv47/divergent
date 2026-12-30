// Settings in Simplified Chinese has no English left.
import { expect, open, test } from "nsh/test";
import { agent, englishIn, state } from "./agent";

/** Opens Settings on a Mac in Simplified Chinese, visits each page by its label, then opens what `then` names on the last
 * one, and fails with the English left on any of them. */
async function chineseSettings(pages: string[], then: { press: string; shows: string }[] = []) {
	const own = {
		mcp: [{ id: "ha", name: "Home Assistant", kind: "http", builtin: null, url: "https://ha.local/mcp", description: "", policy: "ask", enabled: true, status: "online", toolCount: 1, hasToken: true, tools: [{ name: "lights", title: null, readOnly: true }] }],
		ssh: [{ id: "studio", alias: "studio.local", user: "sam", port: null, fingerprint: "SHA256:studio", policy: "read", rev: 1 }],
	};
	const vault = { location: "/tmp/vault", datasets: "/tmp/data", files: 3, bytes: 2048, datasetList: [{ name: "lunch", title: "Lunch", rows: 1, bytes: 512, tables: [] }] };
	const memory = { facts: [{ id: "f1", tag: "perishable", until: "2026-01-09", date: "2026-01-05", text: "Peanuts" }], revision: "1" };
	const skills = [{ name: "ferry-check", description: "Ferry times", body: "1. Look" }];
	const answers: Record<string, unknown> = { vault, memory, skills, usage: { models: { "deepseek-chat": { cost: { total: 0.01 }, input: 10, output: 5 } } } };
	const a = agent({ deepseek: true }, [{ ...state, ...own }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => answers[m.type], "mac");
	const app = await open("./everything.tsx", { width: 1180, platform: "macos", locale: "zh-Hans-CN", modules: a.modules });
	await app.press("id:nav-settings");
	await app.waitFor("id:settings-window");
	/** Names, addresses and what the user typed; and the tool groups, which the agent names (DESIGN.md "Language"). */
	const names = ["OpenAI", "OpenRouter", "DeepSeek", "deepseek-chat", "Brave Search", "Brave", "Amap", "Home Assistant", "lights", "Peanuts", "ferry-check", "Ferry times", "Ana's iPhone", "1. Look", "Lunch", "studio.local", "sam@", "Facts.md", "Open-Meteo", "Import", "Finder", "divergent-relay token", "divergent-shell", "Shell", "known_hosts", "printf", "Bash", "Bearer <token>", "Token", "token", "Option-Command-J", "Control-C", "Touch ID", "Face ID", "TestFlight", "App Store", "SHA256:studio", "SHA256", "~/.ssh/authorized_keys", "ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub", "/tmp/vault", "https://ha.local/mcp", "Studio", "Old iPad", "Android", "English"];
	const english = () => englishIn(app, names);
	const left: Record<string, string[]> = {};
	const look = (page: string) => {
		const found = english();
		if (found.length > 0) left[page] = found;
	};
	await app.waitFor("你的设备");
	look("设备");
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

test("Settings in Chinese has no English left: the assistant", () => chineseSettings(["花费", "技能"]));

test("Settings in Chinese has no English left: the Mac", () => chineseSettings(["资料库", "工具", "设备"]));

test("Settings in Chinese has no English left: the app", () => chineseSettings(["始终允许", "外观与语言", "通知", "快速提问与快捷键", "更新"]));

test("Settings in Chinese has no English left: Quick Ask and its window", () => chineseSettings(["快速提问与快捷键"], [{ press: "id:open-quick-ask", shows: "回答会显示在对话中。" }]));

test("Settings in Chinese has no English left: a model tier", () => chineseSettings(["模型"], [{ press: "id:tier-fast", shows: "快速档位的模型" }]));

test("Settings in Chinese has no English left: an MCP server", () => chineseSettings(["MCP 服务器"], [{ press: "id:mcp-ha", shows: "更改任何内容之前" }]));

test("Settings in Chinese has no English left: an SSH host", () => chineseSettings(["SSH 主机"], [{ press: "id:ssh-studio", shows: "测试连接" }]));
