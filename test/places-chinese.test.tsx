// Places in Simplified Chinese have no English left.
import { expect, open, test } from "nsh/test";
import { chineseAgent, englishIn, inChinese, state } from "./agent";

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	const notes = [{ id: "n1", title: "渡轮", tags: ["旅行"], mtime: Date.now() - 120_000, excerpt: "", version: "1" }];
	const answers = (m: { type: string }) => (m.type === "notes" ? notes : m.type === "note" ? { title: "渡轮", body: "正文", tags: [], version: "1" } : m.type === "task-transcript" ? [{ kind: "user", id: "1", text: "说明" }, { kind: "answer", id: "2", text: "找到了", steps: [{ label: "查询" }] }, { kind: "card", id: "3" }] : m.type === "search" ? ((m as { query?: string }).query === "你" ? [{ entryId: 1, text: "你好", role: "user" }] : []) : m.type === "library" ? { links: [{ url: "https://ferries.example/times", title: "渡轮时刻表", at: Date.now(), entry: 1, mine: false }], starred: [] } : undefined);
	const start = async () => {
		const a = chineseAgent({}, kind, answers);
		const app = await open("./everything.tsx", { ...inChinese, platform, ...(kind === "mac" && { width: 1180 }), modules: a.modules });
		await app.waitFor("告诉 Jarvis 你需要什么帮助。");
		const go = async (place: string) => {
			if (kind === "mac") return app.press(`id:nav-${place}`);
			await app.press("id:about-bot");
			await app.waitFor("id:place-board");
			expect(englishIn(app)).toEqual([]);
			await app.press(`id:place-${place}`);
		};
		return { a, app, go };
	};

	test(`the Board in Chinese on ${where} has no English left`, async () => {
		const { a, app, go } = await start();
		await go("board");
		await app.press("id:board-archived");
		await app.waitFor("已归档 · 三件");
		expect(englishIn(app)).toEqual([]);
		// A phone shows the system's own menu, which a headless run has none of.
		if (kind === "mac") {
			await app.rightClick("id:tile-1");
			await app.waitFor("取消置顶");
			expect(englishIn(app)).toEqual([]);
			await app.keyboard.press("Escape");
		}
		await app.press("id:board-edit-toggle");
		await app.waitFor("看板上");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Tasks in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		await go("tasks");
		// The title of a group says how its tasks stand; the ones that ended say it each.
		await app.waitFor("等你处理");
		await app.waitFor("已停止");
		expect(englishIn(app)).toEqual([]);
		await app.press("text:查渡轮1");
		await app.waitFor("执行记录");
		await app.waitFor("找到了");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Routines and Notes in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		await go("routines");
		await app.waitFor("id:routine-on-1");
		if (kind === "mac") {
			await app.press("id:routine-more-1");
			await app.waitFor("立即测试");
			expect(englishIn(app)).toEqual([]);
			await app.press("编辑");
			await app.waitFor("说明");
			expect(englishIn(app)).toEqual([]);
		} else {
			await app.back();
			await app.back();
		}
		await go("notes");
		await app.waitFor("渡轮");
		expect(englishIn(app)).toEqual([]);
		await app.press("text:渡轮");
		await app.waitFor("正文");
		expect(englishIn(app)).toEqual([]);
		await app.press("label:编辑笔记");
		await app.waitFor("保存笔记");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`the Library in Chinese on ${where} has no English left`, async () => {
		const { a, app, go } = await start();
		await go("library");
		await app.waitFor("渡轮时刻表");
		expect(englishIn(app, ["ferries.example"])).toEqual([]);
		await app.press("id:library-kind-starred");
		await app.waitFor("还没有加星标的内容");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Search in Chinese on ${where} has no English left`, async () => {
		const { a, app, go } = await start();
		if (kind === "mac") await go("search");
		else {
			await app.back();
			await app.press("id:open-search");
		}
		await app.waitFor(kind === "mac" ? "查找任何内容" : "最近");
		expect(englishIn(app)).toEqual([]);
		await app.type("label:搜索全部内容", "你");
		await app.waitFor("你发给 管家");
		expect(englishIn(app)).toEqual([]);
		// One of each kind: "家务" is a room, "简报" a routine, "渡轮" a task and a note, "行李" a page.
		for (const [words, found] of [["家务", "id:result-room-r1"], ["简报", "id:result-routine-1"], ["渡轮", "id:result-note-home-n1"], ["行李", "id:result-page-1"], ["找不到", "没有匹配结果"]] as const) {
			await app.clear("id:search-field");
			await app.type("id:search-field", words);
			await app.waitFor(found);
			expect(englishIn(app)).toEqual([]);
		}
		a.close();
	});

	test(`the list of bots and a bot's page in Chinese on ${where} have no English left`, async () => {
		const at = Date.now() - 60_000;
		const listed = [
			{ ...state.bots[0], at, last: { at, text: "明天有雨。", mine: false }, unread: true },
			{ ...state.bots[0], id: "home", name: "管家", folder: "home", at: at - 86_400_000, last: { at: at - 86_400_000, text: "谢谢", mine: true }, handoffs: true },
		];
		const memory = { facts: [{ id: "f1", tag: "perishable", until: "2026-01-09", date: "2026-01-05", text: "花生" }], revision: "1" };
		const names = ["Facts.md"];
		const a = chineseAgent({ state: { bots: listed, primary: "home" } }, kind, (m) => (m.type === "memory" ? memory : undefined));
		const app = await open("./everything.tsx", { ...inChinese, platform, ...(kind === "mac" && { width: 1180 }), modules: a.modules });
		if (kind === "phone") await app.back();
		await app.waitFor("你：谢谢");
		await app.waitFor("明天有雨。");
		expect(englishIn(app)).toEqual([]);
		if (kind === "mac") {
			await app.rightClick("id:bot-jarvis");
			await app.waitFor("设为主要机器人");
			expect(englishIn(app)).toEqual([]);
			await app.keyboard.press("escape");
			await app.rightClick("id:bot-home");
			await app.press("id:menu-about");
		} else {
			await app.press("id:bot-home");
			await app.press("id:about-bot");
		}
		await app.waitFor("1 条记忆");
		expect(englishIn(app, names)).toEqual([]);
		await app.press("id:bot-memory");
		await app.waitFor("记忆条目 · 管家");
		expect(englishIn(app, names)).toEqual([]);
		if (kind === "mac") await app.press("label:返回");
		else await app.back();
		await app.press("id:bot-edit");
		await app.waitFor("编辑 管家");
		expect(englishIn(app, names)).toEqual([]);
		a.close();
	});

	test(`a room and a new one in Chinese on ${where} have no English left`, async () => {
		const a = chineseAgent({}, kind, (m) => (m.type === "room" ? { messages: [], hasEarlier: false } : undefined));
		const app = await open("./everything.tsx", { ...inChinese, platform, ...(kind === "mac" && { width: 1180 }), modules: a.modules });
		if (kind === "phone") await app.back();
		await app.press("id:room-r1");
		await app.waitFor("第 2 轮 · 管家 正在回答");
		expect(englishIn(app)).toEqual([]);
		if (kind === "phone") await app.back();
		await app.press("id:add");
		await app.press("id:new-room");
		await app.waitFor("创建讨论组");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});
}
