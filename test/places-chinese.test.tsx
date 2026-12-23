// Places in Simplified Chinese have no English left.
import { expect, open, test } from "nsh/test";
import { chineseAgent, englishIn, inChinese } from "./agent";

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	const notes = [{ id: "n1", title: "渡轮", tags: ["旅行"], mtime: Date.now() - 120_000, excerpt: "", version: "1" }];
	const answers = (m: { type: string }) => (m.type === "notes" ? notes : m.type === "note" ? { title: "渡轮", body: "正文", tags: [], version: "1" } : m.type === "task-transcript" ? [{ kind: "user", id: "1", text: "说明" }, { kind: "answer", id: "2", text: "找到了", steps: [{ label: "查询" }] }, { kind: "card", id: "3" }] : m.type === "search" ? [{ entryId: 1, text: "你好", role: "user" }] : undefined);
	const start = async () => {
		const a = chineseAgent({}, kind, answers);
		const app = await open("../App.tsx", { ...inChinese, platform, modules: a.modules });
		await app.waitFor("有什么可以帮你？");
		const go = async (place: string) => {
			if (kind === "mac") return app.press(`id:nav-${place}`);
			await app.press("id:open-places");
			await app.wait(50);
			expect(englishIn(app)).toEqual([]);
			await app.press(`id:${place === "search" ? "places-search" : `place-${place}`}`);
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
		} else await app.back();
		await go("notes");
		await app.waitFor("渡轮");
		expect(englishIn(app)).toEqual([]);
		await app.press("text:渡轮");
		await app.waitFor("保存笔记");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});

	test(`Search and the bot menu in Chinese on ${where} have no English left`, async () => {
		const { a, app, go } = await start();
		if (kind === "mac") {
			await app.press("id:bot-card");
			await app.waitFor("管理机器人…");
			expect(englishIn(app)).toEqual([]);
			await app.press("id:room-r1");
			await app.waitFor("第 2 轮 · 管家 正在回答");
			expect(englishIn(app)).toEqual([]);
		}
		await go("search");
		await app.type("label:搜索此对话", "你");
		await app.waitFor("你好");
		expect(englishIn(app)).toEqual([]);
		a.close();
	});
}
