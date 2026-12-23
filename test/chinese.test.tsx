// What the app and the agent say in Simplified Chinese, and dates in its language.
import { expect, open, test } from "nsh/test";
import { agent, chineseAgent, englishIn, inChinese, state } from "./agent";

test("on a device in Simplified Chinese, the welcome screen is in Chinese", async () => {
	const a = agent({ deepseek: false }, [{ type: "ready" }]);
	const app = await open("../App.tsx", { locale: "zh-Hans-CN", modules: a.modules });
	await app.waitFor("设置 Jarvis");
	await app.waitFor("Jarvis 在这台 iPhone 上运行。选择模型提供商并粘贴密钥。");
	await app.press("启动 Jarvis");
	await app.waitFor("请先粘贴 API 密钥。");
});

test("the Thread in Chinese has no English left: messages and cards", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const step = (id: string, status: string) => ({ id, kind: "tool", label: "查天气", icon: "cloud-sun", status });
	const cards = [
		{ type: "weather", place: "上海", source: "来源", sourceUrl: "", localTime: "2026-01-05T15:05", saved: true, current: { temp: 5, code: 1, label: "晴", wind: 3, feels: 2 }, days: [{ date: "2026-01-05", min: 1, max: 6, code: 1, label: "晴", rain: 10 }] },
		...["1", "2", "3", "4", "5", "6", "7"].map((taskId) => ({ type: "task", taskId })),
		...["1", "2", "3", "gone"].map((routineId) => ({ type: "routine-created", routineId, name: "简报", schedule: "每天", draft: routineId === "3" })),
		{ type: "reminder", routineId: "2", text: "喝水", at },
		{ type: "routine-result", routineId: "1", name: "简报", text: "没事", at },
		{ type: "approval", approvalId: "a1" },
		{ type: "approval", approvalId: "a2" },
		{ type: "approval", approvalId: "a3" },
		{ type: "decision", decisionId: "d1" },
		{ type: "decision", decisionId: "d2" },
		{ type: "direction-suggested", proposalId: "p1", text: "用公制" },
		{ type: "direction-suggested", proposalId: "p2", text: "用公制" },
		...["v1", "v2", "v3", "v4", "v5"].map((reviewId) => ({ type: "directions-review", reviewId, removed: reviewId === "v1" ? [] : ["旧"], added: reviewId === "v1" ? [] : ["新"] })),
		{ type: "vault-conflict", path: "旧文件", copy: "新文件" },
		{ type: "kit-applied", name: "家人", set: ["模型"], waiting: ["密钥"] },
		{ type: "memory", text: "花生", kind: "fact" },
		{ type: "memory", text: "公制", kind: "direction" },
		...["h1", "h2", "none"].flatMap((handoffId) => ["asked", "reply"].map((direction) => ({ type: "handoff", handoffId, direction }))),
	];
	const handoff = { from: "jarvis", to: "home", fromName: "Jarvis", toName: "管家", request: "帮忙", answer: null, at };
	const a = chineseAgent({
		state: {
			approvals: [{ id: "a1", botId: "jarvis", tool: "发信", title: "发一封信", detail: "内容", admin: false, canAlways: true, origin: "user", until: at, createdAt: at }],
			answeredApprovals: { a2: { title: "发信", detail: "", allowed: true }, a3: { title: "发信", detail: "", allowed: false } },
			decisions: [{ id: "d1", botId: "home", question: "哪天？", options: [{ id: "x", label: "周一" }], default: "x", until: at }],
			answeredDecisions: { d1: { question: "哪天？", options: [{ id: "x", label: "周一" }] }, d2: { question: "哪天？", options: [{ id: "x", label: "周一" }] } },
			proposals: { p1: "open", p2: "added" },
			directionsReviews: { v1: "open", v2: "accepted", v3: "kept", v4: "replaced", v5: "secret" },
			handoffs: { h1: { ...handoff, id: "h1", status: "answered" }, h2: { ...handoff, id: "h2", status: "unanswered" } },
		},
		items: [
			{ kind: "user", id: "u1", text: "你好", source: "typed" },
			{ kind: "handoff", id: "f1", from: "home", fromName: "管家", text: "请帮忙" },
			{ kind: "handoff", id: "f2", from: "home", fromName: "家务", text: "", roomId: "r1" },
			{ kind: "answer", id: "n1", steps: [step("1", "done"), step("2", "error"), step("3", "declined")], text: "好的\n\n![行李](artifact:gone)\n\n![行李](artifact:1)" },
			{ kind: "answer", id: "n2", steps: [{ ...step("4", "done"), kind: "thinking" }], text: "好" },
			...cards.map((card, i) => ({ kind: "card", id: `c${i}`, card })),
		],
	});
	const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("你好");
	// The first row, above, and the last ones: every card is on screen.
	await app.waitFor("已保存指令：公制");
	await app.waitFor("另一个机器人的回复");
	await app.waitFor("管家 在等你处理");
	await app.press("text:3 个步骤 · 1 个失败 · 1 个被拒绝");
	expect(englishIn(app, ["km/h"])).toEqual([]);
	a.close();
});

test("what the agent says shows in the app's language: steps, approvals, schedules, notices and errors", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const say = (key: string, values?: Record<string, unknown>) => ({ key, values });
	const step = (id: string, label: unknown) => ({ id, kind: "tool", label, icon: "globe", status: "done" });
	const weekdays = say("schedule.weekdays", { time: { time: "08:00" } });
	const content = {
		state: {
			routines: [{ id: "1", botId: "jarvis", name: "简报", schedule: say("schedule.days", { days: { list: [{ weekday: 1 }, { weekday: 3 }] }, time: { time: "18:30" } }), status: "enabled", action: { kind: "run", instruction: "写" }, delivery: "direct", lastOutcome: say("outcome.nothing"), runs: 1, trigger: { kind: "cron" } }],
			approvals: [{ id: "a1", botId: "jarvis", tool: "vault_remove_rows", title: say("dataset.delete.other", { count: 12, title: "花费", table: "expenses" }), detail: { lines: ["2026-01-05 · 80", say("dataset.more", { count: 2 })] }, admin: false, canAlways: false, origin: "user", until: at, createdAt: at }],
			handoffs: { h1: { id: "h1", from: "jarvis", to: "gone", fromName: "Jarvis", toName: say("bot.removed"), request: "帮忙", answer: null, status: "unanswered", at } },
		},
		items: [
			{ kind: "user", id: "u1", text: "你好", source: "typed" },
			{ kind: "answer", id: "n1", steps: [step("1", say("step.search", { query: "渡轮" })), step("2", say("step.append", { dataset: say("step.aDataset") }))], text: "好" },
			...[
				{ type: "routine-created", routineId: "1", name: "简报", schedule: weekdays, draft: false },
				{ type: "routine-created", routineId: "gone", name: "旧", schedule: say("schedule.every", { interval: { interval: "2h" } }), draft: false },
				{ type: "weather", place: "上海", source: "来源", sourceUrl: "", localTime: "", current: { temp: 5, code: 61, label: "Light rain" }, days: [{ date: "2026-01-05", min: 1, max: 6, code: 0, label: "Clear" }] },
				{ type: "notice", title: say("notice.dataset", { dataset: "花费" }), text: "磁盘已满。", tone: "warning" },
				{ type: "kit-applied", name: say("kit.untitled"), set: [say("kit.set", { section: say("kit.bots"), items: { list: ["大厨", "管家"] } })], waiting: [say("kit.resume")] },
				{ type: "handoff", handoffId: "h1", direction: "reply" },
			].map((card, i) => ({ kind: "card", id: `c${i}`, card })),
		],
		live: { failure: { reason: "model_error", text: say("failure.model_error") } },
	};
	const a = chineseAgent(content);
	const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
	await app.press("text:2 个步骤");
	for (const text of ["搜索“渡轮”", "添加到 数据集", "工作日 08:00", "每 2 小时", "小雨", "晴", "对“花费”的更改未保存", "机器人：大厨、管家", "已移除的机器人 没有回复", "从“花费”（expenses）删除 12 行", "2026-01-05 · 80\n以及另外 2 行", "模型无法回答"]) await app.waitFor(`text:${text}`);
	expect(englishIn(app, ["expenses"])).toEqual([]);
	a.close();

	// The same agent, shown in English: the words are the UI's, not the agent's.
	const b = chineseAgent(content);
	const other = await open("../App.tsx", { ...inChinese, storage: { language: "en" }, modules: b.modules });
	for (const text of ["Weekdays at 8:00 AM", "Every 2h", "Light rain", "The model couldn't answer"]) await other.waitFor(`text:${text}`);
	b.close();
});

test("a refusal from the agent shows in the app's language, and an old plain text as it was", async () => {
	const a = chineseAgent({ items: [{ kind: "card", id: "c1", card: { type: "routine-created", routineId: "gone", name: "旧", schedule: "Daily at 8:00 AM", draft: false } }] }, "phone");
	const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("Daily at 8:00 AM");
	await app.type("id:composer-input", "你好");
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"submit"')));
	const { requestId } = JSON.parse(a.sent.find((m) => m.includes('"submit"'))!) as { requestId: string };
	a.push({ type: "reply", requestId, ok: false, error: { key: "error.needsKey" } });
	await app.waitFor("请先在“设置 → 运行与密钥”中添加模型密钥。");
	a.close();
});

test("the Thread in Chinese has no English left: empty, and a run that goes or fails", async () => {
	const steps = ["1", "2", "3", "4", "5"].map((id) => ({ id, kind: "tool", label: "查天气", icon: "cloud-sun", status: "running" }));
	for (const [live, shows] of [
		[{}, "告诉 Jarvis 你需要什么帮助。"],
		[{ busy: true, live: { startedAt: Date.now() - 65_000, label: "工作中", steps, waiting: "模型" } }, "还有 2 个步骤 · 显示全部"],
		[{ failure: { reason: "error", text: "出错了" } }, "重试"],
		[{ failure: { reason: "turn_limit", text: "到上限了" } }, "继续"],
	] as const) {
		const a = chineseAgent({ live, items: shows.startsWith("告诉") ? [] : [{ kind: "user", id: "u1", text: "你好", source: "typed" }] });
		const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
		await app.waitFor(shows);
		expect(englishIn(app)).toEqual([]);
		a.close();
	}
});

test("an error from the native side shows in the app's language, and it is told the language for authentication", async () => {
	const a = chineseAgent({}, "mac");
	const modules = { "divergent-native": { ...a.modules["divergent-native"], "Agent.webhooksEnable": async () => { throw new Error("Port 8790 is in use or not allowed: Address already in use (os error 48)"); } } };
	const app = await open("../App.tsx", { ...inChinese, platform: "macos", modules });
	await app.press("id:nav-settings");
	await app.press("label:Webhook");
	await app.press("id:webhooks-enable");
	// The system's own words stay as they are.
	await app.waitFor("端口 8790 已被占用或不允许使用：Address already in use (os error 48)");
	expect(a.languages).toEqual(["zh"]);
	await app.press("label:外观");
	await app.press("English");
	await app.waitUntil(() => a.languages.includes("en"));
	await app.press("label:Webhooks");
	await app.press("id:webhooks-enable");
	await app.waitFor("Port 8790 is in use or not allowed: Address already in use (os error 48)");
	a.close();
});

test("dates are in the language the text shows, whatever the device's region formats", async () => {
	const at = new Date(2026, 0, 5, 15, 5).getTime();
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [{ kind: "card", id: "c1", card: { type: "routine-result", routineId: "r1", name: "Brief", text: "All clear.", at } }], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }]);
	const app = await open("../App.tsx", { locale: "zh-Hans-CN", localeSettings: { languages: ["en-US", "zh-Hans-CN"] }, modules: a.modules });
	await app.waitFor("Mon, Jan 5, 3:05 PM");
});

test("citing an answer in Chinese has no English left: the chip, its sheet and the message it leads to", async () => {
	const cited = (entry: number) => ({ entry, text: "三月里斯本很暖和", comment: "真的吗" });
	const a = chineseAgent({ items: [
		{ kind: "answer", id: "a1", steps: [], text: "三月里斯本很暖和。", entry: 12 },
		{ kind: "user", id: "u1", text: "那 [^1] 呢？", source: "typed", citations: [cited(3)] },
	] }, "phone", (m) => (m.type === "thread-history" ? [] : undefined));
	const app = await open("../App.tsx", { ...inChinese, modules: a.modules });
	await app.waitFor("id:sent-citation");
	expect(app.accessibility("id:sent-citation")?.label).toBe("引用：三月里斯本很暖和。批注：真的吗");
	await app.press("id:sent-citation");
	await app.waitFor("前往消息");
	await app.waitFor("拷贝引文");
	expect(englishIn(app)).toEqual([]);
	await app.press("id:citation-go");
	await app.waitFor("找不到这条消息");
	expect(englishIn(app)).toEqual([]);
	a.close();
});
