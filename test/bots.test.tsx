// Bots and rooms: switching, handing off, and making new ones.
import { expect, open, test } from "nsh/test";
import { agent, conversation, state, twoBots } from "./agent";

test("switching bots clears the draft; the Vault and a conflict offer Show in Finder on the Mac", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		twoBots,
		{ type: "thread", botId: "jarvis", items: [{ kind: "card", id: "c1", card: { type: "vault-conflict", path: "Jarvis/Notes/Trip.md", copy: "Jarvis/Notes/Trip (conflict 2026-12-22).md" } }], hasEarlier: false },
		{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
	], (m) => (m.type === "vault" ? { location: "/tmp/vault", datasets: "/tmp/datasets", files: 3, bytes: 2048 } : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:conflict-reveal");
	await app.waitUntil(() => a.sent.some((m) => m.includes("show-in-finder") && m.includes("Jarvis/Notes/Trip (conflict 2026-12-22).md")));
	await app.type("id:composer-input", "For Jarvis only");
	await app.press("id:bot-card");
	await app.press("id:bot-homelab");
	await app.waitFor("For Jarvis only", { state: "gone" });
	await app.press("id:nav-settings");
	await app.press("Vault");
	await app.press("id:vault-show");
	await app.waitUntil(() => a.sent.some((m) => m === JSON.stringify({ type: "show-in-finder", path: "" })));
	a.close();
});

test("bots switch like chats, and a handoff opens to plain text", async () => {
	const a = agent({ deepseek: true }, [
		{ type: "ready" },
		twoBots,
		{ type: "thread", botId: "jarvis", items: [{ kind: "card", id: "c1", card: { type: "handoff", handoffId: "h1", direction: "reply" } }], hasEarlier: false },
		{ type: "thread", botId: "homelab", items: [{ kind: "handoff", id: "h9", from: "jarvis", fromName: "Jarvis", text: "How full is the disk?" }, { kind: "answer", id: "a9", steps: [], text: "Disk check done." }], hasEarlier: false },
		{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
	]);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Reply from Homelab");
	await app.press("Reply from Homelab");
	await app.waitFor("The disk is 62% full.");
	await app.press("id:bot-card");
	await app.press("id:bot-homelab");
	await app.waitFor("Request from Jarvis");
	await app.waitFor("Disk check done.");
	await app.type("label:Message", "Check the backups");
	await app.press("id:send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"type":"bot-request"') && m.includes('"botId":"homelab"') && m.includes("Check the backups")));
});

test("another bot waiting on you shows Review above the composer", async () => {
	const waiting = { ...twoBots, approvals: [{ id: "p1", botId: "homelab", tool: "ssh_exec", title: "Restart nginx", detail: "", admin: false, canAlways: false, origin: "bot", until: Date.now() + 60_000, createdAt: Date.now() }] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, waiting, { type: "thread", botId: "jarvis", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.waitFor("Homelab is waiting on you");
	await app.press("id:review-other-bot");
	await app.waitFor("Restart nginx");
	await app.waitFor("Homelab is waiting on you", { state: "gone" });
});

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	const openBots = async (a: ReturnType<typeof agent>) => {
		const app = await open("../App.tsx", { platform, height: 2000, modules: a.modules });
		if (kind === "mac") {
			await app.press("id:nav-settings");
			await app.press("label:Bots");
		} else {
			await app.press("label:Places");
			await app.press("label:Settings");
			await app.press("id:settings-bots");
		}
		await app.waitFor("id:new-bot");
		return app;
	};
	const start = (bots: unknown[]) => [{ type: "ready" }, { ...state, bots }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const sentOf = (a: ReturnType<typeof agent>, type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).find((m) => m.type === type);

	test(`New Bot on ${where} opens its form, keeps it while the agent reports, and creates the bot`, async () => {
		const a = agent({ deepseek: true }, start(state.bots), (m) => (m.type === "bot-save" ? { id: "homelab" } : undefined), kind);
		const app = await openBots(a);
		await app.press("id:new-bot");
		await app.type("id:new-bot-name", "Homelab");
		// A new state from the agent while the form is open leaves what was typed.
		a.push({ ...state, bots: [{ ...state.bots[0], description: "Changed meanwhile", busy: true }] });
		await app.waitFor("Changed meanwhile · working");
		expect(app.value("id:new-bot-name")).toBe("Homelab");
		await app.press("id:new-bot-handoffs");
		await app.press("id:create-bot");
		await app.waitFor("Homelab is ready");
		expect(sentOf(a, "bot-save")).toMatchObject({ op: "create", name: "Homelab", handoffs: true, access: [] });
		a.close();
	});

	test(`New Room on ${where} opens its form and creates the room`, async () => {
		const both = [{ ...state.bots[0], handoffs: true }, { ...state.bots[0], id: "homelab", name: "Homelab", handoffs: true, folder: "Homelab" }];
		const a = agent({ deepseek: true }, start(both), (m) => (m.type === "room" ? { id: "r1" } : undefined), kind);
		const app = await openBots(a);
		await app.press("id:new-room");
		await app.type("id:new-room-name", "House");
		await app.press("id:room-member-jarvis");
		await app.press("id:room-member-homelab");
		await app.press("id:create-room");
		await app.waitUntil(() => sentOf(a, "room") !== undefined);
		expect(sentOf(a, "room")).toMatchObject({ op: "create", name: "House", members: ["jarvis", "homelab"] });
		a.close();
	});
}

test("a room shows its members and messages, and a post goes to the room", async () => {
	const withRoom = { ...twoBots, rooms: [{ id: "r1", name: "House", members: [{ id: "jarvis", name: "Jarvis" }, { id: "homelab", name: "Homelab" }], rev: 1, discussion: { status: "running", round: 1, turns: 1, current: "homelab", currentName: "Homelab", endedReason: null } }] };
	const a = agent({ deepseek: true }, [{ type: "ready" }, withRoom, { type: "thread", botId: "jarvis", items: [], hasEarlier: false }], (m) => {
		if (m.type === "room" && m.op === "read" && m.before === "m1")
			return { messages: [{ id: "m0", author: "homelab", authorName: "Homelab", text: "Morning, everyone.", replyTo: null, replyToText: null, at: 0 }], hasEarlier: false };
		if (m.type === "room" && m.op === "read")
			return {
				messages: [
					{ id: "m1", author: "user", authorName: "You", text: "Upgrade the router tonight?", replyTo: null, replyToText: null, at: 1 },
					{ id: "m2", author: "jarvis", authorName: "Jarvis", text: "Only with a config backup. @Homelab?", replyTo: null, replyToText: null, at: 2 },
				],
				hasEarlier: true,
			};
		if (m.type === "room") return null;
		return undefined;
	});
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:bot-card");
	await app.press("id:room-r1");
	await app.waitFor("Round 1 · Homelab is answering");
	await app.waitFor("Only with a config backup. @Homelab?");
	await app.press("Show Earlier Messages");
	await app.waitFor("Morning, everyone.");
	await app.waitFor("Show Earlier Messages", { state: "gone" });
	await app.press("id:reply-m2");
	await app.waitFor("id:room-reply-quote");
	await app.type("id:room-input", "Do we have a backup?");
	await app.press("id:room-send");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"op":"post"') && m.includes('"replyTo":"m2"') && !m.includes("bot-request")));
	await app.press("id:stop-discussion");
	await app.waitUntil(() => a.sent.some((m) => m.includes('"op":"stop"')));
	a.close();
});

for (const [name, options] of [["the Mac", { platform: "macos", width: 1180, height: 800 }], ["an iPhone", { platform: "ios", width: 393, height: 852 }]] as const) {
	test(`switching bots on ${name} opens the other Thread at its latest message, wherever this one was`, async () => {
		const waiting = { id: "p1", botId: "homelab", tool: "ssh_exec", title: "Restart nginx", detail: "", admin: false, canAlways: false, origin: "bot", until: Date.now() + 60_000, createdAt: Date.now() };
		const other = [...conversation(40).map((item) => ({ ...item, id: `h-${item.id}` })), { kind: "user", id: "h-last", text: "The latest question", source: "typed" }, { kind: "answer", id: "h-done", steps: [], text: "The latest answer." }];
		const a = agent({ deepseek: true }, [
			{ type: "ready" },
			{ ...twoBots, approvals: options.platform === "macos" ? [] : [waiting], decisions: [] },
			{ type: "thread", botId: "jarvis", items: conversation(options.platform === "macos" ? 8 : 4), hasEarlier: false },
			{ type: "thread", botId: "homelab", items: other, hasEarlier: false },
			{ type: "live", botId: "jarvis", live: null, busy: false, failure: null },
		], () => undefined, options.platform === "macos" ? "mac" : "phone");
		const app = await open("../App.tsx", { ...options, modules: a.modules });
		await app.waitFor("id:thread");
		await app.wait(200);
		await app.scroll("id:thread", -3000);
		await app.waitFor("id:jump-latest");
		if (options.platform === "macos") {
			await app.press("id:bot-card");
			await app.press("id:bot-homelab");
		} else {
			// The title's menu is the system's, which a headless run can't open; Review switches bots too.
			await app.press("id:review-other-bot");
		}
		await app.wait(500);
		const last = app.layout("id:thread >> The latest answer.");
		expect(last !== null && last.y > 0 && last.y < app.layout("id:composer")!.y).toBe(true);
		expect(app.count("id:jump-latest")).toBe(0);
		a.close();
	});
}
