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
	/** What tells about a bot: a page on the phone, a panel beside its Thread on the Mac. */
	const aboutPage = kind === "mac" ? "id:bot-details" : "id:bot-page";
	type App = Awaited<ReturnType<typeof open>>;
	/** To the bots: always beside the Thread on the Mac, and under it on the phone. */
	const toBots = async (app: App) => {
		if (kind === "phone") await app.back();
		await app.waitFor("id:bot-jarvis");
	};
	const openBots = async (a: ReturnType<typeof agent>) => {
		const app = await open("../App.tsx", { platform, height: 2000, modules: a.modules });
		await toBots(app);
		return app;
	};
	/** Opens the shown bot's page from its Thread's title. */
	const about = (app: App) => app.press("id:about-bot");
	/** A command for a bot in the list: from a right click's menu on the Mac. A phone's is the system's, which a headless
	 * run can't open; there the same is on the bot's page. */
	const choose = async (app: App, bot: string, command: "about" | "primary" | "edit") => {
		if (kind === "mac") {
			await app.rightClick(`id:bot-${bot}`);
			return app.press(`id:menu-${command}`);
		}
		await app.press(`id:bot-${bot}`);
		await about(app);
		await app.waitFor(aboutPage);
		if (command !== "about") await app.press(`id:bot-${command}`);
	};
	const add = async (app: App, id: "new-bot" | "new-room") => {
		await app.press("id:add");
		await app.press(`id:${id}`);
	};
	const start = (bots: unknown[]) => [{ type: "ready" }, { ...state, bots }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }];
	const sentOf = (a: ReturnType<typeof agent>, type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).find((m) => m.type === type);

	/** An agent that keeps the bots it is asked to make, change and remove, and reports them. */
	const keeper = (first: Record<string, unknown>[], others?: (m: { type: string }, botId: string) => unknown) => {
		let bots = first;
		let primary: unknown = "jarvis";
		const a = agent({ deepseek: true }, start(bots).map((m) => ("bots" in m ? { ...m, primary } : m)), (m) => {
			if (m.type !== "bot-save") {
				const asked = a.sent.map((text) => JSON.parse(text) as { botId?: string; command?: { type: string } }).findLast((x) => x.command?.type === m.type);
				return others?.(m, asked?.botId ?? "jarvis");
			}
			const { op, botId, type, requestId, ...change } = m as Record<string, unknown>;
			if (op === "create") bots = [...bots, { ...state.bots[0], id: "homelab", persona: "", folder: "Homelab", ...change }];
			if (op === "edit") bots = bots.map((b) => (b.id === botId ? { ...b, ...change } : b));
			if (op === "remove") bots = bots.filter((b) => b.id !== botId);
			if (op === "primary") primary = botId;
			a.push({ ...state, bots, primary });
			return op === "create" ? { id: "homelab" } : op === "remove" ? { name: "Homelab", folder: "Homelab", where: "trash" } : {};
		}, kind);
		return a;
	};
	const saves = (a: ReturnType<typeof agent>) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).filter((m) => m.type === "bot-save");

	test(`New Bot on ${where} asks for a name, a look and a purpose, and opens the new bot's Thread`, async () => {
		const a = keeper(state.bots);
		const app = await openBots(a);
		await add(app, "new-bot");
		await app.waitFor("id:bot-sheet");
		// Nothing to create without a name.
		await expect(app.press("id:create-bot")).rejects.toThrow("is disabled");
		await app.type("id:bot-name", "Homelab");
		await app.press("label:Green");
		await app.press("label:Server");
		await app.type("id:bot-purpose", "Looks after the server");
		// A new state from the agent while the sheet is open leaves what was typed.
		a.push({ ...state, bots: [{ ...state.bots[0], description: "Changed meanwhile" }] });
		await app.waitFor("Changed meanwhile");
		expect(app.value("id:bot-name")).toBe("Homelab");
		await app.press("id:create-bot");
		await app.waitFor("id:bot-sheet", { state: "gone" });
		expect(saves(a)[0]).toMatchObject({ op: "create", name: "Homelab", look: { color: "green", symbol: "server" }, description: "Looks after the server" });
		// It can be written to at once.
		await app.waitFor("id:empty-thread");
		await app.type("id:composer-input", "How full is the disk?");
		await app.press("id:send");
		await app.waitUntil(() => a.sent.some((m) => m.includes("How full is the disk?") && m.includes('"botId":"homelab"')));
		a.close();
	});

	const homelab = { ...state.bots[0], id: "homelab", name: "Homelab", description: "Looks after the server", folder: "Homelab" };

	test(`the list on ${where} has the primary bot first and then the latest, with what was said last`, async () => {
		const at = new Date(2026, 0, 5, 15, 5).getTime();
		const chef = { ...state.bots[0], id: "chef", name: "Chef", at: at + 60_000, last: { at: at + 60_000, text: "**Soup** tonight?", mine: false }, unread: true };
		const lab = { ...homelab, at: at + 120_000, busy: true, last: { at, text: "Check it", mine: true } };
		const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, bots: [{ ...state.bots[0], at, last: { at, text: "Thanks", mine: true } }, chef, lab] }], () => undefined, kind);
		const app = await openBots(a);
		await app.waitFor("You: Thanks");
		await app.waitFor("Soup tonight?");
		await app.waitFor("Working…");
		const top = (id: string) => app.layout(`id:bot-${id}`)!.y;
		expect(top("jarvis") < top("homelab") && top("homelab") < top("chef")).toBe(true);
		// The dot has words, and so has being primary.
		await app.waitFor("label:/^Chef, new message, Soup tonight\\?/");
		await app.waitFor("label:/^Jarvis, primary, You: Thanks/");
		// Making another primary replaces the one there was; the primary bot itself has no such command.
		await choose(app, "chef", "primary");
		await app.waitUntil(() => saves(a).length === 1);
		expect(saves(a)[0]).toMatchObject({ op: "primary", botId: "chef" });
		a.push({ ...state, primary: "chef", bots: [state.bots[0], chef, lab] });
		if (kind === "phone") {
			await app.waitFor("id:bot-primary", { state: "gone" });
			await app.back();
			await toBots(app);
		}
		await app.waitUntil(() => top("chef") < top("homelab"));
		if (kind === "mac") {
			await app.rightClick("id:bot-chef");
			await app.waitFor("id:menu-edit");
			await app.waitFor("id:menu-primary", { state: "gone" });
		}
		a.close();
	});

	test(`the agent is told which Thread is on screen on ${where}, and that the list or a page is not one`, async () => {
		const a = keeper([state.bots[0]!, homelab]);
		const app = await openBots(a);
		const attends = () => a.sent.map((m) => JSON.parse(m) as { type: string; on?: boolean; botId?: string }).filter((m) => m.type === "attend").at(-1);
		await app.press("id:bot-homelab");
		await app.waitUntil(() => attends()?.botId === "homelab" && attends()?.on === true);
		await about(app);
		await app.waitFor(aboutPage);
		if (kind === "phone") {
			await app.waitUntil(() => attends()?.botId === undefined && attends()?.on === true);
			await app.back();
			await app.waitUntil(() => attends()?.botId === "homelab");
			await toBots(app);
			await app.waitUntil(() => attends()?.botId === undefined && attends()?.on === true);
		} else {
			await app.press("id:nav-board");
			await app.waitUntil(() => attends()?.on === false);
		}
		a.close();
	});

	test(`Edit changes any bot's name and look on ${where}, the first one's too`, async () => {
		const a = keeper([state.bots[0]!, homelab]);
		const app = await openBots(a);
		await choose(app, "jarvis", "edit");
		await app.waitFor("Edit Jarvis");
		await app.press("label:Pink");
		await app.clear("id:bot-name");
		await app.type("id:bot-name", "Friday");
		await app.press("id:save-bot");
		await app.waitFor("id:bot-sheet", { state: "gone" });
		await app.waitFor("Friday");
		expect(saves(a)).toMatchObject([{ op: "edit", botId: "jarvis", name: "Friday", look: { color: "pink" } }]);
		a.close();
	});

	test(`a bot's persona is saved from its page, which makes it primary too, on ${where}`, async () => {
		const a = keeper([state.bots[0]!, homelab]);
		const app = await openBots(a);
		await choose(app, "homelab", "about");
		await app.waitFor(aboutPage);
		// A phone's page has a row that leads to it; the panel on the Mac has the field itself.
		if (kind === "phone") await app.press("id:bot-open-persona");
		await app.waitFor("id:bot-persona");
		await app.waitFor("id:bot-persona-save", { state: "gone" });
		await app.type("id:bot-persona", "Be ");
		// A new state from the agent leaves what was typed, and the field focused.
		a.push({ ...state, bots: [state.bots[0]!, { ...homelab, busy: true }] });
		if (kind === "mac") await app.waitFor("Working…");
		await app.type("id:bot-persona", "dry.");
		await app.press("id:bot-persona-save");
		await app.waitFor("id:bot-persona-save", { state: "gone" });
		if (kind === "phone") await app.back();
		await app.press("id:bot-primary");
		await app.waitUntil(() => saves(a).length === 2);
		expect(saves(a)).toMatchObject([{ op: "edit", botId: "homelab", persona: "Be dry." }, { op: "primary", botId: "homelab" }]);
		// Now it is, and like any primary bot it can't be removed: its page offers who takes its place.
		await app.waitFor("id:bot-primary", { state: "gone" });
		await app.waitFor("id:remove-bot", { state: "gone" });
		await app.press("id:bot-replace");
		await app.press("id:replace-jarvis");
		await app.waitUntil(() => saves(a).length === 3);
		expect(saves(a)[2]).toMatchObject({ op: "primary", botId: "jarvis" });
		await app.waitFor("id:remove-bot");
		a.close();
	});

	test(`About on ${where} leads to the bot's Thread`, async () => {
		const a = keeper([state.bots[0]!, homelab]);
		const app = await openBots(a);
		await choose(app, "homelab", "about");
		await app.waitFor(aboutPage);
		// The Mac's Thread is there beside it.
		if (kind === "phone") {
			await app.back();
			await app.waitFor(aboutPage, { state: "gone" });
		}
		await app.type("id:composer-input", "For the lab");
		await app.press("id:send");
		const said = () => a.sent.map((m) => JSON.parse(m) as { botId?: string }).find((m) => JSON.stringify(m).includes("For the lab"));
		await app.waitUntil(() => said() !== undefined);
		expect(said()!.botId).toBe("homelab");
		a.close();
	});

	test(`removing a bot on ${where} turns to the primary one, which stays, and says where its folder went`, async () => {
		const a = keeper([state.bots[0]!, homelab]);
		const app = await openBots(a);
		await app.press("id:bot-jarvis");
		await about(app);
		await app.waitFor("text:/It can't be removed, only replaced/");
		await app.waitFor("id:remove-bot", { state: "gone" });
		if (kind === "phone") {
			await app.back();
			await toBots(app);
		}
		await app.press("id:bot-homelab");
		if (kind === "phone") await about(app);
		app.onDialog((dialog) => {
			expect(dialog.title).toBe("Remove Homelab?");
			return "Remove Bot";
		});
		await app.press("id:remove-bot");
		await app.waitFor("Homelab was removed");
		await app.waitFor(kind === "mac" ? "Its folder “Homelab” is in the Trash." : "Its folder “Homelab” is in Recently Deleted in Files.");
		expect(saves(a)[0]).toMatchObject({ op: "remove", botId: "homelab", authenticated: true });
		await app.waitFor("id:bot-homelab", { state: "gone" });
		// The window turned to the primary bot.
		await app.waitFor("text:/Message Jarvis/");
		a.close();
	});

	test(`Directions open from a bot's page for that bot, not the one shown, on ${where}`, async () => {
		const a = keeper([state.bots[0]!, homelab], (m, botId) => (m.type === "memory" ? { facts: [], directions: botId === "homelab" ? "- Ask before a restart" : "- Use metric units", revision: "1" } : m.type === "directions" ? {} : undefined));
		const app = await openBots(a);
		await choose(app, "homelab", "about");
		await app.press("id:bot-directions");
		await app.waitFor("id:directions-text");
		await app.waitUntil(() => app.value("id:directions-text") === "- Ask before a restart");
		await app.type("id:directions-text", " please");
		await app.press("Save");
		await app.waitFor("Directions saved");
		const saved = a.sent.map((m) => JSON.parse(m) as { type: string; botId?: string; command?: { type: string; text: string } }).find((m) => m.command?.type === "directions" || m.type === "directions")!;
		expect(JSON.stringify(saved)).toContain("- Ask before a restart please");
		expect(saved.botId).toBe("homelab");
		a.close();
	});

	test(`another bot's empty Thread says who it is on ${where}, with nothing to choose first`, async () => {
		const a = agent({ deepseek: true }, start([state.bots[0]!, homelab]), undefined, kind);
		const app = await openBots(a);
		await app.press("id:bot-homelab");
		await app.waitFor("id:empty-thread");
		await app.waitFor("Looks after the server");
		// Things to try are for someone new to the app, with one bot.
		await app.waitFor("What's the weather this weekend?", { state: "gone" });
		// Its page has what is its own; tools and skills are the device's.
		await about(app);
		await app.waitFor("id:bot-directions");
		await app.waitFor(kind === "mac" ? "The same for every bot on this Mac" : "The same for every bot on this iPhone");
		expect(app.count("id:bot-shared")).toBe(1);
	});

	test(`nine bots on ${where} are the most: New Bot says so`, async () => {
		const a = agent({ deepseek: true }, start(Array.from({ length: 9 }, (_, i) => (i === 0 ? state.bots[0]! : { ...state.bots[0], id: `b${i}`, name: `Bot ${i}` }))), undefined, kind);
		const app = await openBots(a);
		await add(app, "new-bot");
		await app.waitFor("This device has nine bots, the most it keeps");
		await app.waitFor("id:bot-sheet", { state: "gone" });
	});

	test(`New Room on ${where} opens its form and creates the room`, async () => {
		const both = [{ ...state.bots[0], handoffs: true }, { ...homelab, handoffs: true }];
		const a = agent({ deepseek: true }, start(both), (m) => (m.type === "room" ? (m.op === "create" ? { id: "r1" } : { messages: [], hasEarlier: false }) : undefined), kind);
		const app = await openBots(a);
		await add(app, "new-room");
		await app.type("id:new-room-name", "House");
		await app.press("id:room-member-jarvis");
		await app.press("id:room-member-homelab");
		await app.press("id:create-room");
		await app.waitUntil(() => sentOf(a, "room") !== undefined);
		expect(sentOf(a, "room")).toMatchObject({ op: "create", name: "House", members: ["jarvis", "homelab"] });
		// The room opens.
		await app.waitFor("id:room");
		a.close();
	});
}

test("the phone opens in the primary bot's Thread, and a bot's page holds that bot's own places", async () => {
	const pinned = { id: "a1", botId: "homelab", title: "Backups", icon: "list", status: "active", rev: 1, updatedAt: 1, summary: "", model: {}, views: {}, pin: { order: 1, size: "small" } };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...twoBots, primary: "homelab", artifacts: [pinned] }, { type: "thread", botId: "jarvis", items: [{ kind: "answer", id: "a1", steps: [], text: "Jarvis here." }], hasEarlier: false }, { type: "thread", botId: "homelab", items: [{ kind: "answer", id: "a2", steps: [], text: "Homelab here." }], hasEarlier: false }]);
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.waitFor("Homelab here.");
	await app.press("id:about-bot");
	await app.waitFor("1 pinned");
	await app.press("id:place-board");
	await app.waitFor("Backups");
	expect(app.accessibility("id:place-title")?.label).toBe("Board, Homelab");
	for (const page of ["board", "bot-page", "thread"]) {
		await app.back();
		await app.waitFor(`id:${page}`, { state: "gone" });
	}
	// The primary bot heads the list.
	expect(app.layout("id:bot-homelab")!.y < app.layout("id:bot-jarvis")!.y).toBe(true);
	await app.press("id:bot-jarvis");
	await app.waitFor("Jarvis here.");
	await app.press("id:about-bot");
	await app.waitFor("id:place-board");
	expect(app.count("1 pinned")).toBe(0);
});

test("a bot pinned from its page stands above the list, there after a restart too, and is unpinned the same way", async () => {
	const messages = [{ type: "ready" }, twoBots, { type: "thread", botId: "homelab", items: [{ kind: "answer", id: "a2", steps: [], text: "Homelab here." }], hasEarlier: false }];
	const app = await open("../App.tsx", { modules: agent({ deepseek: true }, messages).modules });
	await app.back();
	expect(app.count("id:pinned-bots")).toBe(0);
	await app.press("id:bot-homelab");
	await app.press("id:about-bot");
	await app.press("id:bot-pin");
	expect(app.accessibility("id:bot-pin")?.label).toBe("Unpin from Top");
	await app.back();
	await app.back();
	await app.waitFor("id:pinned-bots");
	const above = (one: typeof app) => one.layout("id:bot-homelab")!.y < one.layout("id:bot-jarvis")!.y && one.count("id:bot-homelab") === 1;
	expect(above(app)).toBe(true);

	const again = await open("../App.tsx", { modules: agent({ deepseek: true }, messages).modules, storage: { "pinned-bots": JSON.stringify([{ id: "homelab", hub: null }, { id: "gone", hub: null }]) } });
	await again.back();
	await again.waitFor("id:pinned-bots");
	expect(above(again)).toBe(true);
	await again.press("id:bot-homelab");
	await again.waitFor("Homelab here.");
	await again.press("id:about-bot");
	await again.press("id:bot-pin");
	await again.back();
	await again.back();
	await again.waitFor("id:bots-page");
	expect(again.count("id:pinned-bots")).toBe(0);
});

/** Two bots with a note each: what Notes shows says whose they are. */
const withNotes = (kind: string) => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, twoBots, { type: "thread", botId: "jarvis", items: [{ kind: "answer", id: "a1", steps: [], text: "Jarvis here." }], hasEarlier: false }, { type: "thread", botId: "homelab", items: [{ kind: "answer", id: "a2", steps: [], text: "Homelab here." }], hasEarlier: false }], (m) => {
		if (m.type !== "notes") return undefined;
		const asked = a.sent.map((text) => JSON.parse(text) as { type: string; botId?: string; command?: { type: string } }).findLast((x) => (x.command?.type ?? x.type) === "notes");
		const lab = asked?.botId === "homelab";
		return [{ id: "n1", title: lab ? "Disk layout" : "Packing list", tags: [], mtime: 1, excerpt: "", version: "1" }];
	}, kind);
	return a;
};

for (const [where, platform, kind] of [["the Mac", "macos", "mac"], ["an iPhone", "ios", "phone"]] as const) {
	test(`a place on ${where} says whose it is, and nothing begun in one bot's shows in another's`, async () => {
		const a = withNotes(kind);
		const app = await open("../App.tsx", { platform, modules: a.modules });
		await app.waitFor("Jarvis here.");
		if (kind === "phone") await app.press("id:about-bot");
		await app.press(kind === "mac" ? "id:nav-notes" : "id:place-notes");
		await app.waitFor("Packing list");
		const title = () => app.accessibility(kind === "mac" ? "id:switch-bot" : "id:place-title")?.label;
		expect(title()).toBe("Notes, Jarvis");
		// A note begun for one bot is not the other's.
		await app.press("id:new-note");
		await app.type("label:Title", "For Jarvis");
		if (kind === "mac") {
			await app.press("label:Back");
			// Its title turns to another bot's, in the same place.
			await app.press("id:switch-bot");
			await app.press("id:switch-homelab");
		} else {
			// By the way it came: the bot's page, its Thread, the list.
			for (let i = 0; i < 4; i++) await app.back();
			await app.press("id:bot-homelab");
			await app.waitFor("Homelab here.");
			await app.press("id:about-bot");
			await app.press("id:place-notes");
		}
		await app.waitFor("Disk layout");
		expect(app.count("Packing list")).toBe(0);
		expect(title()).toBe("Notes, Homelab");
		await app.press("id:new-note");
		await app.waitFor("label:Title");
		expect(app.value("label:Title")).toBe("");
		// The sidebar marks the bot beside its place.
		if (kind === "mac") expect(app.accessibility("id:bot-homelab")?.selected).toBe(true);
		a.close();
	});
}

test("with one bot there is nothing to tell apart: its places have plain titles, and its avatar no star", async () => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }]);
	const app = await open("../App.tsx", { modules: a.modules });
	await app.press("id:about-bot");
	await app.press("id:place-tasks");
	await app.waitFor("id:tasks");
	expect(app.count("id:place-title")).toBe(0);
});

test("a room opens above the list or the Thread it came up in, and Back leads there", async () => {
	const room = (id: string, name: string) => ({ id, name, members: [{ id: "jarvis", name: "Jarvis" }, { id: "homelab", name: "Homelab" }], rev: 1, discussion: null });
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...twoBots, rooms: [room("r1", "House")] }, { type: "thread", items: [{ kind: "handoff", id: "h9", from: "room", fromName: "House", text: "Dinner?", roomId: "r1" }, { kind: "answer", id: "a1", steps: [], text: "Jarvis here." }], hasEarlier: false }], (m) => (m.type === "room" ? { messages: [], hasEarlier: false } : undefined));
	const app = await open("../App.tsx", { height: 1200, modules: a.modules });
	await app.waitFor("Jarvis here.");
	await app.back();
	await app.press("id:room-r1");
	await app.waitFor("id:room");
	await app.back();
	await app.waitFor("id:room", { state: "gone" });
	await app.waitFor("id:bots-page");
	a.close();
});

test("the bots with something new stand out in the list, and what is on screen is not new", async () => {
	const at = Date.now();
	const news = (unread: boolean) => ({ ...twoBots, bots: [twoBots.bots[0], { ...twoBots.bots[1], at, last: { at, text: "The backup finished.", mine: false }, unread }] });
	const a = agent({ deepseek: true }, [{ type: "ready" }, news(true), { type: "thread", items: [{ kind: "answer", id: "a1", steps: [], text: "Jarvis here." }], hasEarlier: false }], () => undefined);
	const app = await open("../App.tsx", { modules: a.modules, storage: { "pinned-bots": JSON.stringify([{ id: "homelab", hub: null }]) } });
	await app.back();
	await app.waitFor("label:/^Homelab, new message, The backup finished\\./");
	a.push(news(false));
	await app.waitFor("label:/^Homelab, The backup finished\\./");
	a.close();
});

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
			await app.press("id:bot-homelab");
		} else {
			// Without a trip to the list.
			await app.press("id:review-other-bot");
		}
		await app.wait(500);
		const last = app.layout("id:thread >> The latest answer.");
		expect(last !== null && last.y > 0 && last.y < app.layout("id:composer")!.y).toBe(true);
		expect(app.count("id:jump-latest")).toBe(0);
		a.close();
	});
}
