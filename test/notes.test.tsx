// Notes: reading one as Markdown, editing its source, and a paired Mac's, which are only read.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

const NOTE = { id: "n1", title: "Ferry plan", tags: ["travel"], version: "v1", body: "# Ferry plan\n\n## Before you go\n\nBring a **warm** coat.\n\n- [ ] Tickets" };
const SUMMARY = { id: "n1", title: "Ferry plan", tags: ["travel"], mtime: 1, excerpt: "# Ferry plan\n\n## Before you go\n\nBring a **warm** coat.", version: "v1" };
const opening = [{ type: "ready" }, state, { type: "thread", items: [], hasEarlier: false }];
type Message = { type: string; [key: string]: unknown };

const commandsIn = (sent: string[]) => sent.map((m) => JSON.parse(m) as Message).map((m) => (m.type === "bot-request" ? (m.command as Message) : m));

test("a note opens as Markdown, its title said once, and is edited and saved as its source", async () => {
	const a = agent({ deepseek: true }, opening, (m) => (m.type === "notes" ? [SUMMARY] : m.type === "note" ? NOTE : m.type === "note-save" ? { id: "n1" } : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	// In the list, the start of its text in plain words, after the title and not saying it again.
	await app.waitFor("text:/Before you go Bring a warm coat\\.$/");
	expect(app.texts().filter((text) => text.includes("Ferry plan")).length).toBe(1);
	await app.press("Ferry plan");
	await app.waitFor("id:note-reader");
	await app.waitFor("Before you go");
	// The marks are drawn, not shown, and the first heading isn't there beside the title it repeats.
	expect(app.texts().some((text) => text.includes("**") || text.includes("##"))).toBe(false);
	expect(app.texts().filter((text) => text === "Ferry plan").length).toBe(1);
	expect(app.count("id:save-note")).toBe(0);
	await app.press("id:note-mode");
	await app.waitFor("id:note-body");
	expect(app.value("id:note-body")).toBe("## Before you go\n\nBring a **warm** coat.\n\n- [ ] Tickets");
	expect(app.enabled("id:save-note")).toBe(false);
	await app.clear("id:note-body");
	await app.type("id:note-body", "## After\n\nHome by *noon*.");
	// Read again before saving: the edit as it will read, with Save still there.
	await app.press("id:note-mode");
	await app.waitFor("After");
	await app.waitFor("id:note-body", { state: "gone" });
	await app.press("id:save-note");
	await app.waitUntil(() => commandsIn(a.sent).some((m) => m.type === "note-save"));
	const saved = commandsIn(a.sent).find((m) => m.type === "note-save")!;
	expect(saved.body).toBe("## After\n\nHome by *noon*.");
	expect(saved.version).toBe("v1");
	a.close();
});

test("a first heading that isn't the title stays in the note", async () => {
	const a = agent({ deepseek: true }, opening, (m) => (m.type === "notes" ? [SUMMARY] : m.type === "note" ? { ...NOTE, body: "# Timetable\n\nEvery hour." } : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	await app.press("Ferry plan");
	await app.waitFor("Timetable");
	await app.press("id:note-mode");
	await app.waitFor("id:note-body");
	expect(app.value("id:note-body")).toBe("# Timetable\n\nEvery hour.");
	a.close();
});

test("the text being edited scrolls by itself, no taller than the window", async () => {
	const long = Array.from({ length: 400 }, (_, i) => `Line ${i}`).join("\n\n");
	const a = agent({ deepseek: true }, opening, (m) => (m.type === "notes" ? [SUMMARY] : m.type === "note" ? { ...NOTE, body: long } : undefined));
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	await app.press("Ferry plan");
	await app.waitFor("id:note-reader");
	await app.press("id:note-mode");
	await app.waitFor("id:note-body");
	const height = (id: string) => app.layout(id)!.height;
	expect(height("id:note-body") > 100).toBe(true);
	expect(height("id:note-body") < height("id:note-page")).toBe(true);
	a.close();
});

/** A phone paired to a Mac, showing the Mac's bot. `answer` replies to the Mac's side of a request: a result, an error, or
 * nothing at all. */
async function onTheMac(answer: (m: Message) => { result?: unknown; error?: string } | undefined) {
	const a = agent({ deepseek: true }, opening, () => undefined);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	/** The link, and what the app was last told of it: it asks every 3 s. */
	const reach = { value: "connecting", told: "" };
	const asked: Message[] = [];
	const fromHub = (message: unknown) => a.push({ type: "hub-message", hubId: "h1", message });
	native["Agent.hubLinkStatus"] = () => ({ paired: true, hubName: "Studio", hubId: "h1", reach: (reach.told = reach.value), lastSeen: 1, joining: null });
	native["Agent.hubConnect"] = () => {
		if (reach.value !== "connecting") return;
		reach.value = "connected";
		fromHub({ ...state, bots: [{ ...state.bots[0], id: "homelab", name: "Homelab" }] });
		fromHub({ type: "thread", botId: "homelab", items: [], hasEarlier: false });
	};
	native["Agent.hubSend"] = (message: string) => {
		const [m] = commandsIn([message]);
		asked.push(m!);
		const said = answer(m!);
		if (said) fromHub({ type: "reply", client: "device:d1", requestId: (JSON.parse(message) as Message).requestId, ok: said.error === undefined, ...said });
	};
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:hub-bot-homelab");
	await app.press("id:nav-notes");
	await app.waitFor("id:notes");
	return { a, app, asked, reach };
}

test("a paired Mac's notes are read here and changed on the Mac", async () => {
	const { a, app, asked } = await onTheMac((m) => (m.type === "notes" ? { result: [SUMMARY] } : m.type === "note" ? { result: NOTE } : undefined));
	await app.waitFor("text:These notes are on Studio. Edit them there.");
	expect(app.count("id:new-note")).toBe(0);
	await app.press("Ferry plan");
	await app.waitFor("Before you go");
	for (const id of ["note-mode", "save-note"]) expect(app.count(`id:${id}`)).toBe(0);
	expect(asked.some((m) => m.type === "note" && m.id === "n1")).toBe(true);
	// This device's own agent was never asked.
	expect(commandsIn(a.sent).some((m) => m.type === "notes" || m.type === "note")).toBe(false);
	a.close();
});

test("notes that don't load say why and try again, and don't wait for good", async () => {
	const refused = { value: true };
	const { a, app } = await onTheMac((m) => (m.type !== "notes" ? undefined : refused.value ? { error: "notes isn't available from a paired device. Open it on the Mac." } : { result: [SUMMARY] }));
	await app.waitFor("Couldn't load the notes");
	refused.value = false;
	await app.press("id:notes-retry");
	await app.waitFor("Ferry plan");
	a.close();
});

test("a note asked for as the Mac goes away says so", async () => {
	const { a, app, reach } = await onTheMac((m) => (m.type === "notes" ? { result: [SUMMARY] } : undefined));
	await app.press("Ferry plan");
	await app.waitFor("id:note-page");
	await app.waitUntil(() => reach.told === "connected", { timeout: 8000 });
	reach.value = "unreachable";
	await app.waitFor("Couldn't open the note", { timeout: 8000 });
	await app.waitFor("text:Studio can't be reached.");
	a.close();
});

test("a bot with no notes yet is named as itself", async () => {
	const garden = { ...state.bots[0]!, id: "garden", name: "Garden" };
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, bots: [garden] }, { type: "thread", items: [], hasEarlier: false }], (m) => (m.type === "notes" ? [] : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	await app.waitFor("Notes are Markdown files in your vault. Garden saves research here too.");
	a.close();
});
