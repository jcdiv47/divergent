// Notes: reading one as Markdown, editing its source.
import { expect, open, test } from "nsh/test";
import { agent, state } from "./agent";

const NOTE = { id: "n1", title: "Ferry plan", tags: ["travel"], version: "v1", body: "# Ferry plan\n\n## Before you go\n\nBring a **warm** coat.\n\n- [ ] Tickets" };
const SUMMARY = { id: "n1", title: "Ferry plan", tags: ["travel"], mtime: 1, excerpt: "# Ferry plan\n\n## Before you go\n\nBring a **warm** coat.", version: "v1" };
const opening = [state, { type: "thread", items: [], hasEarlier: false }];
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
/** Opens Notes of a space that answers with `reply`, and otherwise not at all. */
async function notesOf(reply: (m: Message) => { result?: unknown; error?: string } | undefined) {
	const a = agent({ deepseek: true }, opening);
	(a.modules["divergent-native"] as Record<string, unknown>)["Agent.spaceSend"] = (text: string) => {
		const m = JSON.parse(text) as Message;
		const answer = reply((m.command as Message | undefined) ?? m);
		if (answer) a.push({ type: "reply", requestId: m.requestId, ok: answer.error === undefined, ...answer });
	};
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	return { a, app };
}

test("notes that don't load say why and try again, and don't wait for good", async () => {
	const refused = { value: true };
	const { a, app } = await notesOf((m) => (m.type !== "notes" ? undefined : refused.value ? { error: "That isn't available from a device." } : { result: [SUMMARY] }));
	await app.waitFor("Couldn't load the notes");
	refused.value = false;
	await app.press("id:notes-retry");
	await app.waitFor("Ferry plan");
	a.close();
});

test("a note asked for as the connection ends says so", async () => {
	const { a, app } = await notesOf((m) => (m.type === "notes" ? { result: [SUMMARY] } : undefined));
	await app.press("Ferry plan");
	await app.waitFor("id:note-page");
	a.push({ type: "space-gone" });
	await app.waitFor("Couldn't open the note", { timeout: 8000 });
	await app.waitFor("text:Your server can't be reached.");
	a.close();
});

test("a bot with no notes yet is named as itself", async () => {
	const garden = { ...state.bots[0]!, id: "garden", name: "Garden" };
	const a = agent({ deepseek: true }, [{ ...state, bots: [garden] }, { type: "thread", items: [], hasEarlier: false }], (m) => (m.type === "notes" ? [] : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", modules: a.modules });
	await app.press("id:nav-notes");
	await app.waitFor("Notes are Markdown files in your vault. Garden saves research here too.");
	a.close();
});

/** An empty note in the editor: a new one on the Mac. On a phone one that is there, since a new one's title takes the keys
 * once its page stands. */
async function writing(platform: "macos" | "ios" | "android") {
	const mac = platform === "macos";
	const a = agent({ deepseek: true }, opening, (m) => (m.type === "notes" ? (mac ? [] : [SUMMARY]) : m.type === "note" ? { ...NOTE, body: "" } : m.type === "note-save" ? { id: "n1" } : undefined), mac ? "mac" : "phone");
	const app = await open("../App.tsx", { platform, modules: a.modules, ...(mac ? {} : { width: 393, height: 852 }) });
	if (!mac) await app.press("id:about-bot");
	await app.press(mac ? "id:nav-notes" : "id:place-notes");
	if (mac) await app.press("id:new-note");
	else {
		await app.press("Ferry plan");
		await app.press("id:note-mode");
	}
	await app.waitFor("id:note-body");
	return { a, app, text: () => app.value("id:note-body") };
}

test("on the Mac shortcuts and tools format a note, and lists go on with Return", async () => {
	const { a, app, text } = await writing("macos");
	await app.type("id:note-title", "Trip");
	// The shortcuts are the text's: the title has none.
	await app.keyboard.press("mod+b");
	expect(app.value("id:note-title")).toBe("Trip");
	expect(text()).toBe("");
	// A pair with the caret in it, and out of it from its end.
	await app.type("id:note-body", "Bring a ");
	await app.keyboard.press("mod+b");
	expect(text()).toBe("Bring a ****");
	await app.type("id:note-body", "暖");
	expect(text()).toBe("Bring a **暖**");
	expect(app.accessibility("id:format-bold")?.selected).toBe(true);
	await app.keyboard.press("mod+b");
	await app.type("id:note-body", " coat");
	expect(text()).toBe("Bring a **暖** coat");
	expect(app.accessibility("id:format-bold")?.selected).toBe(false);
	// Return breaks a plain line, and goes on with a list until an empty item ends it.
	expect(app.enabled("id:format-indent")).toBe(false);
	await app.keyboard.press("enter");
	await app.press("id:format-checklist");
	await app.type("id:note-body", "Tickets");
	await app.keyboard.press("enter");
	await app.type("id:note-body", "Bags");
	expect(text()).toBe("Bring a **暖** coat\n- [ ] Tickets\n- [ ] Bags");
	await app.keyboard.press("tab");
	expect(text()).toBe("Bring a **暖** coat\n- [ ] Tickets\n  - [ ] Bags");
	await app.keyboard.press("shift+tab");
	await app.keyboard.press("enter");
	await app.keyboard.press("enter");
	await app.type("id:note-body", "Done");
	expect(text()).toBe("Bring a **暖** coat\n- [ ] Tickets\n- [ ] Bags\n\nDone");
	// All of it selected.
	await app.keyboard.press("mod+a");
	await app.keyboard.press("mod+shift+x");
	expect(text()).toBe("~~Bring a **暖** coat~~\n- [ ] ~~Tickets~~\n- [ ] ~~Bags~~\n\n~~Done~~");
	await app.keyboard.press("mod+shift+x");
	expect(text()).toBe("Bring a **暖** coat\n- [ ] Tickets\n- [ ] Bags\n\nDone");
	// It is read and saved as any edit.
	await app.press("id:note-mode");
	await app.waitFor("id:note-reader");
	await app.press("id:note-mode");
	await app.waitFor("id:format-tools");
	await app.keyboard.press("mod+s");
	await app.waitUntil(() => commandsIn(a.sent).some((m) => m.type === "note-save"));
	expect(commandsIn(a.sent).find((m) => m.type === "note-save")!.body).toBe("Bring a **暖** coat\n- [ ] Tickets\n- [ ] Bags\n\nDone");
	a.close();
});

test("what an input method composes is left alone", async () => {
	const { a, app, text } = await writing("macos");
	await app.type("id:note-body", "- 你");
	await app.compose("id:note-body", "hao");
	await app.press("id:format-bold");
	await app.press("id:format-numbered");
	expect(text()).toBe("- 你");
	// Return and Tab are the input method's: they take a word or go through its choices.
	await app.keyboard.press("tab");
	expect(text()).toBe("- 你");
	await app.compose("id:note-body", "hao");
	await app.keyboard.press("enter");
	expect(text()).toBe("- 你hao");
	await app.press("id:format-numbered");
	expect(text()).toBe("1. 你hao");
	a.close();
});

for (const platform of ["ios", "android"] as const) {
	test(`on ${platform} a bar over the keyboard formats the text while it has the caret`, async () => {
		const { a, app, text } = await writing(platform);
		await app.type("id:note-title", "Trip");
		expect(app.count("id:format-bar")).toBe(0);
		await app.type("id:note-body", "Packing");
		await app.setKeyboardHeight(336);
		await app.waitFor("id:format-bar");
		// Over the keyboard, under the text, with buttons a finger finds.
		const bar = app.layout("id:format-bar")!;
		const body = app.layout("id:note-body")!;
		expect(bar.y + bar.height <= 852 - 336).toBe(true);
		expect(body.y + body.height <= bar.y).toBe(true);
		const bold = app.layout("id:format-bold")!;
		expect([bold.width, bold.height]).toEqual([44, 44]);
		await app.press("id:format-heading");
		expect(text()).toBe("# Packing");
		// The text still has the caret.
		await app.waitFor("id:format-bar");
		await app.type("id:note-body", "\n");
		await app.press("id:format-bulleted");
		await app.type("id:note-body", "Coat\nHat\n\nDone");
		expect(text()).toBe("# Packing\n- Coat\n- Hat\n\nDone");
		await app.press("id:format-hide-keyboard");
		await app.waitFor("id:format-bar", { state: "gone" });
		a.close();
	});
}
