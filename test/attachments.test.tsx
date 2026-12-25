// Photos and documents in the composer: picked, pasted or dropped, shown, taken out, and sent ahead of their message.
import { expect, open, test } from "nsh/test";
import { agent, state, twoBots } from "./agent";

const text = (name: string, words: string) => ({ name, type: "text/plain", data: new TextEncoder().encode(words) });
const photo = (name: string, size = 9) => ({ name, type: "image/jpeg", data: new Uint8Array(size).fill(1) });

type Sent = { type: string; botId?: string; command?: { type: string; [key: string]: any } };
const start = async (seesImages = true, kind = "phone", refuse = () => false, bots: object = state) => {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...bots, seesImages }, { type: "thread", items: [{ kind: "user", id: "u1", text: "", source: "typed", attachments: [{ id: "f9", name: "Old.txt", kind: "document" }] }, { kind: "answer", id: "a2", steps: [], text: "Jarvis here." }], hasEarlier: false }], (m) => {
		if (m.type === "asset") return { name: "Old.txt", kind: "document", type: "text/plain", parts: 1, text: "What it said." };
		return m.type === "attach" || (m.type === "submit" && !refuse()) ? null : undefined;
	}, kind);
	const native = a.modules["divergent-native"] as Record<string, unknown>;
	const send = native["Agent.send"] as (message: string) => void;
	native["Agent.send"] = (message: string) => {
		const m = JSON.parse(message) as { requestId: string; command?: { type: string } };
		send(message);
		if (m.command?.type === "submit" && refuse()) a.push({ type: "reply", requestId: m.requestId, ok: false, error: "No" });
	};
	const app = await open("../App.tsx", { height: 1000, modules: a.modules, ...(kind === "mac" && { platform: "macos" as const }) });
	await app.waitFor("Jarvis here.");
	const commands = (type: string) => a.sent.map((m) => JSON.parse(m) as Sent).filter((m) => m.command?.type === type);
	return { a, app, commands };
};

test("a model that can't see photos is offered documents at once, and a document goes ahead of its message", async () => {
	const { a, app, commands } = await start(false);
	app.onPick((pick) => (pick.kind === "files" ? [text("list.txt", "Milk"), text("big.txt", "a".repeat(33 * 1024))] : null));
	await app.press("id:attach");
	await app.waitFor("list.txt");
	await app.waitFor("Couldn't attach it");
	expect(app.count("big.txt")).toBe(0);
	// The message covers the composer until it goes.
	await app.waitFor("Couldn't attach it", { state: "gone", timeout: 10_000 });
	await app.press("id:draft-file-list.txt");
	await app.waitFor("Milk");
	await app.press("id:file-close");
	// With no words of its own.
	await app.press("id:send");
	await app.waitUntil(() => commands("submit").length === 1);
	const [file] = commands("attach");
	expect(file!.command).toMatchObject({ name: "list.txt", part: 0, parts: 1, data: "TWlsaw==" });
	expect(commands("submit")[0]!.command).toMatchObject({ text: "", attachments: [file!.command!.id] });
	await app.waitFor("list.txt", { state: "gone" });
	a.close();
});

test("a large photo goes in parts, and a message that isn't sent keeps its files", async () => {
	let down = true;
	const { a, app, commands } = await start(true, "mac", () => down);
	app.onPick((pick) => (pick.kind === "images" ? [photo("Beach.jpg", 300_000)] : null));
	await app.press("id:attach");
	await app.press("Photo");
	await app.waitFor("Beach.jpg");
	expect(app.picks()[0]).toMatchObject({ kind: "images", limit: 4, maxDimension: 1536 });
	await app.press("id:send");
	await app.waitFor("Couldn't send");
	expect(app.count("Beach.jpg")).toBe(1);
	expect(commands("attach").map((m) => [m.command!.part, m.command!.parts])).toEqual([[0, 2], [1, 2]]);
	down = false;
	await app.waitFor("Couldn't send", { state: "gone", timeout: 10_000 });
	await app.press("id:send");
	await app.waitFor("Beach.jpg", { state: "gone" });
	a.close();
});

test("a file can be taken out, and stays with its own bot", async () => {
	const { a, app } = await start(false, "mac", () => false, twoBots);
	app.onPick(() => [text("list.txt", "Milk"), text("other.txt", "Eggs")]);
	await app.press("id:attach");
	await app.waitFor("other.txt");
	await app.press("label:Remove other.txt");
	await app.waitFor("other.txt", { state: "gone" });
	await app.press("id:bot-homelab");
	await app.waitFor("list.txt", { state: "gone" });
	await app.press("id:bot-jarvis");
	await app.waitFor("list.txt");
	a.close();
});

test("on the Mac a file dropped on the Thread is attached, and one of another kind says why not", async () => {
	const { a, app } = await start(true, "mac");
	await app.dropFiles("id:thread-view", ["file:///tmp/notes.txt"]);
	await app.waitFor("notes.txt");
	await app.dropFiles("id:thread-view", ["file:///tmp/app.zip"]);
	await app.waitFor("text:/Only photos/");
	a.close();
});

for (const kind of ["phone", "mac"])
	test(`a PDF's pages are chosen before its text is attached (${kind})`, async () => {
		const { a, app, commands } = await start(false, kind);
		app.onPick(() => [{ name: "Report.pdf", type: "application/pdf", data: new TextEncoder().encode("%PDF-1.7") }]);
		await app.press("id:attach");
		// The first pages that fit are chosen: 1 and 2, not 4.
		await app.waitFor("20 of 32 KB");
		await app.waitFor("No text on pages: 3");
		await app.press("id:pdf-page-4");
		await app.waitFor("40 of 32 KB");
		await app.press("id:pdf-attach").catch(() => {});
		expect(app.count("id:pdf-review")).toBe(1);
		await app.press("id:pdf-page-2");
		await app.press("id:pdf-page-4");
		await app.waitFor("1 of 32 KB");
		await app.press("id:pdf-attach");
		await app.waitFor("id:draft-file-Report.pdf");
		await app.press("id:send");
		await app.waitUntil(() => commands("submit").length === 1);
		const [original, text] = commands("attach");
		expect(original!.command).toMatchObject({ name: "Report.pdf", original: true, data: "JVBERi0xLjc=" });
		expect(text!.command).toMatchObject({ id: original!.command!.id, name: "Report.pdf", data: "W1BhZ2UgMV0KRmVycnkgdGltZXM=" });
		a.close();
	});

test("a PDF left at its review isn't attached", async () => {
	const { a, app } = await start(false);
	app.onPick(() => [{ name: "Report.pdf", type: "application/pdf", data: new TextEncoder().encode("%PDF-1.7") }]);
	await app.press("id:attach");
	await app.waitFor("Page 1");
	await app.press("id:pdf-cancel");
	await app.waitFor("Page 1", { state: "gone" });
	expect(app.count("id:draft-files")).toBe(0);
	a.close();
});

test("a PDF dropped while another is reviewed takes its place, and the files after the first still come", async () => {
	const { a, app } = await start(false, "mac");
	await app.dropFiles("id:thread-view", ["file:///tmp/First.pdf", "file:///tmp/notes.txt"]);
	await app.waitFor("First.pdf");
	await app.dropFiles("id:thread-view", ["file:///tmp/Second.pdf"]);
	await app.waitFor("Second.pdf");
	await app.waitFor("id:draft-file-notes.txt");
	await app.press("id:pdf-attach");
	await app.waitFor("id:draft-file-Second.pdf");
	expect(app.count("id:draft-file-First.pdf")).toBe(0);
	a.close();
});

test("a sent message shows its files by name, and each opens", async () => {
	const { a, app } = await start();
	await app.press("Old.txt");
	await app.waitFor("What it said.");
	a.close();
});
