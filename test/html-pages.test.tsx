// An artifact's HTML page (docs/architecture/artifacts.md "HTML pages"): it opens in a web view over its native card,
// and saves only through its own actions.
import { expect, open, test } from "nsh/test";
import { pageDocument, readProposal } from "../src/page-document";
import { agent, state } from "./agent";

const base = { botId: "jarvis", icon: "list", status: "active", rev: 3, htmlRev: 2, tainted: false, updatedAt: 1, summary: "1 idea", model: { ideas: ["Tea"] }, views: { card: { Text: "The native card" } }, id: "canvas", title: "Ideas" };

async function openPage(more: Record<string, unknown> = {}, fails = false) {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, artifacts: [{ ...base, ...more }] }, { type: "thread", items: [], hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "artifact-page" ? (fails ? undefined : { rev: 2, html: "<p>Hi</p>", actions: ["add"] }) : m.type === "act" || m.type === "artifact" ? null : undefined), "mac");
	const app = await open("../App.tsx", { platform: "macos", width: 1180, height: 1200, modules: a.modules });
	await app.press("id:nav-board");
	if (more.status === "archived") await app.press("id:board-archived");
	await app.press("id:page-canvas");
	const sent = (type: string) => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).map((m) => (m.command ?? m) as Record<string, unknown>).filter((m) => m.type === type);
	return { a, app, sent };
}

test("an HTML page opens in place of the card, and Show Card brings the card back", async () => {
	const { a, app, sent } = await openPage();
	await app.waitFor("id:html-page-view");
	expect(sent("artifact-page").at(-1)).toMatchObject({ id: "canvas" });
	expect(app.texts()).not.toContain("The native card");
	await app.press("id:artifact-more");
	await app.press("Show Card");
	await app.waitFor("The native card");
	expect(app.count("id:html-page-view")).toBe(0);
	await app.press("id:artifact-more");
	await app.press("Show Page");
	await app.waitFor("id:html-page-view");
	a.close();
});

/** The screen of html-page.tsx: a headless web view sends nothing, so buttons send what a page would. */
async function openSaves(status = "active") {
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, artifacts: [{ ...base, status }] }], (m) => (m.type === "act" ? null : undefined), "mac");
	const app = await open("./html-page.tsx", { platform: "macos", modules: a.modules });
	const acts = () => a.sent.map((m) => JSON.parse(m) as Record<string, unknown>).map((m) => (m.command ?? m) as Record<string, unknown>).filter((m) => m.type === "act");
	return { a, app, acts };
}

test("a page saves at once, without asking", async () => {
	const { a, app, acts } = await openSaves();
	await app.press("Send Coffee");
	await app.waitUntil(() => acts().length === 1);
	expect(acts()[0]).toMatchObject({ artifactId: "canvas", action: "add", args: { value: "Coffee" } });
	expect(app.dialogs()).toEqual([]);
	a.close();
});

test("a save that waits its turn goes to its own bot, whichever is on screen by then", async () => {
	const bots = [...state.bots, { ...state.bots[0]!, id: "homelab", name: "Homelab" }];
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, bots, artifacts: [base] }], undefined, "mac");
	const app = await open("./html-page.tsx", { platform: "macos", modules: a.modules });
	const acts = () => a.sent.map((m) => JSON.parse(m) as { requestId: string; botId: string; command?: { type: string } }).filter((m) => m.command?.type === "act");
	await app.press("Send Coffee");
	await app.press("Send Coffee");
	await app.waitUntil(() => acts().length === 1);
	await app.press("Other Bot");
	a.push({ type: "reply", requestId: acts()[0]!.requestId, ok: true, result: null });
	await app.waitUntil(() => acts().length === 2);
	expect(acts().map((m) => m.botId)).toEqual(["jarvis", "jarvis"]);
	a.close();
});

test("an action the artifact doesn't have, and anything from an archived page, saves nothing", async () => {
	const one = await openSaves();
	await one.app.press("Send Wipe");
	await one.app.waitFor("That didn't work");
	expect(one.acts()).toEqual([]);
	one.a.close();
	const two = await openSaves("archived");
	await two.app.press("Send Coffee");
	expect(two.acts()).toEqual([]);
	two.a.close();
});

test("a page that saves without end is stopped at 60 in a minute, and says so", async () => {
	const { a, app, acts } = await openSaves();
	await app.press("Send Many");
	await app.waitFor("This page saves too often, so some changes weren't kept");
	await app.waitUntil(() => acts().length === 60, { timeout: 15000 });
	await app.press("Send Coffee");
	expect(acts().length).toBe(60);
	// In the order it sent them.
	expect(acts().map((m) => (m.args as { value: string }).value)).toEqual(Array.from({ length: 60 }, (_, i) => String(i)));
	a.close();
});

test("a new definition is read again; new data isn't", async () => {
	const { a, app, sent } = await openPage();
	await app.waitFor("id:html-page-view");
	const before = sent("artifact-page").length;
	a.push({ ...state, artifacts: [{ ...base, title: "More ideas", rev: 4, model: { ideas: ["Tea", "Milk"] } }] });
	await app.waitFor("More ideas");
	expect(sent("artifact-page").length).toBe(before);
	a.push({ ...state, artifacts: [{ ...base, title: "New ideas", rev: 5, htmlRev: 5 }] });
	await app.waitFor("New ideas");
	await app.waitUntil(() => sent("artifact-page").length === before + 1);
	a.close();
});

test("the document keeps the page in a frame without network, and nothing in it can end the script", async () => {
	const html = pageDocument("A <b>", "<!DOCTYPE html><p>$& $'</p><script>1</script>", { model: { x: "</script><script>evil()</script>" }, theme: ":root{}", readOnly: false });
	expect(html).toContain("default-src 'none'");
	expect(html).toContain('"sandbox", "allow-scripts allow-forms"');
	expect(html).toContain("$& $'");
	expect(html).not.toContain("<script>evil");
	expect(html.split("</script>").length).toBe(2);
	expect(readProposal('{"action":"add"}')).toEqual({ action: "add", args: {} });
	for (const bad of ["", "null", "[]", '{"action":1}', '{"action":"a","args":[]}', JSON.stringify({ action: "a", args: { x: "y".repeat(9000) } })]) expect(readProposal(bad)).toBe(null);
});

/** The Thread on a phone or Mac, with an answer that shows the page. */
async function openThread(platform: "ios" | "macos" | "android", drawn?: () => Promise<string>) {
	const pages = [{ ...base }];
	const items = [{ id: "2", kind: "answer", text: "Here it is.\n\n![Ideas](artifact:canvas)", steps: [], at: 1 }];
	const a = agent({ deepseek: true }, [{ type: "ready" }, { ...state, artifacts: pages }, { type: "thread", items, hasEarlier: false }, { type: "live", live: null, busy: false, failure: null }], (m) => (m.type === "artifact-page" ? { rev: 2, html: "<p>Hi</p>", actions: [] } : m.type === "artifact" ? null : undefined), platform === "macos" ? "mac" : platform === "android" ? "android" : "phone");
	if (drawn) (a.modules["divergent-native"] as Record<string, unknown>)["Agent.drawPage"] = drawn;
	const app = await open("../App.tsx", { platform, ...(platform === "macos" ? { width: 1180, height: 900 } : {}), modules: a.modules });
	return { a, app };
}

for (const platform of ["ios", "macos"] as const)
	test(`an answer shows a page by its picture, drawn once for each revision, and a press opens it (${platform})`, async () => {
		const { a, app } = await openThread(platform);
		await app.waitFor("id:page-picture");
		expect(app.texts()).not.toContain("The native card");
		expect(a.drawn.length).toBe(1);
		expect(a.drawn[0]!.html).toContain("default-src 'none'");
		// A state in which the page is the same draws nothing.
		a.push({ ...state, inactivityDays: 8, artifacts: [{ ...base, title: "Ideas again" }] });
		await app.waitFor("Ideas again");
		expect(a.drawn.length).toBe(1);
		a.push({ ...state, artifacts: [{ ...base, rev: 4 }] });
		await app.waitUntil(() => a.drawn.length === 2);
		await app.press("id:page-embed-canvas");
		await app.waitFor("id:html-page-view");
		a.close();
	});

test("without a picture the answer shows the native card", async () => {
	const failed = await openThread("ios", async () => {
		throw new Error("no");
	});
	await failed.app.waitFor("The native card");
	failed.a.close();
	const android = await openThread("android");
	await android.app.waitFor("The native card");
	expect(android.a.drawn.length).toBe(0);
	android.a.close();
});

test("Pin is in the header beside More, and an archived page has none", async () => {
	const one = await openPage();
	await one.app.press("id:artifact-pin");
	expect(one.sent("artifact").at(-1)).toMatchObject({ id: "canvas", op: "pin" });
	one.a.close();
	const two = await openPage({ status: "archived" });
	await two.app.waitFor("id:html-page-view");
	expect(two.app.count("id:artifact-pin")).toBe(0);
	two.a.close();
});
