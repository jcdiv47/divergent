// The Library's links: which addresses a Thread's messages hold, each once.
import { Database } from "bun:sqlite";
import { expect, test } from "bun:test";
import { linksIn, linksSaid, starrable } from "../src/agent/library.ts";
import { Recall } from "../src/agent/recall.ts";

const urls = (text: string) => linksIn(text).map((l) => l.url);

test("addresses are found as they are written: with a title, bare, and in brackets", () => {
	expect(linksIn("See [the **ferry** times](https://ferries.example/times?day=1#am) or https://example.com/a.")).toEqual([
		{ url: "https://ferries.example/times?day=1#am", title: "the ferry times" },
		{ url: "https://example.com/a" },
	]);
	expect(urls("(https://example.com/b), <https://example.com/c>; \"https://example.com/d\" **https://example.com/e**")).toEqual(["https://example.com/b", "https://example.com/c", "https://example.com/d", "https://example.com/e"]);
	expect(urls("[Osaka](https://en.wikipedia.org/wiki/Osaka_(city)) and https://en.wikipedia.org/wiki/Mercury_(planet).")).toEqual(["https://en.wikipedia.org/wiki/Osaka_(city)", "https://en.wikipedia.org/wiki/Mercury_(planet)"]);
	// Chinese text runs on without a space.
	expect(urls("看这个：https://example.com/路线，然后告诉我（https://example.com/f）。")).toEqual(["https://example.com/路线", "https://example.com/f"]);
	expect(urls("| [Timetable](https://example.com/t) | https://example.com/u |")).toEqual(["https://example.com/t", "https://example.com/u"]);
});

test("a footnote's number is no title, and neither is the address again", () => {
	expect(linksIn("As reported [1](https://example.com/a), [https://example.com/b](https://example.com/b), ![Map](https://example.com/m.png)")).toEqual([
		{ url: "https://example.com/a" },
		{ url: "https://example.com/b" },
		{ url: "https://example.com/m.png", title: "Map" },
	]);
});

test("code, other schemes and addresses that sign in by themselves are left out", () => {
	expect(urls("Run:\n```sh\ncurl https://example.com/install.sh\n```\nor `wget https://example.com/x`, then https://example.com/docs")).toEqual(["https://example.com/docs"]);
	expect(urls("[Packing](artifact:a1) ftp://example.com javascript:alert(1) https://ana:secret@example.com/ https://")).toEqual([]);
	expect(urls(`https://example.com/?key=sk-${"a".repeat(24)}`)).toEqual([]);
	// A block still being written has no end yet.
	expect(urls("```\nhttps://example.com/x")).toEqual([]);
});

test("a text made to be slow isn't: it may come from the web", () => {
	const n = 60_000;
	const hostile = ["[".repeat(n), "[a ".repeat(n / 3), `[${"[x]".repeat(n / 3)}`, "[a](https://x.example/(".repeat(n / 24), "` ``".repeat(n / 4), `https://x.example/${")".repeat(n)}`, `https://x.example/${"(".repeat(n)}`, `https://x.example/${"a.".repeat(n / 2)}`, "```\n".repeat(n / 4), "https://x.example/a ".repeat(n / 20)];
	const from = performance.now();
	for (const text of hostile) linksIn(text);
	expect(performance.now() - from).toBeLessThan(500);
	expect(urls(`https://x.example/b${")".repeat(n)}`)).toEqual(["https://x.example/b"]);
});

test("each link is there once, where it was last said, with the title it was ever given", () => {
	const db = new Database(":memory:");
	const recall = new Recall({ exec: (sql) => db.exec(sql), run: (sql, params) => void db.prepare(sql).run(...(params as never[])), all: (sql, params) => db.prepare(sql).all(...(params as never[])) as Record<string, unknown>[] });
	const user = (id: number, text: string) => ({ id, kind: "app.input", data: { origin: "user", text }, model: [{ role: "user", content: text, timestamp: id * 1000 }] });
	const answer = (id: number, text: string) => ({ id, kind: "pi.assistant", model: [{ role: "assistant", content: [{ type: "text", text }], timestamp: id * 1000 }] });
	recall.add(1, [answer(1, "The [ferry times](https://Ferries.example/times)."), user(2, "Nothing here"), user(3, "What of https://ferries.example/times/ and https://b.example?")]);
	recall.add(2, [user(4, "https://another.example")]);
	const said = recall.holding(1, "://", 100);
	expect(said.map((doc) => doc.entry)).toEqual([3, 1]);
	expect(linksSaid(said)).toEqual([
		{ url: "https://ferries.example/times/", title: "ferry times", at: 3000, entry: 3, mine: true },
		{ url: "https://b.example", at: 3000, entry: 3, mine: true },
	]);
	expect(linksSaid(said, 1).length).toBe(1);
});

test("a star is on a file or a link", () => {
	expect(["file:f1", "file:p:Jarvis/assets/2026/12/Trip.jpg", "link:https://example.com"].every(starrable)).toBe(true);
	expect(["", "file:", "page:a1", "bot:jarvis", `link:https://${"a".repeat(5000)}`].some(starrable)).toBe(false);
});
