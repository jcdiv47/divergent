// The vault layer's one promise about files: nothing it writes replaces something it hasn't seen.
import { expect, test } from "bun:test";
import { asked, clean, file, outside } from "./support/host.ts";
import { hash, type OutboxEntry, Vault } from "../src/agent/vault.ts";

const vault = new Vault(() => "Jarvis");
const entry = (path: string, content: string | null, baseHash: string | null): OutboxEntry => ({ id: "w1", path, content, baseHash, botId: "jarvis", at: 0 });

test("a write never replaces a file that changed or appeared since, nor an earlier conflict copy", () => {
	expect(vault.materialize([entry("Jarvis/notes/a.md", "one", null)])).toEqual([]);
	expect(file("vault", "Jarvis/notes/a.md")).toBe("one");
	// A replay after a crash changes nothing.
	expect(vault.materialize([entry("Jarvis/notes/a.md", "one", null)])).toEqual([]);

	outside("vault", "Jarvis/notes/a.md", "mine");
	const [first] = vault.materialize([entry("Jarvis/notes/a.md", "two", hash("one"))]);
	expect(file("vault", "Jarvis/notes/a.md")).toBe("mine");
	expect(file("vault", first!.copy)).toBe("two");
	const [second] = vault.materialize([entry("Jarvis/notes/a.md", "three", hash("one"))]);
	expect(second!.copy).not.toBe(first!.copy);
	expect(file("vault", first!.copy)).toBe("two");
	expect(file("vault", second!.copy)).toBe("three");
	expect(vault.materialize([entry("Jarvis/notes/a.md", "three", hash("one"))])).toEqual([]);

	// A file that appeared where the app expected none.
	outside("vault", "Jarvis/notes/b.md", "mine");
	expect(vault.materialize([entry("Jarvis/notes/b.md", "app", null)]).length).toBe(1);
	expect(file("vault", "Jarvis/notes/b.md")).toBe("mine");
});

test("a batch replayed after a crash leaves no conflict copies, however many entries one file has", () => {
	outside("vault", "Jarvis/Facts.md", "v0");
	const batch = [entry("Jarvis/Facts.md", "v1", hash("v0")), entry("Jarvis/Facts.md", "v2", hash("v1")), entry("Jarvis/notes/gone.md", "x", null), entry("Jarvis/notes/gone.md", null, hash("x"))];
	for (const start of ["v0", "v1", "v2"]) {
		outside("vault", "Jarvis/Facts.md", start);
		expect(vault.materialize(batch)).toEqual([]);
		expect(file("vault", "Jarvis/Facts.md")).toBe("v2");
		expect(file("vault", "Jarvis/notes/gone.md")).toBeNull();
	}
	// A change made outside the app is still kept.
	outside("vault", "Jarvis/Facts.md", "mine");
	expect(vault.materialize(batch).length).toBeGreaterThan(0);
	expect(file("vault", "Jarvis/Facts.md")).toBe("mine");
});

test("a new note with a title already taken gets its own file, and a retry keeps it", () => {
	const text = (id: string) => vault.noteText({ id, title: "Trip", tags: [], body: id });
	const first = vault.notePath("jarvis", "Trip", "n1");
	outside("vault", first, text("n1"));
	expect(vault.notePath("jarvis", "Trip", "n1")).toBe(first);
	const second = vault.notePath("jarvis", "Trip", "n2");
	expect(second).toBe(first.replace(/\.md$/, " 2.md"));
	// One still waiting in the outbox counts too.
	expect(vault.notePath("jarvis", "Trip", "n3", [entry(second, text("n2"), null)])).toBe(first.replace(/\.md$/, " 3.md"));
});

test("each note is read once, with the text its version describes", () => {
	clean();
	const text = (id: string, body: string) => vault.noteText({ id, title: id, tags: [], created: "2026-12-01", body });
	const path = (id: string) => `Jarvis/notes/${id}.md`;
	outside("vault", path("n1"), text("n1", "one"));
	outside("vault", path("n2"), text("n2", "two"));
	// The line ending and the spaces that the body leaves out are part of the file.
	outside("vault", path("n3"), "\r\n  Written by hand \n\n");
	const before = asked.reads;
	const files = vault.noteFiles("jarvis");
	expect(asked.reads - before).toBe(3);
	expect(files.map((f) => f.note)).toEqual(vault.notes("jarvis"));
	for (const f of files) expect(f.text).toBe(file("vault", f.note.path)!);
	// What waits to be written counts, the last of it: changed, deleted, new and changed again, new and deleted.
	const pending = [entry(path("n1"), text("n1", "later"), null), entry(path("n2"), null, null), entry(path("n4"), text("n4", "first"), null), entry(path("n4"), text("n4", "second"), null), entry(path("n5"), "x", null), entry(path("n5"), null, null)];
	const now = vault.noteFiles("jarvis", pending);
	expect(now.map((f) => [f.note.path, f.note.body]).sort()).toEqual([[path("n1"), "later"], [path("n3"), "Written by hand"], [path("n4"), "second"]]);
	for (const f of now) expect(f.text).toBe(vault.read(f.note.path, pending)!);
	clean();
});

test("one note is read where it was last seen, without reading the others", () => {
	clean();
	const text = (id: string, body: string) => vault.noteText({ id, title: id, tags: [], created: "2026-12-01", body });
	for (let i = 0; i < 6; i++) outside("vault", `Jarvis/notes/n${i}.md`, text(`n${i}`, `body ${i}`));
	vault.noteFiles("jarvis");
	const before = { lists: asked.lists, reads: asked.reads };
	const hit = vault.noteFile("jarvis", "n3");
	expect(hit?.note.body).toBe("body 3");
	expect(asked.lists - before.lists).toBe(0);
	expect(asked.reads - before.reads).toBe(1);
	// If the file moved outside the app, it falls back and finds it at the new path.
	outside("vault", "Jarvis/notes/n3-moved.md", text("n3", "moved body"));
	outside("vault", "Jarvis/notes/n3.md", text("n99", "replaced"));
	expect(vault.noteFile("jarvis", "n3")?.note.body).toBe("moved body");
	clean();
});

test("a note's tags are read however the file lists them, and are saved as a list that reads back the same", () => {
	const tags = (lines: string) => vault.parseNote("Jarvis/notes/a.md", `---\nid: n1\n${lines}\ntitle: Sky\n---\n\nBody`, 0).tags;
	expect(tags("tags: [essay, astronomy, history]")).toEqual(["essay", "astronomy", "history"]);
	expect(tags("tags: ['big ideas', \"a, b\", #sky, 天文]")).toEqual(["big ideas", "a, b", "sky", "天文"]);
	expect(tags("tags:\n  - essay\n  - big ideas\n- \"#sky\"")).toEqual(["essay", "big ideas", "sky"]);
	expect(tags("tags: essay, astronomy history")).toEqual(["essay", "astronomy", "history"]);
	for (const none of ["tags: []", "tags:", "tags: \"\""]) expect(tags(none)).toEqual([]);

	for (const list of [["essay"], ["big ideas", "a: b", "it's \"so\"", "天文", "a/b-c"], []]) {
		const note = vault.parseNote("Jarvis/notes/a.md", vault.noteText({ id: "n1", title: "Sky", tags: list, body: "Body" }), 0);
		expect(note.tags).toEqual(list);
		expect(note.title).toBe("Sky");
	}
	expect(vault.noteText({ id: "n1", title: "Sky", tags: ["essay", "big ideas"], created: "2026-12-24", body: "Body" })).toContain("\ntags: [essay, big ideas]\n");
});
