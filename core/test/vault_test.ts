// The vault layer's one promise about files: nothing it writes replaces something it hasn't seen.
import { expect, test } from "bun:test";
import { file, outside } from "./support/host.ts";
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
