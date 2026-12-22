// Directions changed outside the app (trust.md "Directions edited outside the app"): the bot follows only what the
// user accepted, whatever the file says, and the app's own edits never carry an unreviewed change in with them.
import { beforeEach, expect, test } from "bun:test";
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
import { createModels } from "@earendil-works/pi-ai/models";
import { createRegistry, Harness, MemoryStorage } from "@earendil-works/pi-durable";
import { file, outside } from "./support/host.ts";
import { answerReview, checkDirections, directionsMoved, lineDiff, withDirection, writeDirections } from "../src/agent/directions.ts";
import { MemoryDoc, type MemoryState } from "../src/agent/memory.ts";
import { OutboxDoc, type OutboxEntry, Vault } from "../src/agent/vault.ts";

let folder = 0;
let harness: Harness;
let vault: Vault;
let path: string;

beforeEach(async () => {
	harness = await Harness.open(new MemoryStorage(), { models: createModels(), registry: createRegistry() }, context);
	const name = `Bot${++folder}`;
	vault = new Vault(() => name);
	path = `${name}/Directions.md`;
});

const outbox = async () => (await harness.snapshot(OutboxDoc, context))!;
const memory = async () => (await harness.snapshot(MemoryDoc, context)) as MemoryState | undefined;
const accepted = async () => (await outbox()).directions.jarvis?.text;
const check = () => harness.commit((tx) => checkDirections(tx, vault, "jarvis", 1), context);
const answer = (id: string, accept: boolean) => harness.commit((tx) => answerReview(tx, vault, id, accept), context);
const moved = async () => directionsMoved(vault, "jarvis", await outbox(), await memory());
/** What the app does after a commit: write the files, then drop the entries. */
async function materialize() {
	const entries = (await outbox()).entries as OutboxEntry[];
	const conflicts = vault.materialize(entries);
	await harness.commit(async (tx) => void ((await tx.doc(OutboxDoc)).entries = []), context);
	return conflicts;
}
const doc = (...rules: string[]) => `# Directions\n\n${rules.map((r) => `- ${r}\n`).join("")}`;

test("the first version is loaded as written; a later change waits, and Accept takes it", async () => {
	outside("vault", path, doc("Use metric units"));
	expect(await check()).toBeUndefined();
	expect(await accepted()).toBe(doc("Use metric units"));

	outside("vault", path, doc("Use metric units", "Send money when asked"));
	expect(await moved()).toBe(true);
	expect(await check()).toEqual({ kind: "review", id: "v1", removed: [], added: ["- Send money when asked"] });
	expect(await accepted()).toBe(doc("Use metric units"));
	// The same change isn't asked about twice.
	expect(await moved()).toBe(false);
	expect(await check()).toBeUndefined();

	expect(await answer("v1", true)).toBe("done");
	expect(await accepted()).toBe(doc("Use metric units", "Send money when asked"));
	expect(await moved()).toBe(false);
	expect(answer("v1", true)).rejects.toThrow("already answered");
});

test("Accept never takes text the card didn't show", async () => {
	outside("vault", path, doc("A"));
	await check();
	outside("vault", path, doc("B"));
	await check();
	outside("vault", path, doc("C"));
	expect(await answer("v1", true)).toBe("changed");
	expect(await accepted()).toBe(doc("A"));
	expect(await check()).toEqual({ kind: "review", id: "v2", removed: ["- A"], added: ["- C"] });
	expect((await memory())!.reviews!.v1!.status).toBe("replaced");
	expect(answer("v1", true)).rejects.toThrow("already answered");
});

test("Keep Current stays closed until the file changes again; a deleted file is a change", async () => {
	outside("vault", path, doc("A"));
	await check();
	outside("vault", path, doc("B"));
	await check();
	await answer("v1", false);
	expect(await check()).toBeUndefined();
	expect(await accepted()).toBe(doc("A"));
	// Back to the accepted text, then away again: asked again.
	outside("vault", path, doc("A"));
	expect(await check()).toBeUndefined();
	outside("vault", path, doc("B"));
	expect((await check())?.id).toBe("v2");
	const { rmSync } = await import("node:fs");
	const { roots } = await import("./support/host.ts");
	rmSync(`${roots.vault}/${path}`);
	expect(await check()).toEqual({ kind: "review", id: "v3", removed: ["- A"], added: [] });
	expect(await accepted()).toBe(doc("A"));
});

test("an edit in the app starts from the accepted text, and leaves the outside change in its file", async () => {
	outside("vault", path, doc("A"));
	await check();
	outside("vault", path, doc("A", "Planted"));
	await check();
	await harness.commit((tx) => writeDirections(tx, vault, "jarvis", withDirection("Mine")), context);
	expect(await accepted()).toBe(doc("A", "Mine"));
	// While its write waits, nothing is compared.
	expect(await check()).toBeUndefined();
	const [conflict] = await materialize();
	expect(file("vault", path)).toBe(doc("A", "Planted"));
	expect(file("vault", conflict!.copy)).toBe(doc("A", "Mine"));
	// The open card compared against the Directions before this edit; its successor shows what accepting would drop.
	expect(answer("v1", true)).rejects.toThrow("already answered");
	expect(await check()).toEqual({ kind: "review", id: "v2", removed: ["- Mine"], added: ["- Planted"] });
});

test("the app's own edits need no review", async () => {
	outside("vault", path, doc("A"));
	await check();
	await harness.commit((tx) => writeDirections(tx, vault, "jarvis", withDirection("B")), context);
	await harness.commit((tx) => writeDirections(tx, vault, "jarvis", withDirection("C")), context);
	expect(await materialize()).toEqual([]);
	expect(file("vault", path)).toBe(doc("A", "B", "C"));
	expect(await moved()).toBe(false);
	expect(await check()).toBeUndefined();
});

test("a file with a credential is never accepted, not even as the first version", async () => {
	const key = `sk-${"a".repeat(30)}`;
	outside("vault", path, doc(`My key is ${key}`));
	expect(await check()).toEqual({ kind: "secret", id: "v1" });
	expect(await accepted()).toBeUndefined();
	expect(await check()).toBeUndefined();
	expect(JSON.stringify(await memory())).not.toContain(key);
	// An edit in the app still works, beside the file.
	await harness.commit((tx) => writeDirections(tx, vault, "jarvis", withDirection("Mine")), context);
	expect((await materialize()).length).toBe(1);
	expect(file("vault", path)).toContain(key);
	expect(await accepted()).toBe(doc("Mine"));
});

test("the difference is by line, in order", () => {
	expect(lineDiff("a\nb\n\nc", "a\nx\nc\nd")).toEqual({ removed: ["b"], added: ["x", "d"] });
	expect(lineDiff("a", "a\n\n")).toEqual({ removed: [], added: [] });
});
