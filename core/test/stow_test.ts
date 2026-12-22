// stow on a real Harness with a faux cheap model: expired facts go in code, the model runs only when Facts changed,
// its changes land through the outbox, and Directions are only ever suggested.
import { expect, test } from "bun:test";
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
import { createModels } from "@earendil-works/pi-ai/models";
import { fauxAssistantMessage, fauxProvider } from "@earendil-works/pi-ai/providers/faux";
import { createRegistry, Harness, MemoryStorage } from "@earendil-works/pi-durable";

import { setEnv } from "../src/agent/env.ts";
import { MemoryDoc } from "../src/agent/memory.ts";
import { stowBot } from "../src/agent/stow.ts";
import { OutboxDoc, type OutboxEntry, parseFacts, Vault } from "../src/agent/vault.ts";

const files = new Map<string, string>();

/** The vault layer over a map instead of the host's files. */
class MapVault extends Vault {
	override read(path: string, pending: OutboxEntry[] = []): string | null {
		for (let i = pending.length - 1; i >= 0; i--) if (pending[i]!.path === path) return pending[i]!.content;
		return files.get(path) ?? null;
	}
}

test("stow drops expired facts, curates on a change only, and suggests Directions as cards", async () => {
	const faux = fauxProvider({ provider: "faux", models: [{ id: "cheap", contextWindow: 100_000 }] });
	const models = createModels();
	models.setProvider(faux.provider);
	const prompts: string[] = [];
	faux.setResponses([
		(ctx) => {
			prompts.push(JSON.stringify(ctx.messages));
			return fauxAssistantMessage("MERGE ^a1,^b2 aging The user likes jazz, Coltrane above all\nSUGGEST Use metric units.\nSUGGEST Always reply in English.");
		},
	]);
	const harness = await Harness.open(new MemoryStorage(), { models, registry: createRegistry() }, context);
	const root = await harness.root(context);
	await harness.commit(async (tx) => {
		await tx.doc(OutboxDoc);
		await tx.doc(MemoryDoc);
	}, context);
	const vault = new MapVault(() => "Jarvis");
	files.set("Jarvis/Facts.md", "# Facts\n\n- [aging] 2026-01-02 The user likes jazz ^a1\n- [aging] 2026-05-01 The user likes Coltrane ^b2\n- [perishable until 2026-12-01] 2026-11-01 The user is in Tokyo ^c3\n");
	files.set("Jarvis/Directions.md", "# Directions\n\n- Always reply in English\n");
	const cards: unknown[] = [];
	setEnv({
		harness,
		models: { models, resolve: () => ({ provider: "faux", modelId: "cheap" }), thinking: () => "off" },
		vault,
		context,
		prefs: () => ({ bots: [{ id: "jarvis" }] }),
		threadOf: () => root.id as number,
		postCard: async (_bot: string, card: unknown) => void cards.push(card),
		directions: () => files.get("Jarvis/Directions.md")!,
		log: (m: string) => console.log(m),
	} as never);

	await stowBot("jarvis", "2026-12-22");
	const outbox = (await harness.snapshot(OutboxDoc, context))!;
	const written = outbox.entries.map((e) => e.content!);
	expect(written.length).toBe(2);
	expect(parseFacts(written[0]!).map((f) => f.id).sort()).toEqual(["a1", "b2"]);
	expect(parseFacts(written[1]!)).toEqual([{ id: "a1", tag: "aging", until: undefined, date: "2026-05-01", text: "The user likes jazz, Coltrane above all" }]);
	expect(prompts.length).toBe(1);
	expect(prompts[0]).not.toContain("Tokyo");
	expect(cards).toEqual([{ type: "direction-suggested", proposalId: "d1", text: "Use metric units." }]);
	const memory = (await harness.snapshot(MemoryDoc, context))!;
	expect(memory.proposals.d1).toMatchObject({ botId: "jarvis", text: "Use metric units.", status: "open" });

	// Nothing changed since: no model call, no write.
	await stowBot("jarvis", "2026-12-23");
	expect(prompts.length).toBe(1);
	expect((await harness.snapshot(OutboxDoc, context))!.entries.length).toBe(2);
	// Facts edited while the model works are left alone, and the next pass still curates them.
	const edited = "# Facts\n\n- [aging] 2026-12-23 The user moved to Kyoto ^d4\n- [aging] 2026-12-23 The user lives in Kyoto ^e5\n";
	await harness.commit(async (tx) => void ((await tx.doc(OutboxDoc)).entries = []), context);
	files.set("Jarvis/Facts.md", "# Facts\n\n- [aging] 2026-12-23 The user moved to Kyoto ^d4\n");
	faux.setResponses([
		() => {
			files.set("Jarvis/Facts.md", edited);
			return fauxAssistantMessage("DROP ^d4");
		},
		() => fauxAssistantMessage("MERGE ^d4,^e5 aging The user lives in Kyoto"),
	]);
	await stowBot("jarvis", "2026-12-24");
	expect((await harness.snapshot(OutboxDoc, context))!.entries).toEqual([]);
	await stowBot("jarvis", "2026-12-25");
	expect(parseFacts((await harness.snapshot(OutboxDoc, context))!.entries[0]!.content!).map((f) => f.text)).toEqual(["The user lives in Kyoto"]);
	// Its spend is in the Thread's usage.
	expect(Object.keys((await harness.usage(context)).models)).toEqual(["faux/cheap"]);
	await harness.close(context);
});
