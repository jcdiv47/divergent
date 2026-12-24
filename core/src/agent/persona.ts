// A bot's Persona: what the user wrote about how it speaks and the standing rules it follows (docs/architecture/
// memory.md "Layers"). It is in the bot's record, and only the user changes it: on the bot's page, or by confirming what
// the assistant offers to add.

import type { Tx } from "@earendil-works/pi-durable";
import { MemoryDoc, type MemoryState } from "./memory.ts";
import { refuse } from "./said.ts";
import { PrefsDoc } from "./state.ts";
import { hash, looksSecret, OutboxDoc, type Vault } from "./vault.ts";

/** Persona text as it is kept: trimmed, and refused when it holds something like a credential. */
export function checkedPersona(text: string): string {
	if (looksSecret(text)) throw refuse("vault.secret");
	return text.trim();
}

/** A Persona with one more rule, as the last item of the list it ends with. */
export function withRule(persona: string, rule: string): string {
	const before = persona.trim();
	const item = `- ${rule.trim()}`;
	if (before === "") return item;
	return `${before}${/^- /.test(before.split("\n").pop()!) ? "\n" : "\n\n"}${item}`;
}

/** Adds a rule to a bot's Persona, after the user confirmed it. */
export async function addRule(tx: Tx, botId: string, rule: string): Promise<void> {
	const bot = (await tx.doc(PrefsDoc)).bots.find((b) => b.id === botId);
	if (bot === undefined) throw refuse("error.botGone");
	bot.persona = checkedPersona(withRule(bot.persona, rule));
}

/**
 * A store from when standing rules were in a `Directions.md` beside the Persona: the rules the user had accepted join
 * the Persona, once. The file goes when it holds just those; one changed since stays where it is, unread.
 */
export async function foldDirections(tx: Tx, vault: Vault): Promise<void> {
	const outbox = await tx.doc(OutboxDoc);
	const old = outbox.directions as Record<string, { text: string }> | undefined;
	if (old === undefined) return;
	const bots = (await tx.doc(PrefsDoc)).bots;
	for (const [botId, { text }] of Object.entries(old)) {
		const bot = bots.find((b) => b.id === botId);
		if (bot === undefined) continue;
		const rules = text.replace(/^\s*#\s*Directions\s*/i, "").trim();
		if (rules) bot.persona = [bot.persona.trim(), rules].filter(Boolean).join("\n\n");
		await vault.queue(tx, botId, vault.directionsPath(botId), null, hash(text));
	}
	delete outbox.directions;
	delete ((await tx.doc(MemoryDoc)) as MemoryState).reviews;
}
