// Syncs the model catalog (core/catalog.json) with models.dev: each listed model's prices, context window and output
// cap. Which models are listed, their names and vendors, and what each tier offers stay curated: models upstream
// released lately that the catalog lacks, and listed models upstream no longer has, go into the report for a person to
// act on. A System One model that models.dev doesn't list keeps its data as written and is not reported as gone:
// models.dev has few of them. A change moves "updated" to now.
//
//   bun run sync:models [--report <file>] [--new <file>] [--source <api.json>]
//
// --new writes just the models the catalog lacks, one per line ("- provider/id …"), for the Models sync workflow's
// issue; --source reads a saved copy of models.dev's api.json instead of fetching it.

import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { type Catalog, type CatalogCost, type CatalogModel, isClassifier } from "../src/agent/catalog.ts";
import { knows } from "./pi-models.ts";

const FILE = join(import.meta.dir, "..", "catalog.json");
const SOURCE = "https://models.dev/api.json";

/** How recent an upstream model must be to be reported as new. */
const NEW_WITHIN_DAYS = 90;

/** Makers whose OpenRouter models are reported as new: the ones the catalog already offers there. The rest of
 * OpenRouter's several hundred models stay out of the report. */
const openrouterMakers = (catalog: Catalog) => new Set(catalog.models.openrouter?.map((m) => m.id.replace(/^~/, "").split("/")[0]) ?? []);

/** Upstream variants never offered: free and confidential-compute copies, and moving aliases. */
const SKIP = [/:free$/, /:tee$/, /^~/, /-healthcare$/];

/** Fields kept as written although models.dev says otherwise, by `provider/id` (`provider/*` for all): DeepSeek
 * documents its output cap as 384K, which models.dev also gives the dated model the OpenRouter alias points at. */
const KEEP: Record<string, (keyof CatalogModel)[]> = {
	"deepseek/*": ["maxTokens"],
	"openrouter/~deepseek/deepseek-flash-latest": ["maxTokens"],
};

type Upstream = {
	name?: string;
	release_date?: string;
	limit?: { context?: number; output?: number };
	cost?: { input?: number; output?: number; cache_read?: number; cache_write?: number };
	modalities?: { output?: string[] };
};
type Api = Record<string, { models?: Record<string, Upstream> }>;

const args = process.argv.slice(2);
const flag = (name: string) => {
	const i = args.indexOf(name);
	return i >= 0 ? args[i + 1] : undefined;
};

const api: Api = flag("--source")
	? JSON.parse(readFileSync(flag("--source")!, "utf8"))
	: await fetch(SOURCE).then((response) => {
			if (!response.ok) throw new Error(`${SOURCE} answered ${response.status}`);
			return response.json() as Promise<Api>;
		});

const catalog: Catalog = JSON.parse(readFileSync(FILE, "utf8"));
const kept = (provider: string, id: string, field: keyof CatalogModel) => KEEP[`${provider}/${id}`]?.includes(field) || KEEP[`${provider}/*`]?.includes(field);

const changes: string[] = [];
const gone: string[] = [];
const byHand: string[] = [];
for (const [provider, models] of Object.entries(catalog.models)) {
	for (const model of models) {
		const up = api[provider]?.models?.[model.id];
		if (up === undefined) {
			(isClassifier(model) ? byHand : gone).push(`${provider}/${model.id}`);
			continue;
		}
		const set = <K extends "contextWindow" | "maxTokens">(field: K, value: number | undefined) => {
			if (value === undefined || value <= 0 || kept(provider, model.id, field) || model[field] === value) return;
			changes.push(`${provider}/${model.id}: ${field} ${model[field]} → ${value}`);
			model[field] = value;
		};
		set("contextWindow", up.limit?.context);
		if (!isClassifier(model)) set("maxTokens", up.limit?.output);
		if (!kept(provider, model.id, "cost") && up.cost) {
			const next: CatalogCost = {
				input: up.cost.input ?? model.cost.input,
				output: up.cost.output ?? model.cost.output,
				cacheRead: up.cost.cache_read ?? model.cost.cacheRead,
				cacheWrite: up.cost.cache_write ?? model.cost.cacheWrite,
			};
			for (const key of Object.keys(next) as (keyof CatalogCost)[]) {
				if (next[key] !== model.cost[key]) changes.push(`${provider}/${model.id}: cost.${key} ${model.cost[key]} → ${next[key]}`);
			}
			model.cost = next;
		}
	}
}

const since = new Date(Date.now() - NEW_WITHIN_DAYS * 86_400_000).toISOString().slice(0, 10);
const makers = openrouterMakers(catalog);
const fresh: string[] = [];
for (const provider of Object.keys(catalog.models)) {
	const listed = new Set(catalog.models[provider]!.map((m) => m.id));
	for (const [id, up] of Object.entries(api[provider]?.models ?? {})) {
		if (listed.has(id) || SKIP.some((pattern) => pattern.test(id))) continue;
		if (!up.release_date || up.release_date < since) continue;
		if (up.modalities?.output && !up.modalities.output.includes("text")) continue;
		if (provider === "openrouter" && !makers.has(id.split("/")[0]!)) continue;
		const callable = knows(provider, id) || knows(provider, id, "classifier") ? "" : " (pi-ai doesn't know it yet: add it with a base)";
		fresh.push(`- ${provider}/${id} ${up.name ?? id}, released ${up.release_date}${callable}`);
	}
}
fresh.sort();

if (changes.length > 0) {
	catalog.updated = new Date().toISOString().replace(/\.\d{3}Z$/, "Z");
	writeFileSync(FILE, `${JSON.stringify(catalog, null, "\t")}\n`);
}

const report = [
	"## Model catalog sync",
	"",
	changes.length > 0 ? `### Changed (${changes.length})\n\n${changes.map((c) => `- ${c}`).join("\n")}` : "No prices or limits changed.",
	"",
	gone.length > 0 ? `### Listed but not on models.dev (${gone.length})\n\nCheck whether each is retired or renamed, and whether the tiers that offer it need another model.\n\n${gone.map((g) => `- ${g}`).join("\n")}` : "",
	"",
	byHand.length > 0 ? `Kept as written, since models.dev doesn't list them: ${byHand.join(", ")}.` : "",
	"",
	fresh.length > 0 ? `### Released in the last ${NEW_WITHIN_DAYS} days and not listed (${fresh.length})\n\nAdd the ones Divergent should offer by hand.\n\n${fresh.join("\n")}` : "",
]
	.filter((line, i, all) => line !== "" || (all[i - 1] !== "" && i < all.length - 1))
	.join("\n");

console.log(report);
if (flag("--report")) writeFileSync(flag("--report")!, `${report}\n`);
if (flag("--new")) writeFileSync(flag("--new")!, fresh.length > 0 ? `${fresh.join("\n")}\n` : "");
