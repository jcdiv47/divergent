// The model catalog (docs/architecture/runtime.md "The model catalog"): which models each provider offers in Settings,
// in what order, each tier's default, and the prices and limits the sync keeps current. `pi-ai` stays the engine: it
// knows how to call every model (its API, endpoint, thinking map and compatibility flags); the catalog only curates
// that list and overrides data fields. Pure: no host access, so the check script and tests read it the same way.

import bundled from "../../catalog.json";
import type { Tier } from "./state.ts";

/** The format this build reads. */
export const CATALOG_VERSION = 1;

export const TIERS: readonly Tier[] = ["fast", "smart", "cheap", "classifier"];

export type CatalogCost = { input: number; output: number; cacheRead: number; cacheWrite: number };

export type CatalogModel = {
	id: string;
	/** The name Settings shows. */
	name: string;
	/** Who makes the model, for a gateway that serves many makers (OpenRouter). */
	vendor?: string;
	contextWindow: number;
	maxTokens: number;
	/** Dollars per million tokens. */
	cost: CatalogCost;
};

export type CatalogProvider = {
	/** Each tier's model while no choice is saved; each is one of `models`. */
	defaults: Record<Tier, string>;
	/** In the order Settings lists them. */
	models: CatalogModel[];
};

export type Catalog = {
	version: number;
	/** When it last changed, as `YYYY-MM-DDTHH:MM:SSZ`. */
	updated: string;
	providers: Record<string, CatalogProvider>;
};

const UTC_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value) && value >= 0;

/**
 * Every rule the catalog must keep, as messages; empty when it keeps them all. `known` says whether `pi-ai` can call a
 * model: a model it doesn't know can't be offered, since the catalog carries no way to call one.
 */
export function problems(catalog: unknown, providers: readonly string[], known: (provider: string, id: string) => boolean): string[] {
	const out: string[] = [];
	const c = catalog as Partial<Catalog> | null;
	if (c === null || typeof c !== "object") return ["The catalog is not an object"];
	if (c.version !== CATALOG_VERSION) out.push(`version is ${String(c.version)}; this build reads ${CATALOG_VERSION}`);
	if (typeof c.updated !== "string" || !UTC_TIME.test(c.updated)) out.push(`updated ${JSON.stringify(c.updated)} is not YYYY-MM-DDTHH:MM:SSZ`);
	const listed = c.providers ?? {};
	for (const provider of providers) if (!(provider in listed)) out.push(`${provider} is missing`);
	for (const [provider, entry] of Object.entries(listed)) {
		if (!providers.includes(provider)) {
			out.push(`${provider} is not a model provider`);
			continue;
		}
		const models = Array.isArray(entry?.models) ? entry.models : [];
		if (models.length === 0) out.push(`${provider} lists no models`);
		const seen = new Set<string>();
		for (const m of models) {
			const key = `${provider}/${m?.id}`;
			if (typeof m?.id !== "string" || m.id === "") {
				out.push(`${provider} lists a model without an id`);
				continue;
			}
			if (seen.has(m.id)) out.push(`${key} is listed twice`);
			seen.add(m.id);
			if (typeof m.name !== "string" || m.name.trim() === "") out.push(`${key} has no name`);
			if (m.vendor !== undefined && (typeof m.vendor !== "string" || m.vendor.trim() === "")) out.push(`${key} has an empty vendor`);
			if (!isNumber(m.contextWindow) || m.contextWindow === 0) out.push(`${key} has no context window`);
			if (!isNumber(m.maxTokens) || m.maxTokens === 0) out.push(`${key} has no output cap`);
			const cost = m.cost as Partial<CatalogCost> | undefined;
			if (!cost || !isNumber(cost.input) || !isNumber(cost.output) || !isNumber(cost.cacheRead) || !isNumber(cost.cacheWrite)) out.push(`${key} has no complete cost`);
			if (!known(provider, m.id)) out.push(`${key} is not a model pi-ai knows`);
		}
		for (const tier of TIERS) {
			const id = entry?.defaults?.[tier];
			if (typeof id !== "string") out.push(`${provider} has no ${tier} default`);
			else if (!seen.has(id)) out.push(`${provider}'s ${tier} default ${id} is not among its models`);
		}
	}
	return out;
}

/** The catalog this build carries. The check script keeps it valid, so it is read as is. */
export const catalog: Catalog = bundled as Catalog;

/** A provider's listed models, or none. */
export function listedModels(provider: string): CatalogModel[] {
	return catalog.providers[provider]?.models ?? [];
}

/** A tier's default model for a provider. */
export function catalogDefault(provider: string, tier: Tier): string | undefined {
	return catalog.providers[provider]?.defaults[tier];
}

/** The listed entry for a model, if the catalog lists it. */
export function catalogEntry(provider: string, id: string): CatalogModel | undefined {
	return listedModels(provider).find((m) => m.id === id);
}

type DataFields = { name: string; contextWindow: number; maxTokens: number; cost: CatalogCost & { tiers?: unknown } };

/** A `pi-ai` model with the catalog's data fields laid over it. How it is called (API, endpoint, thinking, compat) and
 * its long-context price tiers stay `pi-ai`'s. */
export function withCatalogData<M extends DataFields>(provider: string, model: M): M {
	const e = catalogEntry(provider, (model as unknown as { id: string }).id);
	if (e === undefined) return model;
	return { ...model, name: e.name, contextWindow: e.contextWindow, maxTokens: e.maxTokens, cost: { ...model.cost, ...e.cost } };
}
