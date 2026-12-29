// The model catalog (docs/architecture/runtime.md "The model catalog"): the models Divergent offers, their prices and
// limits, and what each tier offers of them. A tier offers setups: a model with an optional thinking level and, on
// OpenRouter, the upstream providers that serve it. `pi-ai` stays the engine: it knows how to call every model (its API,
// endpoint, thinking map and compatibility flags); the catalog only curates and overrides data fields. A model `pi-ai`
// doesn't know yet names a `base` it does know to be called like. Beside chat models it lists System One models, which
// answer typed questions and nothing else, for the `classifier` tier alone. Pure: no host access, so the check script and
// tests read it the same way.

import bundled from "../../catalog.json";
import type { Tier } from "./state.ts";

/** The format this build reads. */
export const CATALOG_VERSION = 3;

export const TIERS: readonly Tier[] = ["fast", "smart", "cheap", "classifier"];

/** Thinking levels a setup can name; the provider clamps one to what its model offers. */
export const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;
export type ThinkingLevel = (typeof THINKING_LEVELS)[number];

/** Where a tier with no setup for a provider looks next, in order (runtime.md "The model catalog"). */
export const TIER_FALLBACK: Record<Tier, readonly Tier[]> = { fast: [], smart: ["fast"], cheap: ["fast"], classifier: ["cheap", "fast"] };

export type CatalogCost = { input: number; output: number; cacheRead: number; cacheWrite: number };

/** What a listed model is for: `chat`, or `classifier` for a System One model. As `pi-ai` names them. */
export type CatalogType = "chat" | "classifier";

export type CatalogModel = {
	id: string;
	/** Absent for a chat model. */
	type?: "classifier";
	/** The name Settings shows. */
	name: string;
	/** Who makes the model, for a gateway that serves many makers (OpenRouter). */
	vendor?: string;
	/** A model `pi-ai` knows that this one is called like, for a model `pi-ai` doesn't know yet. */
	base?: string;
	contextWindow: number;
	/** The output cap of a chat model; a System One model writes nothing. */
	maxTokens?: number;
	/** Dollars per million tokens. */
	cost: CatalogCost;
};

/** One choice a tier offers. */
export type Setup = {
	/** One of the provider's catalog models. */
	model: string;
	/** Overrides the tier's own thinking level. */
	thinking?: ThinkingLevel;
	/** OpenRouter only: the upstream providers that may serve it, tried in this order and no others. */
	providers?: string[];
};

export type Catalog = {
	version: number;
	/** When it last changed, as `YYYY-MM-DDTHH:MM:SSZ`. */
	updated: string;
	/** Per provider, the models any tier offers. */
	models: Record<string, CatalogModel[]>;
	/** Per tier and provider, the setups Settings offers, in order; the first is the default. */
	tiers: Record<Tier, Record<string, Setup[]>>;
};

const UTC_TIME = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$/;

/** Whether an entry is a System One model. */
export const isClassifier = (entry: Pick<CatalogModel, "type"> | undefined): boolean => entry?.type === "classifier";

const isNumber = (value: unknown): value is number => typeof value === "number" && Number.isFinite(value) && value >= 0;

/**
 * Every rule the catalog must keep, as messages; empty when it keeps them all. `known` says whether `pi-ai` can call a
 * model as that type: a model it doesn't know must name a `base` it does.
 */
export function problems(catalog: unknown, providers: readonly string[], known: (provider: string, id: string, type: CatalogType) => boolean): string[] {
	const out: string[] = [];
	const c = catalog as Partial<Catalog> | null;
	if (c === null || typeof c !== "object") return ["The catalog is not an object"];
	if (c.version !== CATALOG_VERSION) out.push(`version is ${String(c.version)}; this build reads ${CATALOG_VERSION}`);
	if (typeof c.updated !== "string" || !UTC_TIME.test(c.updated)) out.push(`updated ${JSON.stringify(c.updated)} is not YYYY-MM-DDTHH:MM:SSZ`);

	const ids = new Map<string, Set<string>>();
	const classifiers = new Set<string>();
	for (const [provider, models] of Object.entries(c.models ?? {})) {
		if (!providers.includes(provider)) {
			out.push(`${provider} is not a model provider`);
			continue;
		}
		const seen = new Set<string>();
		ids.set(provider, seen);
		for (const m of Array.isArray(models) ? models : []) {
			const key = `${provider}/${m?.id}`;
			if (typeof m?.id !== "string" || m.id === "") {
				out.push(`${provider} lists a model without an id`);
				continue;
			}
			if (seen.has(m.id)) out.push(`${key} is listed twice`);
			seen.add(m.id);
			if (m.type !== undefined && m.type !== "classifier") out.push(`${key} type ${JSON.stringify(m.type)} is not "classifier", the only one written down`);
			const type: CatalogType = isClassifier(m) ? "classifier" : "chat";
			if (type === "classifier") classifiers.add(key);
			if (typeof m.name !== "string" || m.name.trim() === "") out.push(`${key} has no name`);
			if (m.vendor !== undefined && (typeof m.vendor !== "string" || m.vendor.trim() === "")) out.push(`${key} has an empty vendor`);
			if (!isNumber(m.contextWindow) || m.contextWindow === 0) out.push(`${key} has no context window`);
			if (type === "classifier") {
				if (m.maxTokens !== undefined) out.push(`${key} has an output cap, but a classifier writes nothing`);
			} else if (!isNumber(m.maxTokens) || m.maxTokens === 0) out.push(`${key} has no output cap`);
			const cost = m.cost as Partial<CatalogCost> | undefined;
			if (!cost || !isNumber(cost.input) || !isNumber(cost.output) || !isNumber(cost.cacheRead) || !isNumber(cost.cacheWrite)) out.push(`${key} has no complete cost`);
			if (m.base !== undefined) {
				if (typeof m.base !== "string" || !known(provider, m.base, type)) out.push(`${key}'s base ${String(m.base)} is not a ${type} model pi-ai knows`);
			} else if (!known(provider, m.id, type)) out.push(`${key} is not a ${type} model pi-ai knows, and names no base`);
		}
	}

	const offered = new Set<string>();
	const tiers = (c.tiers ?? {}) as Partial<Record<string, Record<string, Setup[]>>>;
	for (const tier of Object.keys(tiers)) if (!TIERS.includes(tier as Tier)) out.push(`${tier} is not a tier`);
	for (const tier of TIERS) {
		const byProvider = tiers[tier];
		if (byProvider === undefined || typeof byProvider !== "object") {
			out.push(`${tier} is missing (an empty object offers nothing)`);
			continue;
		}
		for (const [provider, setups] of Object.entries(byProvider)) {
			const models = ids.get(provider);
			if (models === undefined) {
				out.push(`${tier} offers ${provider}, which lists no models`);
				continue;
			}
			if (!Array.isArray(setups) || setups.length === 0) out.push(`${tier} offers no ${provider} setups; leave the provider out instead`);
			const seen = new Set<string>();
			for (const s of Array.isArray(setups) ? setups : []) {
				const key = `${tier} ${provider}/${s?.model}`;
				if (typeof s?.model !== "string" || !models.has(s.model)) {
					out.push(`${key} is not among ${provider}'s models`);
					continue;
				}
				if (seen.has(s.model)) out.push(`${key} is offered twice`);
				seen.add(s.model);
				offered.add(`${provider}/${s.model}`);
				if (classifiers.has(`${provider}/${s.model}`)) {
					if (tier !== "classifier") out.push(`${key} is a classifier, which only the classifier tier may offer`);
					if (s.thinking !== undefined || s.providers !== undefined) out.push(`${key} is a classifier, which takes no thinking level and no providers`);
				}
				if (s.thinking !== undefined && !THINKING_LEVELS.includes(s.thinking)) out.push(`${key} thinking ${JSON.stringify(s.thinking)} is not one of ${THINKING_LEVELS.join(", ")}`);
				if (s.providers !== undefined) {
					if (provider !== "openrouter") out.push(`${key} names providers, which only OpenRouter routes by`);
					else if (!Array.isArray(s.providers) || s.providers.length === 0 || s.providers.some((p) => typeof p !== "string" || p.trim() === ""))
						out.push(`${key} providers must be a non-empty list of provider slugs`);
					else if (new Set(s.providers).size !== s.providers.length) out.push(`${key} names a provider twice`);
				}
			}
		}
	}
	// Every provider with models must reach one for every tier, which falls back to `fast`.
	for (const provider of ids.keys()) if (!(tiers.fast?.[provider]?.length ?? 0)) out.push(`fast offers nothing for ${provider}, so its tiers have nothing to fall back to`);
	for (const [provider, models] of ids) for (const id of models) if (!offered.has(`${provider}/${id}`)) out.push(`${provider}/${id} is listed but no tier offers it`);
	return out;
}

/** The catalog this build carries. The check script keeps it valid, so it is read as is. */
export const catalog: Catalog = bundled as Catalog;

/** A provider's catalog models, or none. */
export function listedModels(provider: string): CatalogModel[] {
	return catalog.models[provider] ?? [];
}

/** The catalog entry for a model, if it lists it. */
export function catalogEntry(provider: string, id: string): CatalogModel | undefined {
	return listedModels(provider).find((m) => m.id === id);
}

/** The setups a tier offers for a provider: its own, or those of the first tier it falls back to that has any. */
export function tierSetups(tier: Tier, provider: string): Setup[] {
	for (const t of [tier, ...TIER_FALLBACK[tier]]) {
		const setups = catalog.tiers[t]?.[provider];
		if (setups?.length) return setups;
	}
	return [];
}

/** The setup a tier offers for a model, if it offers one. */
export function tierSetup(tier: Tier, provider: string, model: string): Setup | undefined {
	return tierSetups(tier, provider).find((s) => s.model === model);
}

/** Separates a setup's model from the tier in the id a routed setup is registered under. */
export const ROUTE_MARK = "@";

/** The id a setup runs under: its model's, or for a setup with providers one of its own, since the route travels with the
 * model `pi-ai` calls. */
export const setupModelId = (tier: Tier, setup: Setup): string => (setup.providers ? `${setup.model}${ROUTE_MARK}${tier}` : setup.model);

/** Every routed setup a tier reaches, its fallbacks' included, by the id it runs under there, for one provider. */
export function routedSetups(provider: string): { id: string; tier: Tier; setup: Setup }[] {
	return TIERS.flatMap((tier) => tierSetups(tier, provider).filter((s) => s.providers).map((setup) => ({ id: setupModelId(tier, setup), tier, setup })));
}

type DataFields = { type?: string; name: string; contextWindow?: number; maxTokens?: number; cost: CatalogCost & { tiers?: unknown } };

/** A `pi-ai` model with the catalog's data fields laid over it. How it is called (API, endpoint, thinking, compat) and
 * its long-context price tiers stay `pi-ai`'s. An entry covers only the model of its own type: `pi-ai` can know one id
 * as both. */
export function withCatalogData<M extends DataFields>(provider: string, model: M, id: string = (model as unknown as { id: string }).id): M {
	const e = catalogEntry(provider, id);
	if (e === undefined || (e.type ?? "chat") !== (model.type ?? "chat")) return model;
	return { ...model, name: e.name, contextWindow: e.contextWindow, ...(e.maxTokens === undefined ? {} : { maxTokens: e.maxTokens }), cost: { ...model.cost, ...e.cost } };
}
