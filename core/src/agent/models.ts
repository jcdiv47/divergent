// Providers, keys and tiers (docs/architecture/runtime.md "Models and tiers"). Keys never enter JS: a provider with a
// key on this device resolves to the placeholder `pi-host-key:<provider>`, which the host's Rust fetch swaps for the
// Keychain key, only on requests to that provider's own hosts.

import { clampThinkingLevel, createModels, type MutableModels } from "@earendil-works/pi-ai/models";
import type { Api, ClassifierApi, ClassifierModel, Model, ModelThinkingLevel } from "@earendil-works/pi-ai";
import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { native } from "../host/native.ts";
import { checkProvider } from "./checks.ts";
import { catalogEntry, isClassifier, ROUTE_MARK, setupModelId, type Setup, tierSetup, tierSetups } from "./catalog.ts";
import { curated } from "./curated.ts";
import type { ModelRef, Prefs, Tier } from "./state.ts";

import { MODEL_PROVIDERS, type ModelProvider } from "./providers.ts";

export { MODEL_PROVIDERS, type ModelProvider };
export const SERVICE_KEYS = ["brave", "amap"] as const;

const keyEnvironment: Record<string, string> = {
	DEEPSEEK_API_KEY: "deepseek",
	OPENAI_API_KEY: "openai",
	OPENROUTER_API_KEY: "openrouter",
};

/** One setup a tier offers for a keyed provider, for its model page. */
export type AvailableModel = {
	provider: string;
	/** The model's id: what a saved choice names. */
	id: string;
	name: string;
	vendor: string | null;
	reasoning: boolean;
	images: boolean;
	contextWindow: number;
	/** Dollars per million tokens. */
	cost: { input: number; output: number };
	/** The level it thinks at, after the provider's clamp. */
	thinking: ModelThinkingLevel;
	/** OpenRouter's upstream providers it is limited to, in order; empty for any. */
	providers: string[];
};

export const placeholder = (service: string) => `pi-host-key:${service}`;

/** Thinking follows the tier: `fast` thinks a little, `smart` more, the rest not at all. */
export const TIER_THINKING: Record<Tier, ModelThinkingLevel> = { fast: "low", smart: "medium", cheap: "off", classifier: "off" };

export class ModelSetup {
	readonly models: MutableModels;

	constructor() {
		this.models = createModels({
			authContext: {
				env: async (name) => {
					const provider = keyEnvironment[name];
					return provider !== undefined && native.hasSecret(provider) ? placeholder(provider) : undefined;
				},
				fileExists: async () => false,
			},
			identity: { attribution: { name: "Divergent", url: "https://divergent.dev" } },
		});
		this.models.setProvider(checkProvider());
		this.models.setProvider(curated(deepseekProvider()));
		this.models.setProvider(curated(openaiProvider()));
		this.models.setProvider(curated(openrouterProvider()));
	}

	keyed(): ModelProvider[] {
		return MODEL_PROVIDERS.filter((provider) => native.hasSecret(provider));
	}

	/** The provider a tier's default comes from: the welcome screen's choice while it has a key, then the other keyed
	 * providers in order, the first that offers the tier anything. The `classifier` tier takes the first whose default is a
	 * System One model, wherever it comes in that order, before a chat model that stands in for one. Here and below,
	 * `keyed` is `keyed()` for a caller that asks several things at once: each look reaches the device's key store. */
	private defaultSetup(prefs: Prefs, tier: Tier, keyed: readonly ModelProvider[]): { provider: ModelProvider; setup: Setup } | undefined {
		const preferred = prefs.primaryProvider as ModelProvider | undefined;
		const order = preferred !== undefined && keyed.includes(preferred) ? [preferred, ...keyed.filter((p) => p !== preferred)] : keyed;
		const defaults = order.flatMap((provider) => {
			const setup = tierSetups(tier, provider)[0];
			return setup === undefined ? [] : [{ provider, setup }];
		});
		return (tier === "classifier" ? defaults.find((d) => isClassifier(catalogEntry(d.provider, d.setup.model))) : undefined) ?? defaults[0];
	}

	/** The System One model a ref names, asked with `classify`; undefined when it names a chat model, or nothing. */
	classifier(ref: ModelRef): ClassifierModel<ClassifierApi> | undefined {
		const entry = catalogEntry(ref.provider, ref.modelId);
		// `pi-ai` can know one id as both: the catalog says which it lists, and an id it doesn't list is a chat model first.
		const chat = entry === undefined ? this.models.getModel(ref.provider, ref.modelId) !== undefined : !isClassifier(entry);
		return chat ? undefined : this.models.getModelOfType("classifier", ref.provider, ref.modelId);
	}

	/** The model a ref names for a tier. Only the `classifier` tier runs on a System One model: any other would send it a
	 * chat request. */
	model(ref: ModelRef, tier: Tier): Model<Api> | ClassifierModel<ClassifierApi> | undefined {
		const classifier = this.classifier(ref);
		if (classifier !== undefined) return tier === "classifier" ? classifier : undefined;
		return this.models.getModel(ref.provider, ref.modelId);
	}

	/** A tier's choice as Settings shows it: the saved one while its provider has a key, else the default. The model id
	 * is the setup's model, never a routed setup's own id. A System One model saved for a chat tier counts as none. */
	choice(prefs: Prefs, tier: Tier, keyed: readonly ModelProvider[] = this.keyed()): (ModelRef & { saved: boolean }) | undefined {
		const saved = prefs.tiers[tier];
		if (saved !== undefined && keyed.includes(saved.provider as ModelProvider) && (tier === "classifier" || this.classifier(saved) === undefined)) return { ...saved, saved: true };
		const d = this.defaultSetup(prefs, tier, keyed);
		return d === undefined ? undefined : { provider: d.provider, modelId: d.setup.model, saved: false };
	}

	/** The model a tier runs on, as the harness calls it: a routed setup under its own id. */
	resolve(prefs: Prefs, tier: Tier, keyed: readonly ModelProvider[] = this.keyed()): ModelRef | undefined {
		const c = this.choice(prefs, tier, keyed);
		if (c === undefined) return undefined;
		const setup = tierSetup(tier, c.provider, c.modelId);
		return { provider: c.provider, modelId: setup === undefined ? c.modelId : setupModelId(tier, setup) };
	}

	/** The level a tier's model thinks at: its setup's, else the tier's, clamped to what the model offers. */
	thinking(model: ModelRef, tier: Tier): ModelThinkingLevel {
		const at = model.modelId.lastIndexOf(ROUTE_MARK);
		const id = at > 0 && model.modelId.slice(at + 1) === tier ? model.modelId.slice(0, at) : model.modelId;
		const level = tierSetup(tier, model.provider, id)?.thinking ?? TIER_THINKING[tier];
		const resolved = this.models.getModel(model.provider, model.modelId);
		return resolved === undefined ? level : clampThinkingLevel(resolved, level);
	}

	private readonly availableCache = new Map<string, Record<Tier, AvailableModel[]>>();

	/** What each tier offers the keyed providers, in catalog order, for its model page. */
	available(keyed: readonly ModelProvider[] = this.keyed()): Record<Tier, AvailableModel[]> {
		const cacheKey = keyed.join(",");
		const cached = this.availableCache.get(cacheKey);
		if (cached !== undefined) return cached;
		const offers = (tier: Tier): AvailableModel[] =>
			keyed.flatMap((provider) =>
				tierSetups(tier, provider).flatMap((setup) => {
					const ref = { provider, modelId: setupModelId(tier, setup) };
					const model = this.model(ref, tier);
					if (model === undefined) return [];
					const reasoning = "reasoning" in model && model.reasoning;
					return [
						{
							provider,
							id: setup.model,
							name: model.name,
							vendor: catalogEntry(provider, setup.model)?.vendor ?? null,
							reasoning,
							images: model.input.includes("image"),
							contextWindow: model.contextWindow,
							cost: { input: model.cost.input, output: model.cost.output },
							thinking: reasoning ? this.thinking(ref, tier) : "off",
							providers: setup.providers ?? [],
						},
					];
				}),
			);
		const result = { fast: offers("fast"), smart: offers("smart"), cheap: offers("cheap"), classifier: offers("classifier") };
		this.availableCache.set(cacheKey, result);
		return result;
	}

	modelName(ref: ModelRef | undefined): string {
		if (ref === undefined) return "";
		return this.model(ref, "classifier")?.name ?? ref.modelId;
	}

	acceptsImages(ref: ModelRef | undefined): boolean {
		if (ref === undefined) return false;
		return this.models.getModel(ref.provider, ref.modelId)?.input.includes("image") ?? false;
	}
}
