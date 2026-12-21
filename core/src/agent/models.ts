// Providers, keys and tiers (docs/architecture/runtime.md "Models and tiers"). Keys never enter JS: a provider with a
// key on this device resolves to the placeholder `pi-host-key:<provider>`, which the host's Rust fetch swaps for the
// Keychain key, only on requests to that provider's own hosts.

import { clampThinkingLevel, createModels, type MutableModels, type Provider } from "@earendil-works/pi-ai/models";
import type { ModelThinkingLevel } from "@earendil-works/pi-ai";
import { anthropicProvider } from "@earendil-works/pi-ai/providers/anthropic";
import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { native } from "../host/native.ts";
import { catalogDefault, listedModels, withCatalogData } from "./catalog.ts";
import type { ModelRef, Prefs, Tier } from "./state.ts";

import { MODEL_PROVIDERS, type ModelProvider } from "./providers.ts";

export { MODEL_PROVIDERS, type ModelProvider };
export const SERVICE_KEYS = ["brave", "amap"] as const;

const keyEnvironment: Record<string, string> = {
	ANTHROPIC_API_KEY: "anthropic",
	DEEPSEEK_API_KEY: "deepseek",
	OPENAI_API_KEY: "openai",
	OPENROUTER_API_KEY: "openrouter",
};

export type AvailableModel = {
	provider: string;
	id: string;
	name: string;
	vendor: string | null;
	reasoning: boolean;
	images: boolean;
	contextWindow: number;
	/** Dollars per million tokens. */
	cost: { input: number; output: number };
};

/** A `pi-ai` provider with the catalog's data fields laid over its models. Every model `pi-ai` knows stays callable,
 * so a saved choice the catalog no longer lists keeps working; Settings offers only the listed ones. */
function curated<P extends Provider>(provider: P): P {
	const chat = provider.getModels().map((model) => withCatalogData(provider.id, model));
	const all = provider.getAllModels?.().map((model) => ("type" in model && model.type !== "chat" ? model : withCatalogData(provider.id, model as never)));
	return { ...provider, getModels: () => chat, ...(all ? { getAllModels: () => all } : {}) };
}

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
		this.models.setProvider(curated(anthropicProvider()));
		this.models.setProvider(curated(deepseekProvider()));
		this.models.setProvider(curated(openaiProvider()));
		this.models.setProvider(curated(openrouterProvider()));
	}

	keyed(): ModelProvider[] {
		return MODEL_PROVIDERS.filter((provider) => native.hasSecret(provider));
	}

	/** The model a tier runs on: a saved choice whose provider has a key, else the default of a keyed provider. */
	resolve(prefs: Prefs, tier: Tier): ModelRef | undefined {
		const keyed = this.keyed();
		const saved = prefs.tiers[tier];
		if (saved !== undefined && keyed.includes(saved.provider as ModelProvider)) return saved;
		const preferred = prefs.primaryProvider as ModelProvider | undefined;
		const provider = preferred !== undefined && keyed.includes(preferred) ? preferred : keyed[0];
		if (provider === undefined) return undefined;
		const modelId = catalogDefault(provider, tier);
		return modelId === undefined ? undefined : { provider, modelId };
	}

	thinking(model: ModelRef, tier: Tier): ModelThinkingLevel {
		const resolved = this.models.getModel(model.provider, model.modelId);
		const level = TIER_THINKING[tier];
		return resolved === undefined ? level : clampThinkingLevel(resolved, level);
	}

	/** The catalog's models of keyed providers, in its order, for Profile and Models. A model `pi-ai` can't call is left
	 * out (the check script keeps that from happening). */
	available(): AvailableModel[] {
		return this.keyed().flatMap((provider) =>
			listedModels(provider).flatMap((listed) => {
				const model = this.models.getModel(provider, listed.id);
				if (model === undefined) return [];
				return [
					{
						provider,
						id: model.id,
						name: model.name,
						vendor: listed.vendor ?? null,
						reasoning: model.reasoning,
						images: model.input.includes("image"),
						contextWindow: model.contextWindow,
						cost: { input: model.cost.input, output: model.cost.output },
					},
				];
			}),
		);
	}

	modelName(ref: ModelRef | undefined): string {
		if (ref === undefined) return "";
		return this.models.getModel(ref.provider, ref.modelId)?.name ?? ref.modelId;
	}

	acceptsImages(ref: ModelRef | undefined): boolean {
		if (ref === undefined) return false;
		return this.models.getModel(ref.provider, ref.modelId)?.input.includes("image") ?? false;
	}
}
