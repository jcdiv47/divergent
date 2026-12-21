// Providers, keys and tiers (docs/architecture/runtime.md "Models and tiers"). Keys never enter JS: a provider with a
// key on this device resolves to the placeholder `pi-host-key:<provider>`, which the host's Rust fetch swaps for the
// Keychain key, only on requests to that provider's own hosts.

import { clampThinkingLevel, createModels, type MutableModels } from "@earendil-works/pi-ai/models";
import type { ModelThinkingLevel } from "@earendil-works/pi-ai";
import { anthropicProvider } from "@earendil-works/pi-ai/providers/anthropic";
import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { native } from "../host/native.ts";
import type { ModelRef, Prefs, Tier } from "./state.ts";

export const MODEL_PROVIDERS = ["openai", "anthropic", "openrouter", "deepseek"] as const;
export type ModelProvider = (typeof MODEL_PROVIDERS)[number];
export const SERVICE_KEYS = ["brave", "amap"] as const;

const keyEnvironment: Record<string, string> = {
	ANTHROPIC_API_KEY: "anthropic",
	DEEPSEEK_API_KEY: "deepseek",
	OPENAI_API_KEY: "openai",
	OPENROUTER_API_KEY: "openrouter",
};

export const placeholder = (service: string) => `pi-host-key:${service}`;

/** Each provider's default model per tier, used while no choice is saved. */
const DEFAULTS: Record<ModelProvider, Record<Tier, string>> = {
	deepseek: { fast: "deepseek-flash", smart: "deepseek-v4-pro", cheap: "deepseek-flash", classifier: "deepseek-flash" },
	openai: { fast: "gpt-6-luna", smart: "gpt-6.2-sol", cheap: "gpt-6-luna", classifier: "gpt-6-luna" },
	anthropic: { fast: "claude-haiku-5-5", smart: "claude-sonnet-5-5", cheap: "claude-haiku-5-5", classifier: "claude-haiku-5-5" },
	openrouter: {
		fast: "deepseek/deepseek-v4.1-flash",
		smart: "anthropic/claude-sonnet-5.5",
		cheap: "deepseek/deepseek-v4.1-flash",
		classifier: "deepseek/deepseek-v4.1-flash",
	},
};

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
		this.models.setProvider(anthropicProvider());
		this.models.setProvider(deepseekProvider());
		this.models.setProvider(openaiProvider());
		this.models.setProvider(openrouterProvider());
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
		return { provider, modelId: DEFAULTS[provider][tier] };
	}

	thinking(model: ModelRef, tier: Tier): ModelThinkingLevel {
		const resolved = this.models.getModel(model.provider, model.modelId);
		const level = TIER_THINKING[tier];
		return resolved === undefined ? level : clampThinkingLevel(resolved, level);
	}

	/** Chat models of keyed providers, for Profile and Models. */
	available(): { provider: string; id: string; name: string; reasoning: boolean; images: boolean; cost: number }[] {
		return this.keyed().flatMap((provider) =>
			this.models
				.getModels(provider)
				.filter((model) => provider !== "openrouter" || /^(openai|anthropic|deepseek|google)\//.test(model.id))
				.map((model) => ({
					provider,
					id: model.id,
					name: model.name,
					reasoning: model.reasoning,
					images: model.input.includes("image"),
					cost: model.cost.output,
				})),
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
