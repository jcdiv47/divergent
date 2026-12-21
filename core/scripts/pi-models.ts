// The chat models the pinned `pi-ai` knows, by provider: what the catalog may list. Shared by the check and sync scripts.

import { anthropicProvider } from "@earendil-works/pi-ai/providers/anthropic";
import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { MODEL_PROVIDERS } from "../src/agent/providers.ts";

const factories = { anthropic: anthropicProvider, deepseek: deepseekProvider, openai: openaiProvider, openrouter: openrouterProvider };

export const PROVIDERS = MODEL_PROVIDERS;

/** Model ids by provider. */
export const piModels: Record<string, Set<string>> = Object.fromEntries(
	PROVIDERS.map((provider) => [provider, new Set(factories[provider]().getModels().map((model) => model.id))]),
);

export const knows = (provider: string, id: string) => piModels[provider]?.has(id) === true;
