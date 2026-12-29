// The chat and System One models the pinned `pi-ai` knows, by provider: what the catalog may list. Shared by the check
// and sync scripts.

import { deepseekProvider } from "@earendil-works/pi-ai/providers/deepseek";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { isModelType } from "@earendil-works/pi-ai/models";
import type { CatalogType } from "../src/agent/catalog.ts";
import { MODEL_PROVIDERS } from "../src/agent/providers.ts";

const factories = { deepseek: deepseekProvider, openai: openaiProvider, openrouter: openrouterProvider };

export const PROVIDERS = MODEL_PROVIDERS;

/** Model ids by provider and type; one id can be both. */
const piModels = Object.fromEntries(
	PROVIDERS.map((provider) => {
		const all = factories[provider]().getAllModels?.() ?? factories[provider]().getModels();
		const ids = (type: CatalogType) => new Set(all.filter((model) => isModelType(model, type)).map((model) => model.id));
		return [provider, { chat: ids("chat"), classifier: ids("classifier") }];
	}),
) as Record<string, Record<CatalogType, Set<string>>>;

export const knows = (provider: string, id: string, type: CatalogType = "chat") => piModels[provider]?.[type].has(id) === true;
