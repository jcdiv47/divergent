// The model providers (docs/architecture/runtime.md "Providers and keys"). Kept apart from the host so the catalog's
// scripts and tests can read it.

export const MODEL_PROVIDERS = ["openai", "anthropic", "openrouter", "deepseek"] as const;
export type ModelProvider = (typeof MODEL_PROVIDERS)[number];
