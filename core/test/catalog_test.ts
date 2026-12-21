import { describe, expect, test } from "bun:test";
import { catalog, catalogDefault, withCatalogData, problems, TIERS } from "../src/agent/catalog.ts";
import { knows, PROVIDERS } from "../scripts/pi-models.ts";

const valid = () => structuredClone(catalog);

describe("the bundled catalog", () => {
	test("keeps every rule", () => {
		expect(problems(catalog, PROVIDERS, knows)).toEqual([]);
	});

	test("has a default for every tier of every provider", () => {
		for (const provider of PROVIDERS) for (const tier of TIERS) expect(catalogDefault(provider, tier)).toBeString();
	});

	test("curates OpenRouter to named makers", () => {
		const models = catalog.providers.openrouter!.models;
		expect(models.length).toBeLessThan(60);
		for (const m of models) {
			expect(m.vendor).toBeString();
			expect(m.id.startsWith("~")).toBe(false);
			expect(m.id).not.toMatch(/:(free|tee)$/);
		}
	});
});

describe("problems", () => {
	test("finds a model pi-ai cannot call", () => {
		const c = valid();
		c.providers.openai!.models.push({ ...c.providers.openai!.models[0]!, id: "gpt-not-real" });
		expect(problems(c, PROVIDERS, knows)).toContain("openai/gpt-not-real is not a model pi-ai knows");
	});

	test("finds a default that is not listed", () => {
		const c = valid();
		c.providers.anthropic!.defaults.fast = "claude-opus-4-5";
		expect(problems(c, PROVIDERS, knows)).toContain("anthropic's fast default claude-opus-4-5 is not among its models");
	});

	test("finds a duplicate, a missing provider and a bad time", () => {
		const c = valid();
		c.providers.deepseek!.models.push(c.providers.deepseek!.models[0]!);
		delete (c.providers as Record<string, unknown>).openrouter;
		c.updated = "yesterday";
		const found = problems(c, PROVIDERS, knows);
		expect(found).toContain("deepseek/deepseek-flash is listed twice");
		expect(found).toContain("openrouter is missing");
		expect(found.some((p) => p.startsWith("updated"))).toBe(true);
	});

	test("finds an incomplete cost", () => {
		const c = valid();
		(c.providers.openai!.models[0]!.cost as Record<string, unknown>).cacheRead = undefined;
		expect(problems(c, PROVIDERS, knows).some((p) => p.endsWith("has no complete cost"))).toBe(true);
	});
});

describe("withCatalogData", () => {
	const listed = catalog.providers.anthropic!.models[0]!;
	const piModel = { id: listed.id, name: "Old name", contextWindow: 1, maxTokens: 1, api: "anthropic-messages", cost: { input: 99, output: 99, cacheRead: 9, cacheWrite: 9, tiers: [{ inputTokensAbove: 1 }] } };

	test("lays the catalog's data fields over a listed model and keeps the rest", () => {
		const out = withCatalogData("anthropic", piModel);
		expect(out.name).toBe(listed.name);
		expect(out.contextWindow).toBe(listed.contextWindow);
		expect(out.cost.input).toBe(listed.cost.input);
		expect(out.cost.tiers).toEqual(piModel.cost.tiers);
		expect(out.api).toBe("anthropic-messages");
	});

	test("leaves a model the catalog doesn't list as pi-ai has it", () => {
		const other = { ...piModel, id: "claude-opus-4-5" };
		expect(withCatalogData("anthropic", other)).toBe(other);
	});
});
