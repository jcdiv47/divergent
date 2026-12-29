import { describe, expect, test } from "bun:test";
import { openaiProvider } from "@earendil-works/pi-ai/providers/openai";
import { openrouterProvider } from "@earendil-works/pi-ai/providers/openrouter";
import { createModels } from "@earendil-works/pi-ai/models";
import { catalog, isClassifier, problems, setupModelId, TIERS, tierSetups, withCatalogData } from "../src/agent/catalog.ts";
import { curated } from "../src/agent/curated.ts";
import { ModelSetup } from "../src/agent/models.ts";
import type { Prefs } from "../src/agent/state.ts";
import { keyed } from "./support/host.ts";
import { knows, PROVIDERS } from "../scripts/pi-models.ts";

const valid = () => structuredClone(catalog);

describe("the bundled catalog", () => {
	test("keeps every rule", () => {
		expect(problems(catalog, PROVIDERS, knows)).toEqual([]);
	});

	test("reaches a model for every tier of every provider it lists", () => {
		for (const provider of Object.keys(catalog.models)) for (const tier of TIERS) expect(tierSetups(tier, provider).length).toBeGreaterThan(0);
	});

	test("falls back down the tiers within a provider", () => {
		expect(tierSetups("cheap", "openai")).toEqual(catalog.tiers.fast.openai!);
		expect(tierSetups("classifier", "openai")).toEqual(catalog.tiers.fast.openai!);
	});

	test("offers a System One model for yes-or-no questions first, then the cheap chat models", () => {
		const [first, ...rest] = tierSetups("classifier", "openrouter");
		expect(first).toEqual({ model: "typesafe/jev-1.16" });
		expect(rest).toEqual(catalog.tiers.cheap.openrouter!);
	});
});

describe("problems", () => {
	test("finds a model pi-ai cannot call, and accepts one with a base it can", () => {
		const c = valid();
		c.models.openai!.push({ ...c.models.openai![0]!, id: "gpt-not-real" });
		c.tiers.fast.openai!.push({ model: "gpt-not-real" });
		expect(problems(c, PROVIDERS, knows)).toContain("openai/gpt-not-real is not a chat model pi-ai knows, and names no base");
		c.models.openai!.at(-1)!.base = "gpt-6-luna";
		expect(problems(c, PROVIDERS, knows)).toEqual([]);
	});

	test("finds a setup whose model isn't listed, and a listed model no tier offers", () => {
		const c = valid();
		c.tiers.smart.openai!.push({ model: "gpt-6.1-terra" });
		c.tiers.fast.openai = [{ model: "gpt-6.2-sol" }];
		const found = problems(c, PROVIDERS, knows);
		expect(found).toContain("smart openai/gpt-6.1-terra is not among openai's models");
		expect(found).toContain("openai/gpt-6-luna is listed but no tier offers it");
	});

	test("finds a bad thinking level and providers off OpenRouter", () => {
		const c = valid();
		c.tiers.fast.openai![0] = { model: "gpt-6-luna", thinking: "huge" as never, providers: ["azure"] };
		const found = problems(c, PROVIDERS, knows);
		expect(found.some((p) => p.startsWith("fast openai/gpt-6-luna thinking"))).toBe(true);
		expect(found).toContain("fast openai/gpt-6-luna names providers, which only OpenRouter routes by");
	});

	test("finds a provider with nothing to fall back to, a duplicate and a bad time", () => {
		const c = valid();
		delete c.tiers.fast.deepseek;
		c.models.deepseek!.push(c.models.deepseek![0]!);
		c.updated = "yesterday";
		const found = problems(c, PROVIDERS, knows);
		expect(found).toContain("fast offers nothing for deepseek, so its tiers have nothing to fall back to");
		expect(found).toContain("deepseek/deepseek-flash is listed twice");
		expect(found.some((p) => p.startsWith("updated"))).toBe(true);
	});

	test("keeps a classifier in its own tier, without an output cap, a thinking level or providers", () => {
		const jev = "typesafe/jev-1.16";
		const c = valid();
		c.tiers.cheap.openrouter!.push({ model: jev });
		c.tiers.classifier.openrouter![0] = { model: jev, providers: ["typesafe"] };
		c.models.openrouter!.find((m) => m.id === jev)!.maxTokens = 1;
		const found = problems(c, PROVIDERS, knows);
		expect(found).toContain(`cheap openrouter/${jev} is a classifier, which only the classifier tier may offer`);
		expect(found).toContain(`classifier openrouter/${jev} is a classifier, which takes no thinking level and no providers`);
		expect(found).toContain(`openrouter/${jev} has an output cap, but a classifier writes nothing`);
		expect(found.length).toBe(3);
	});

	test("knows a model only as what it is, and a chat model needs its output cap", () => {
		expect(knows("openrouter", "typesafe/jev-1.16", "classifier")).toBe(true);
		expect(knows("openrouter", "typesafe/jev-1.16")).toBe(false);
		expect(knows("openrouter", "qwen/qwen3.5-9b", "classifier")).toBe(false);
		const c = valid();
		delete c.models.openrouter!.find(isClassifier)!.type;
		c.models.openrouter![0]!.type = "classifier";
		const found = problems(c, PROVIDERS, knows);
		expect(found).toContain("openrouter/typesafe/jev-1.16 is not a chat model pi-ai knows, and names no base");
		expect(found).toContain("openrouter/typesafe/jev-1.16 has no output cap");
		expect(found).toContain(`openrouter/${c.models.openrouter![0]!.id} is not a classifier model pi-ai knows, and names no base`);
	});

	test("finds an incomplete cost", () => {
		const c = valid();
		(c.models.openai![0]!.cost as Record<string, unknown>).cacheRead = undefined;
		expect(problems(c, PROVIDERS, knows).some((p) => p.endsWith("has no complete cost"))).toBe(true);
	});
});

describe("withCatalogData", () => {
	const listed = catalog.models.openai![0]!;
	const piModel = { id: listed.id, name: "Old name", contextWindow: 1, maxTokens: 1, api: "openai-responses", cost: { input: 99, output: 99, cacheRead: 9, cacheWrite: 9, tiers: [{ inputTokensAbove: 1 }] } };

	test("lays the catalog's data fields over a listed model and keeps the rest", () => {
		const out = withCatalogData("openai", piModel);
		expect(out.name).toBe(listed.name);
		expect(out.contextWindow).toBe(listed.contextWindow);
		expect(out.cost.input).toBe(listed.cost.input);
		expect(out.cost.tiers).toEqual(piModel.cost.tiers);
		expect(out.api).toBe("openai-responses");
	});

	test("leaves a model the catalog doesn't list as pi-ai has it", () => {
		const other = { ...piModel, id: "gpt-6.1-terra" };
		expect(withCatalogData("openai", other)).toBe(other);
	});
});

describe("the curated provider", () => {
	/** The request body OpenRouter would get, caught before it is sent. */
	async function payloadFor(id: string, reasoning: string) {
		const provider = curated(openrouterProvider());
		const model = provider.getModels().find((m) => m.id === id)!;
		let payload: Record<string, unknown> | undefined;
		const stream = provider.streamSimple(model, { messages: [{ role: "user", content: "hi", timestamp: 0 }] } as never, {
			apiKey: "test",
			reasoning,
			onPayload: (body: unknown) => {
				payload = body as Record<string, unknown>;
				throw new Error("caught");
			},
		} as never);
		for await (const event of stream) if (event.type === "error" || event.type === "done") break;
		return payload!;
	}

	test("adds a model pi-ai doesn't know from its base, with the catalog's data", () => {
		const model = curated(openrouterProvider()).getModels().find((m) => m.id === "deepseek/deepseek-v4.1-flash-1214")!;
		const entry = catalog.models.openrouter!.find((m) => m.id === model.id)!;
		expect(model.name).toBe(entry.name);
		expect(model.cost.input).toBe(entry.cost.input);
		expect(model.reasoning).toBe(true);
	});

	test("sends a routed setup as its model, its providers in order and no others, at its thinking level", async () => {
		const fast = catalog.tiers.fast.openrouter!.find((s) => s.providers)!;
		const body = await payloadFor(setupModelId("fast", fast), fast.thinking!);
		expect(body.model).toBe(fast.model);
		expect(body.provider).toEqual({ order: fast.providers, allow_fallbacks: false });
		expect(body.reasoning).toEqual({ effort: fast.thinking });

		const smart = catalog.tiers.smart.openrouter!.find((s) => s.providers)!;
		expect((await payloadFor(setupModelId("smart", smart), smart.thinking!)).provider).toEqual({ order: smart.providers, allow_fallbacks: false });
	});

	test("leaves an unrouted model's request to OpenRouter's own routing", async () => {
		const body = await payloadFor("qwen/qwen4-35b-a3b", "low");
		expect(body.model).toBe("qwen/qwen4-35b-a3b");
		expect(body.provider).toBeUndefined();
	});

	test("keeps every model pi-ai knows callable", () => {
		const ids = new Set(curated(openaiProvider()).getModels().map((m) => m.id));
		expect(ids.has("gpt-6.1-terra")).toBe(true);
	});
});

describe("System One models", () => {
	const jev = { provider: "openrouter", modelId: "typesafe/jev-1.16" };
	const prefs = (tiers: Partial<Prefs["tiers"]> = {}, primaryProvider?: string) => ({ tiers, primaryProvider }) as Prefs;

	test("get the catalog's data and stay out of the chat models", () => {
		const models = createModels();
		models.setProvider(curated(openrouterProvider()));
		const entry = catalog.models.openrouter!.find((m) => m.id === jev.modelId)!;
		const model = models.getModelOfType("classifier", jev.provider, jev.modelId)!;
		expect(model.name).toBe(entry.name);
		expect(model.cost).toMatchObject(entry.cost);
		expect(model.contextWindow).toBe(entry.contextWindow);
		expect(models.getModel(jev.provider, jev.modelId)).toBeUndefined();
	});

	test("leave alone a chat model's namesake", () => {
		const models = createModels();
		models.setProvider(curated(openaiProvider()));
		const known = openaiProvider().getAllModels!().find((m) => m.id === "gpt-6-luna" && "type" in m && m.type === "classifier")!;
		expect(models.getModelOfType("classifier", "openai", "gpt-6-luna")).toEqual(known as never);
		expect(models.getModel("openai", "gpt-6-luna")!.maxTokens).toBe(catalog.models.openai![0]!.maxTokens!);
	});

	test("run the classifier tier wherever a key reaches one, and a chat model stands in elsewhere", () => {
		const setup = new ModelSetup();
		expect(setup.resolve(prefs({}, "deepseek"), "classifier", ["openai", "openrouter", "deepseek"])).toEqual(jev);
		// The other tiers keep to the preferred provider.
		expect(setup.resolve(prefs({}, "deepseek"), "cheap", ["openai", "openrouter", "deepseek"])!.provider).toBe("deepseek");
		const alone = setup.resolve(prefs(), "classifier", ["openai"])!;
		expect(alone).toEqual({ provider: "openai", modelId: "gpt-6-luna" });
		expect(setup.classifier(alone)).toBeUndefined();
		expect(setup.classifier(jev)?.type).toBe("classifier");
		// A saved chat model stays the person's choice.
		const saved = { provider: "openrouter", modelId: "qwen/qwen3.5-9b" };
		expect(setup.resolve(prefs({ classifier: saved }), "classifier", ["openrouter"])).toEqual(saved);
	});

	test("never answer for a chat tier, whatever was saved", () => {
		const setup = new ModelSetup();
		for (const tier of ["fast", "smart", "cheap"] as const) {
			expect(setup.choice(prefs({ [tier]: jev }), tier, ["openrouter"])).toMatchObject({ modelId: tierSetups(tier, "openrouter")[0]!.model, saved: false });
			expect(setup.model(jev, tier)).toBeUndefined();
			for (const m of setup.available(["openai", "openrouter", "deepseek"])[tier]) expect(m.id).not.toBe(jev.modelId);
		}
		expect(setup.acceptsImages(jev)).toBe(false);
	});

	test("are listed for Settings with their maker, price and context, and no thinking", () => {
		keyed.add("openrouter");
		const setup = new ModelSetup();
		const [first] = setup.available().classifier;
		keyed.clear();
		expect(first).toMatchObject({ provider: "openrouter", id: jev.modelId, name: "Jev 1.16", vendor: "TypeSafe", contextWindow: 262144, cost: { input: catalog.models.openrouter!.find(isClassifier)!.cost.input, output: 0 }, reasoning: false, thinking: "off", providers: [] });
		expect(setup.modelName(jev)).toBe("Jev 1.16");
		expect(setup.thinking(jev, "classifier")).toBe("off");
	});
});
