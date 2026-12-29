// A `pi-ai` provider shaped by the model catalog (runtime.md "The model catalog"). Pure: no host access, so tests build
// one over the real provider and read the request it would send.

import { isModelType, type Provider } from "@earendil-works/pi-ai/models";
import { isClassifier, listedModels, routedSetups, withCatalogData } from "./catalog.ts";

type ChatModel = ReturnType<Provider["getModels"]>[number];

/**
 * A `pi-ai` provider shaped by the catalog: its data fields over every listed model, models `pi-ai` doesn't know yet
 * built from their `base`, and each routed setup registered under its own id, its route in `compat` (`pi-ai` sends
 * that as OpenRouter's `provider` preferences). The id goes back to the model's before a request leaves. System One
 * models get the same data and bases, and stay out of the chat models; they have no routes. Every model
 * `pi-ai` knows stays callable, so a saved choice the catalog no longer offers keeps working.
 */
export function curated<P extends Provider>(provider: P): P {
	const known = provider.getModels().map((model) => withCatalogData(provider.id, model));
	const byId = new Map(known.map((m) => [m.id, m]));
	const added = listedModels(provider.id).flatMap((entry) => {
		const base = isClassifier(entry) || entry.base === undefined || byId.has(entry.id) ? undefined : byId.get(entry.base);
		return base === undefined ? [] : [withCatalogData(provider.id, { ...base, id: entry.id }, entry.id)];
	});
	for (const m of added) byId.set(m.id, m);
	const real = new Map<string, string>();
	const routed = routedSetups(provider.id).flatMap(({ id, setup }) => {
		const model = byId.get(setup.model);
		if (model === undefined) return [];
		real.set(id, setup.model);
		const compat = { ...(model as { compat?: object }).compat, openRouterRouting: { order: setup.providers, allow_fallbacks: false } };
		return [{ ...model, id, compat } as ChatModel];
	});
	const chat = [...known, ...added, ...routed];
	const others = (provider.getAllModels?.() ?? []).filter((model) => !isModelType(model, "chat")).map((model) => (isModelType(model, "classifier") ? withCatalogData(provider.id, model) : model));
	for (const entry of listedModels(provider.id)) {
		if (!isClassifier(entry) || entry.base === undefined) continue;
		const classifiers = others.filter((model) => isModelType(model, "classifier"));
		const base = classifiers.some((m) => m.id === entry.id) ? undefined : classifiers.find((m) => m.id === entry.base);
		if (base !== undefined) others.push(withCatalogData(provider.id, { ...base, id: entry.id }, entry.id));
	}
	const callable = <M extends { id: string }>(model: M): M => {
		const id = real.get(model.id);
		return id === undefined ? model : { ...model, id };
	};
	const wrapped: Provider = {
		...provider,
		getModels: () => chat,
		getAllModels: () => [...chat, ...others],
		stream: (model, context, options) => provider.stream(callable(model), context, options),
		streamSimple: (model, context, options) => provider.streamSimple(callable(model), context, options),
		...(provider.fetchDeferred ? { fetchDeferred: (model, handle, options) => provider.fetchDeferred!(callable(model), handle, options) } : {}),
		...(provider.cancelDeferred ? { cancelDeferred: (model, handle, options) => provider.cancelDeferred!(callable(model), handle, options) } : {}),
	};
	return wrapped as P;
}
