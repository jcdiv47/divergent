// Artifacts: schema + data + pure JS logic + declarative views (docs/architecture/artifacts.md). Logic runs only in
// divergent-host, in a fresh native QuickJS runtime per call with an injected `std`; renderers bind a plain JSON view
// model and evaluate nothing.

import { native } from "../host/native.ts";
import { localZone } from "../host/zone.ts";
import { BLUEPRINTS } from "./prompts.ts";
import { firstError } from "./schema.ts";
import type { ArtifactRecord } from "./state.ts";
import { refuse } from "./said.ts";

/** The injected library, as source: evaluated in the logic sandbox before the artifact's own logic. */
const STD_SOURCE = String.raw`
const __pad = (n) => String(n).padStart(2, "0");
const __parse = (iso) => { const [y, m, d] = String(iso).slice(0, 10).split("-").map(Number); return Date.UTC(y, m - 1, d); };
const __iso = (ms) => { const d = new Date(ms); return d.getUTCFullYear() + "-" + __pad(d.getUTCMonth() + 1) + "-" + __pad(d.getUTCDate()); };
const __months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"];
const __days = ["Sun","Mon","Tue","Wed","Thu","Fri","Sat"];
let __seq = 0;
const std = Object.freeze({
  id: () => Math.random().toString(36).slice(2, 8) + (++__seq).toString(36),
  remove: (list, id) => list.filter((x) => x.id !== id),
  toggle: (list, match, item) => (list.some(match) ? list.filter((x) => !match(x)) : [...list, item]),
  upsert: (list, item, key = "id") => (list.some((x) => x[key] === item[key]) ? list.map((x) => (x[key] === item[key] ? { ...x, ...item } : x)) : [...list, item]),
  groupBy: (list, key) => list.reduce((acc, x) => { const k = typeof key === "function" ? key(x) : x[key]; (acc[k] ??= []).push(x); return acc; }, {}),
  sum: (list, key) => list.reduce((acc, x) => acc + (key === undefined ? Number(x) || 0 : Number(x[key]) || 0), 0),
  streak: (days, today) => {
    const set = new Set(days);
    let day = set.has(today) ? today : __iso(__parse(today) - 86400000);
    let n = 0;
    while (set.has(day)) { n++; day = __iso(__parse(day) - 86400000); }
    return n;
  },
  dates: Object.freeze({
    today: () => __ctx.today,
    addDays: (iso, n) => __iso(__parse(iso) + n * 86400000),
    lastDays: (n, today) => Array.from({ length: n }, (_, i) => __iso(__parse(today ?? __ctx.today) - (n - 1 - i) * 86400000)),
    week: (today) => { const t = __parse(today ?? __ctx.today); const dow = (new Date(t).getUTCDay() + 6) % 7; return Array.from({ length: 7 }, (_, i) => __iso(t - (dow - i) * 86400000)); },
  }),
  fmt: Object.freeze({
    number: (n, digits = 2) => { if (typeof n !== "number" || !Number.isFinite(n)) return String(n ?? ""); const f = Math.round(n * 10 ** digits) / 10 ** digits; const [i, d] = String(Math.abs(f)).split("."); return (f < 0 ? "-" : "") + i.replace(/\B(?=(\d{3})+(?!\d))/g, ",") + (d ? "." + d : ""); },
    delta: (n) => (n > 0 ? "+" : n < 0 ? "−" : "±") + std.fmt.number(Math.abs(n)),
    date: (iso, style) => { if (!iso) return ""; const t = __parse(iso); const d = new Date(t); const base = __months[d.getUTCMonth()] + " " + d.getUTCDate(); const year = d.getUTCFullYear() !== Number(__ctx.today.slice(0, 4)) ? ", " + d.getUTCFullYear() : ""; return style === "short" ? base + year : __days[d.getUTCDay()] + ", " + base + year; },
    time: (hhmm) => { const [h, m] = String(hhmm).split(":").map(Number); if (!Number.isFinite(h)) return String(hhmm); return (h % 12 || 12) + ":" + __pad(m || 0) + " " + (h < 12 ? "AM" : "PM"); },
    relative: (iso, today) => { const days = Math.round((__parse(iso) - __parse(today ?? __ctx.today)) / 86400000); if (days === 0) return "today"; if (days === 1) return "tomorrow"; if (days === -1) return "yesterday"; return days > 0 ? "in " + days + " days" : -days + " days ago"; },
    money: (n, currency = "") => currency + std.fmt.number(n, 2),
  }),
});
`;

/** Turns `export function`/`export const` into plain declarations so a module body runs as a script. */
function moduleBody(logic: string): string {
	return logic.replace(/\bexport\s+(function|const|let|async\s+function)\s/g, "$1 ");
}

type Ctx = { now: number; today: string; tz: string; locale: string };

export function logicContext(now = Date.now()): Ctx {
	const tz = localZone();
	const today = new Intl.DateTimeFormat("en-CA", { timeZone: tz, year: "numeric", month: "2-digit", day: "2-digit" }).format(now);
	return { now, today, tz, locale: "en-US" };
}

/** Runs the logic. `timed`: it read the time (`ctx.now`, `Date`) or a random number, which is seeded by the time, so the
 * same call at another moment may answer something else. */
function runLogic(logic: string, call: { kind: "derive" | "action" | "actions" | "migrate"; name?: string; data: unknown; args?: unknown }, ctx: Ctx): { value: unknown; timed: boolean } {
	const seed = ctx.now % 2147483647;
	const program = `
const __ctx = ${JSON.stringify(ctx)};
const __clock = { read: false };
(() => {
  let s = ${seed} || 1;
  const N = __ctx.now;
  const now = () => { __clock.read = true; return N; };
  const keep = (value) => Object.defineProperty(__ctx, "now", { value, writable: true, enumerable: true, configurable: true });
  Object.defineProperty(__ctx, "now", { get: now, set: keep, enumerable: true, configurable: true });
  Math.random = () => { __clock.read = true; s = (s * 16807) % 2147483647; return (s - 1) / 2147483646; };
  const Clock = Date;
  Clock.now = now;
  globalThis.Date = new Proxy(Clock, {
    construct: (target, args, as) => Reflect.construct(target, args.length === 0 ? [now()] : args, as),
    apply: () => new Clock(now()).toString(),
  });
  Clock.prototype.constructor = globalThis.Date;
  const timer = globalThis.performance;
  if (timer !== undefined) Object.defineProperty(globalThis, "performance", { get: () => { __clock.read = true; return timer; }, configurable: true });
})();
${STD_SOURCE}
${moduleBody(logic)}
;(() => {
  const call = ${JSON.stringify(call)};
  let value;
  if (call.kind === "derive") value = typeof derive === "function" ? derive(call.data, __ctx) : call.data;
  else if (call.kind === "actions") value = typeof actions === "object" && actions !== null ? Object.keys(actions) : [];
  else if (call.kind === "migrate") value = typeof migrate === "function" ? migrate(call.data, call.args) : call.data;
  else {
    const table = typeof actions === "object" && actions !== null ? actions : {};
    const action = table[call.name];
    if (typeof action !== "function") throw new Error("No action " + call.name);
    value = action(call.data, call.args ?? {}, __ctx);
  }
  const json = JSON.stringify(value === undefined ? null : value);
  return '{"timed":' + __clock.read + ',"value":' + json + "}";
})()`;
	return JSON.parse(native.logicRun(program));
}

export type ViewModel = { summary: string; [key: string]: unknown };

/** The view model: `derive(data)`, or the data itself for an artifact without logic. */
export function derive(artifact: Pick<ArtifactRecord, "logic" | "data">, ctx = logicContext()): ViewModel {
	return derived(artifact, ctx).model;
}

/** `lasts`: the model is the same all day, so it can be kept until the artifact changes. */
function derived(artifact: Pick<ArtifactRecord, "logic" | "data">, ctx: Ctx): { model: ViewModel; lasts: boolean } {
	if (artifact.logic === undefined || artifact.logic.trim() === "") {
		const data = artifact.data as Record<string, unknown>;
		// Nothing ran, and what it holds is the store's: not worth keeping.
		return { model: { summary: typeof data?.summary === "string" ? data.summary : "", ...(data ?? {}) }, lasts: false };
	}
	const { value, timed } = runLogic(artifact.logic, { kind: "derive", data: artifact.data }, ctx) as { value: ViewModel; timed: boolean };
	return { model: { ...value, summary: typeof value?.summary === "string" ? value.summary : "" }, lasts: !timed };
}

/** The names of the actions the logic declares. */
export function actionNames(artifact: Pick<ArtifactRecord, "logic">): string[] {
	if (artifact.logic === undefined || artifact.logic.trim() === "") return [];
	return runLogic(artifact.logic, { kind: "actions", data: null }, logicContext()).value as string[];
}

export function act(artifact: ArtifactRecord, action: string, args: unknown, ctx = logicContext()): unknown {
	if (artifact.logic === undefined) throw refuse("artifact.noActions");
	const next = runLogic(artifact.logic, { kind: "action", name: action, data: artifact.data, args }, ctx).value;
	const error = firstError(artifact.schema, next);
	if (error !== undefined) throw new Error(`The result doesn't fit the artifact's schema: ${error}`);
	return next;
}

const NODES = new Set([
	"Stack", "Row", "Grid", "Section", "Divider", "Card", "Columns", "Tabs", "Disclosure",
	"Text", "Markdown", "Image", "Icon", "Badge", "Avatar", "KeyValue",
	"List", "Table", "Metric", "Progress", "Chart", "Timeline", "Map", "Lanes",
	"Check", "Toggle", "Button", "Stepper", "TextField", "Picker", "Slider", "Menu", "Form",
	"Search", "Choice", "Use",
]);

/** Expands every `Use` so renderers see plain trees (artifacts.md "Components"). */
export function expand(node: unknown, components: Record<string, unknown> = {}, depth = 0): unknown {
	if (depth > 6) throw new Error("Components nest more than six deep");
	if (Array.isArray(node)) return node.map((child) => expand(child, components, depth));
	if (node === null || typeof node !== "object") return node;
	const entries = Object.entries(node as Record<string, unknown>);
	if (entries.length >= 1 && entries[0]![0] === "Use") {
		const use = entries[0]![1];
		const name = typeof use === "string" ? use : (use as { name?: string })?.name;
		const component = name === undefined ? undefined : components[name];
		if (component === undefined) throw new Error(`Unknown component ${name}`);
		const expanded = expand(component, components, depth + 1) as Record<string, unknown>;
		const extra = Object.fromEntries(entries.slice(1));
		const [kind, props] = Object.entries(expanded)[0] ?? [];
		if (kind !== undefined && (extra.when !== undefined || extra.unless !== undefined)) {
			return { [kind]: { ...(typeof props === "object" && props !== null && !Array.isArray(props) ? props : { children: props }), ...extra } };
		}
		return expanded;
	}
	return Object.fromEntries(entries.map(([key, value]) => [key, expand(value, components, depth)]));
}

/** The first problem in a view tree, by path. */
export function viewError(node: unknown, path: string): string | undefined {
	if (Array.isArray(node)) {
		for (let index = 0; index < node.length; index++) {
			const error = viewError(node[index], `${path}[${index}]`);
			if (error !== undefined) return error;
		}
		return undefined;
	}
	if (node === null || typeof node !== "object") return undefined;
	const keys = Object.keys(node as object);
	const kind = keys.find((key) => /^[A-Z]/.test(key));
	if (kind !== undefined && !NODES.has(kind)) return `${path}: unknown view node ${kind}`;
	for (const [key, value] of Object.entries(node as Record<string, unknown>)) {
		if (typeof value === "object") {
			const error = viewError(value, `${path}.${key}`);
			if (error !== undefined) return error;
		}
	}
	return undefined;
}

/** The most an HTML page takes, in UTF-8 bytes. */
const HTML_LIMIT = 128_000;

/** Why a page can't be kept: its size, or something it would load, which its sandbox blocks (artifacts.md "HTML pages"). */
export function htmlError(html: string): string | undefined {
	const bytes = new TextEncoder().encode(html).length;
	if (bytes > HTML_LIMIT) return `html is ${bytes} bytes, over ${HTML_LIMIT}`;
	const loads = /<(?:script|img|iframe|video|audio|source|embed)\b[^<>]*\ssrc\s*=\s*["']?\s*(?!data:|blob:|[${+#])([^\s"'>]+)/i.exec(html) ?? /<link\b[^<>]*\shref\s*=\s*["']?\s*(?!data:|[${+#])([^\s"'>]+)/i.exec(html) ?? /@import\s+(?:url\()?\s*["']?([^\s"');]+)/i.exec(html);
	if (loads !== null) return `html loads ${loads[1]!.slice(0, 120)}, but a page has no network and no files beside it: inline scripts and styles, and use SVG or data: images`;
	return undefined;
}

/** Changes a page in place. Each `find` must be in it exactly once, so an edit never lands somewhere else. */
export function editHtml(html: string, edits: { find: string; replace: string }[]): string {
	return edits.reduce((page, { find, replace }, index) => {
		const count = find === "" ? 0 : page.split(find).length - 1;
		if (count !== 1) throw new Error(`edits[${index}].find is in the page ${count} times; it must be there exactly once (read the page with artifacts_get and html: true)`);
		return page.replace(find, () => replace);
	}, html);
}

/** Marks the artifact changed; `defined` when its definition was. Only what it is now is kept. */
export function changed(artifact: ArtifactRecord, defined = false): void {
	artifact.rev += 1;
	artifact.updatedAt = Date.now();
	if (defined) artifact.definedAt = artifact.rev;
}

/** Whether a view starts with a node: `{ "type": "text" }`, another vocabulary's way, would draw nothing. */
function nodeError(view: unknown, path: string): string | undefined {
	const nodes = Array.isArray(view) ? view : [view];
	const isNode = (node: unknown) => typeof node === "string" || (node !== null && typeof node === "object" && Object.keys(node).some((key) => NODES.has(key)));
	return nodes.length > 0 && nodes.every(isNode) ? undefined : `${path}: a view is a node named by its key, like { "Text": "$.summary" } or { "Stack": [{ "Text": "$.summary" }] }; the nodes are ${[...NODES].join(", ")}`;
}

export type ArtifactDefinition = Pick<ArtifactRecord, "title" | "icon" | "schema" | "data" | "logic" | "views" | "html"> & { blueprint?: string };

/** Builds a definition from a blueprint plus the caller's overrides, validated with a dry run of `derive`. */
export function prepare(input: {
	title?: string;
	blueprint?: string;
	schema?: unknown;
	data?: unknown;
	logic?: string;
	views?: ArtifactRecord["views"];
	html?: string;
	icon?: string;
}): ArtifactDefinition {
	const base = input.blueprint === undefined ? undefined : BLUEPRINTS.find((b) => b.name === input.blueprint);
	if (input.blueprint !== undefined && base === undefined) {
		throw new Error(`Unknown blueprint ${input.blueprint}; use one of ${BLUEPRINTS.map((b) => b.name).join(", ")}`);
	}
	const definition: ArtifactDefinition = {
		title: input.title ?? base?.definition.title ?? "Untitled",
		icon: input.icon ?? base?.definition.icon,
		schema: input.schema ?? base?.definition.schema ?? { type: "object" },
		data: input.data ?? structuredClone(base?.definition.data ?? {}),
		logic: input.logic ?? base?.definition.logic,
		views: input.views ?? (base?.definition.views as ArtifactRecord["views"]),
		html: input.html || undefined,
		blueprint: base?.name,
	};
	validate(definition);
	return definition;
}

export function validate(definition: ArtifactDefinition): void {
	if (definition.views === undefined || definition.views.card === undefined) throw new Error("views.card is required");
	const dataError = firstError(definition.schema, definition.data, "data");
	if (dataError !== undefined) throw new Error(dataError);
	for (const name of ["card", "page", "widget"] as const) {
		const view = definition.views[name];
		if (view === undefined) continue;
		const tree = expand(view, definition.views.components);
		const error = nodeError(tree, `views.${name}`) ?? viewError(tree, `views.${name}`);
		if (error !== undefined) throw new Error(error);
	}
	if (JSON.stringify(definition.data).length > 1024 * 1024) throw new Error("data is over 1 MiB");
	if ((definition.logic?.length ?? 0) > 64 * 1024) throw new Error("logic is over 64 KiB");
	const pageError = definition.html === undefined ? undefined : htmlError(definition.html);
	if (pageError !== undefined) throw new Error(pageError);
	try {
		derive(definition);
	} catch (error) {
		throw new Error(`derive failed on the data: ${error instanceof Error ? error.message : String(error)}`);
	}
}

type Trees = { card: unknown; page: unknown };

function trees({ views }: ArtifactRecord): Trees {
	return { card: expand(views.card, views.components), page: views.page === undefined ? undefined : expand(views.page, views.components) };
}

/** What the UI renders for one artifact: views with components expanded, and the view model. */
export function artifactView(artifact: ArtifactRecord, ctx = logicContext()) {
	return assemble(artifact, () => derive(artifact, ctx), trees(artifact));
}

function assemble(artifact: ArtifactRecord, modelOf: () => ViewModel, views: Trees) {
	let model: ViewModel;
	let error: string | undefined;
	try {
		model = modelOf();
	} catch (e) {
		model = { summary: "" };
		error = e instanceof Error ? e.message : String(e);
	}
	return {
		id: artifact.id,
		botId: artifact.botId,
		title: artifact.title,
		icon: artifact.icon ?? "file",
		status: artifact.status,
		pin: artifact.pin,
		rev: artifact.rev,
		tainted: artifact.tainted === true,
		updatedAt: artifact.updatedAt,
		blueprint: artifact.blueprint,
		// Not the page itself, which every state would carry: the UI reads it with `artifact-page` when it opens.
		htmlRev: artifact.html === undefined ? undefined : (artifact.definedAt ?? 1),
		summary: model.summary,
		model,
		error,
		views,
	};
}

function frozen<T>(value: T): T {
	if (value === null || typeof value !== "object" || Object.isFrozen(value)) return value;
	Object.freeze(value);
	for (const child of Object.values(value)) frozen(child);
	return value;
}

type Kept = Pick<ArtifactRecord, "rev" | "data" | "logic" | "views"> & {
	/** The views with their components expanded, whatever the day. */
	trees: Trees;
	/** The view model, and the day, zone and locale it is for. */
	model?: { at: string; value: ViewModel };
};

/** `artifactView`, with the slow parts kept per artifact: a view model runs its logic in a sandbox of its own. It is kept
 * for the revision, the data, logic and views themselves (a stored value is replaced, never changed in place), and all of
 * the logic's context but the time. Logic that read the time runs each time, and so does one that failed, which may have
 * run out of time only once. The rest (title, pin, taint) changes without a new revision and is read anew. What is kept
 * is frozen. */
export class ArtifactViews {
	private readonly kept = new Map<string, Kept>();

	view(artifact: ArtifactRecord, ctx = logicContext()) {
		const { id, rev, data, logic, views } = artifact;
		let kept = this.kept.get(id);
		if (kept === undefined || kept.rev !== rev || kept.data !== data || kept.logic !== logic || kept.views !== views) {
			// Copied first: what `expand` returns can still hold parts of the stored views.
			kept = { rev, data, logic, views, trees: frozen(JSON.parse(JSON.stringify(trees(artifact))) as Trees) };
			this.kept.set(id, kept);
		}
		const entry = kept;
		const at = JSON.stringify([ctx.today, ctx.tz, ctx.locale]);
		const modelOf = () => {
			if (entry.model?.at === at) return entry.model.value;
			const { model, lasts } = derived(artifact, ctx);
			entry.model = lasts ? { at, value: frozen(model) } : undefined;
			return model;
		};
		return assemble(artifact, modelOf, entry.trees);
	}

	/** Forgets the artifacts that are gone. */
	retain(artifacts: Readonly<Record<string, unknown>>): void {
		for (const id of this.kept.keys()) if (!Object.hasOwn(artifacts, id)) this.kept.delete(id);
	}
}
