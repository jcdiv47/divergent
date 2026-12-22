// Setup kits in the agent (docs/architecture/setup-kits.md "Applying a kit"). The native side parsed the kit strictly
// and holds its keys; what arrives here is the kit with each key replaced by its provider's name. One plan serves both
// the preview and the apply, so what you previewed is what is applied: every text field passes the vault's credential
// filter, and each row is set, added, paused, off or skipped for this device.

import { describeTrigger } from "./schedule.ts";
import { looksSecret } from "./vault.ts";
import { parts, refuse, said, type Said } from "./said.ts";

export type KitModelRef = { provider: string; model: string };
export type KitBot = { name: string; description?: string; persona?: string; directions?: string; tools?: string[] };
export type KitSkill = { bot: string; name: string; description?: string; steps: string };
export type KitRoutine = {
	bot: string;
	name: string;
	schedule: { kind: "every"; every: string } | { kind: "cron"; time: string; days?: number[] };
	time_zone: string;
	instruction: string;
	delivery: "direct" | "assistant" | "silent";
};
export type Kit = {
	format: "divergent.setup-kit";
	version: 1;
	name?: string;
	models?: { provider: string; tiers?: Record<string, KitModelRef> };
	/** Provider → provider: the native side kept the keys. */
	keys?: Record<string, string>;
	jarvis?: { persona?: string; directions?: string };
	bots?: KitBot[];
	skills?: KitSkill[];
	routines?: KitRoutine[];
	tools?: { groups?: string[]; write_policy?: Record<string, "ask" | "review"> };
	tasks_provider?: "apple-reminders" | "google-tasks" | "caldav";
	home_area?: { name: string; latitude: number; longitude: number };
	mcp_servers?: { name: string; url: string }[];
};

export type RowState = "set" | "added" | "paused" | "off" | "included" | "skipped";
/** `id` is what the kit calls the row (a tier, a name), which the apply step looks it up by. */
export type KitRow = { id: string; label: Said; detail?: Said; text?: Said; state: RowState; reason?: Said };
export type KitSection = { id: string; title: Said; rows: KitRow[] };
export type KitPlan = { name: Said; fresh: boolean; sections: KitSection[]; waiting: Said[] };

/** What this device has, which decides each row. */
export type KitContext = {
	/** No model key yet: the kit may set models, persona, Directions and settings. */
	fresh: boolean;
	platform: "macos" | "ios";
	botNames: string[];
	botLimit: number;
	/** Existing skill names per bot name, lowercased. */
	skills: Record<string, string[]>;
	/** Existing routines as `bot/name`, lowercased. */
	routines: string[];
	serverNames: string[];
	serverLimit: number;
	/** Providers with a key on this device before the kit. */
	keyed: string[];
	/** A model's name when this app can run it (the catalog or `pi-ai` knows it), else undefined. */
	modelName: (provider: string, id: string) => string | undefined;
};

const GROUPS_BY_PLATFORM: Record<KitContext["platform"], string[]> = {
	macos: ["calendar", "reminders", "location", "music", "maps", "shortcuts", "messages"],
	ios: ["calendar", "reminders", "location", "health", "photos", "alarms", "music", "maps"],
};

const GROUP_TITLES: Record<string, Said> = {
	calendar: said("kit.group.calendar"),
	reminders: said("kit.group.reminders"),
	location: said("kit.group.location"),
	health: said("kit.group.health"),
	photos: said("kit.group.photos"),
	alarms: said("kit.group.alarms"),
	music: said("kit.group.music"),
	maps: said("kit.group.maps"),
	shortcuts: said("kit.group.shortcuts"),
	messages: said("kit.group.messages"),
};

export const PROVIDER_TITLES: Record<string, string> = {
	openai: "OpenAI",
	openrouter: "OpenRouter",
	deepseek: "DeepSeek",
	brave: "Brave Search",
	amap: "Amap",
};

const TASKS_TITLES: Record<string, string> = { "apple-reminders": "Apple Reminders", "google-tasks": "Google Tasks", caldav: "CalDAV" };

const lower = (s: string) => s.trim().toLowerCase();

/** Refuses a kit with something that looks like a credential in any text field but `keys`. */
export function checkCredentials(kit: Kit): void {
	const walk = (value: unknown, at: string): void => {
		if (typeof value === "string") {
			if (looksSecret(value)) throw refuse("kit.credential", { field: at });
		} else if (Array.isArray(value)) value.forEach((v, i) => walk(v, `${at}[${i}]`));
		else if (value !== null && typeof value === "object") for (const [k, v] of Object.entries(value)) walk(v, at ? `${at}.${k}` : k);
	};
	for (const [field, value] of Object.entries(kit)) if (field !== "keys") walk(value, field);
}

/** A tier's row label in the Models card. */
const tierLabel = (tier: string): Said => (tier === "fast" || tier === "smart" || tier === "cheap" || tier === "classifier" ? said(`kit.tier.${tier}`) : tier);

/** What the kit does on this device, card by card. */
export function planKit(kit: Kit, ctx: KitContext): KitPlan {
	if (kit.format !== "divergent.setup-kit" || kit.version !== 1) throw refuse("kit.unusable");
	checkCredentials(kit);
	const sections: KitSection[] = [];
	const waiting: Said[] = [];
	const existing = said("kit.existing");

	if (kit.models) {
		const rows: KitRow[] = [{ id: "provider", label: said("kit.provider"), detail: PROVIDER_TITLES[kit.models.provider] ?? kit.models.provider, state: ctx.fresh ? "set" : "skipped", reason: ctx.fresh ? undefined : existing }];
		for (const [tier, ref] of Object.entries(kit.models.tiers ?? {})) {
			const name = ctx.modelName(ref.provider, ref.model);
			const label = tierLabel(tier);
			const detail = `${PROVIDER_TITLES[ref.provider] ?? ref.provider} · ${name ?? ref.model}`;
			if (!ctx.fresh) rows.push({ id: tier, label, detail, state: "skipped", reason: existing });
			// A model this app can't call would leave the tier unable to answer; the tier keeps its default instead.
			else if (name === undefined) rows.push({ id: tier, label, detail, state: "skipped", reason: said("kit.unknownModel") });
			else rows.push({ id: tier, label, detail, state: "set" });
		}
		sections.push({ id: "models", title: said("kit.models"), rows });
	}
	if (kit.keys) {
		sections.push({
			id: "keys",
			title: said("kit.keys"),
			rows: Object.keys(kit.keys).map((p) =>
				ctx.keyed.includes(p)
					? { id: p, label: PROVIDER_TITLES[p] ?? p, detail: said("kit.keyIncluded"), state: "skipped", reason: said("kit.keyExists") }
					: { id: p, label: PROVIDER_TITLES[p] ?? p, detail: said("kit.keyIncluded"), state: "included" },
			),
		});
	}
	if (kit.jarvis && (kit.jarvis.persona || kit.jarvis.directions)) {
		const rows: KitRow[] = [];
		const state: RowState = ctx.fresh ? "set" : "skipped";
		if (kit.jarvis.persona) rows.push({ id: "persona", label: said("kit.persona"), text: kit.jarvis.persona, state, reason: ctx.fresh ? undefined : existing });
		if (kit.jarvis.directions) rows.push({ id: "directions", label: said("kit.directions"), text: kit.jarvis.directions, state, reason: ctx.fresh ? undefined : existing });
		sections.push({ id: "jarvis", title: "Jarvis", rows });
	}

	const kitBots = new Set<string>(["jarvis"]);
	if (kit.bots?.length) {
		const rows: KitRow[] = [];
		let count = ctx.botNames.length;
		for (const bot of kit.bots) {
			const tools: Said[] = (bot.tools ?? []).map((t) => (t === "web" ? said("group.web.title") : t.replace(/^mcp:/, "")));
			const own = [bot.persona ? said("kit.personaText", { text: bot.persona }) : undefined, bot.directions ? said("kit.directionsText", { text: bot.directions }) : undefined].filter((x) => x !== undefined);
			const text: Said = own.length > 1 ? { lines: [own[0]!, "", own[1]!] } : (own[0] ?? "");
			if (ctx.botNames.some((n) => lower(n) === lower(bot.name))) {
				rows.push({ id: bot.name, label: bot.name, detail: bot.description, text, state: "skipped", reason: said("kit.botExists") });
			} else if (count >= ctx.botLimit) {
				rows.push({ id: bot.name, label: bot.name, detail: bot.description, text, state: "skipped", reason: said("kit.botLimit") });
			} else {
				count++;
				kitBots.add(lower(bot.name));
				rows.push({ id: bot.name, label: bot.name, detail: parts(bot.description, tools.length ? said("kit.toolsList", { tools: { list: tools } }) : said("kit.noTools"), said("kit.handoffsOff")), text, state: "added" });
			}
		}
		sections.push({ id: "bots", title: said("kit.bots"), rows });
	}
	if (kit.skills?.length) {
		sections.push({
			id: "skills",
			title: said("kit.skills"),
			rows: kit.skills.map((s) => {
				const row = { id: s.name, label: s.name, detail: `${s.bot}${s.description ? ` · ${s.description}` : ""}`, text: s.steps };
				if (!kitBots.has(lower(s.bot))) return { ...row, state: "skipped" as const, reason: said("kit.notAdded", { bot: s.bot }) };
				if ((ctx.skills[lower(s.bot)] ?? []).includes(s.name)) return { ...row, state: "skipped" as const, reason: said("kit.skillExists") };
				return { ...row, state: "added" as const };
			}),
		});
	}
	if (kit.routines?.length) {
		const rows = kit.routines.map((r) => {
			const row = { id: r.name, label: r.name, detail: parts(r.bot, describeTrigger(r.schedule), r.time_zone), text: r.instruction };
			if (!kitBots.has(lower(r.bot))) return { ...row, state: "skipped" as const, reason: said("kit.notAdded", { bot: r.bot }) };
			if (ctx.routines.includes(`${lower(r.bot)}/${lower(r.name)}`)) return { ...row, state: "skipped" as const, reason: said("kit.routineExists") };
			return { ...row, state: "paused" as const };
		});
		if (rows.some((r) => r.state === "paused")) waiting.push(said("kit.resume"));
		sections.push({ id: "routines", title: said("kit.routines"), rows });
	}
	if (kit.tools?.groups?.length) {
		const available = GROUPS_BY_PLATFORM[ctx.platform];
		const rows: KitRow[] = kit.tools.groups.map((g) => {
			const policy = kit.tools?.write_policy?.[g];
			const row = { id: g, label: GROUP_TITLES[g] ?? g, detail: policy ? said(policy === "ask" ? "kit.writesAsk" : "kit.writesReview") : undefined };
			if (!available.includes(g)) return { ...row, state: "skipped", reason: said(ctx.platform === "macos" ? "kit.notOnMac" : "kit.notOnMobile") };
			if (!ctx.fresh) return { ...row, state: "skipped", reason: existing };
			return { ...row, state: "set" };
		});
		sections.push({ id: "tools", title: said("kit.tools"), rows });
	}
	if (kit.tasks_provider) {
		const state: RowState = ctx.fresh ? "set" : "skipped";
		sections.push({ id: "tasks", title: said("kit.tasksProvider"), rows: [{ id: "tasks", label: TASKS_TITLES[kit.tasks_provider] ?? kit.tasks_provider, detail: kit.tasks_provider === "apple-reminders" ? undefined : said("kit.signIn"), state, reason: ctx.fresh ? undefined : existing }] });
		if (ctx.fresh && kit.tasks_provider !== "apple-reminders") waiting.push(said("kit.signInTo", { service: TASKS_TITLES[kit.tasks_provider] ?? kit.tasks_provider }));
	}
	if (kit.home_area) {
		const state: RowState = ctx.fresh ? "set" : "skipped";
		sections.push({ id: "home", title: said("kit.home"), rows: [{ id: "home", label: kit.home_area.name, detail: `${kit.home_area.latitude.toFixed(3)}, ${kit.home_area.longitude.toFixed(3)}`, state, reason: ctx.fresh ? undefined : existing }] });
	}
	if (kit.mcp_servers?.length) {
		let count = ctx.serverNames.length;
		const rows: KitRow[] = kit.mcp_servers.map((s) => {
			if (ctx.serverNames.some((n) => lower(n) === lower(s.name))) return { id: s.name, label: s.name, detail: s.url, state: "skipped", reason: said("kit.serverExists") };
			if (count >= ctx.serverLimit) return { id: s.name, label: s.name, detail: s.url, state: "skipped", reason: said("kit.serverLimit") };
			count++;
			return { id: s.name, label: s.name, detail: s.url, state: "off" };
		});
		if (rows.some((r) => r.state === "off")) waiting.push(said("kit.reviewServers"));
		sections.push({ id: "mcp", title: said("kit.servers"), rows });
	}
	return { name: kit.name ?? said("kit.untitled"), fresh: ctx.fresh, sections, waiting };
}

/** Whether a row of the plan applies. */
export function applies(plan: KitPlan, section: string, id: string): boolean {
	return plan.sections.find((s) => s.id === section)?.rows.some((r) => r.id === id && r.state !== "skipped") ?? false;
}

/** The after-card's lists: what was set up, and what is waiting. */
export function summary(plan: KitPlan): { set: Said[]; waiting: Said[] } {
	const set: Said[] = [];
	for (const section of plan.sections) {
		const done = section.rows.filter((r) => r.state !== "skipped");
		if (done.length === 0) continue;
		set.push(section.id === "models" || section.id === "jarvis" ? section.title : said("kit.set", { section: section.title, items: { list: done.map((r) => r.label) } }));
	}
	return { set, waiting: plan.waiting };
}
