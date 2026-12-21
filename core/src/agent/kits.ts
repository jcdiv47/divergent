// Setup kits in the agent (docs/architecture/setup-kits.md "Applying a kit"). The native side parsed the kit strictly
// and holds its keys; what arrives here is the kit with each key replaced by its provider's name. One plan serves both
// the preview and the apply, so what you previewed is what is applied: every text field passes the vault's credential
// filter, and each row is set, added, paused, off or skipped for this device.

import { looksSecret } from "./vault.ts";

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
export type KitRow = { label: string; detail?: string; text?: string; state: RowState; reason?: string };
export type KitSection = { id: string; title: string; rows: KitRow[] };
export type KitPlan = { name: string; fresh: boolean; sections: KitSection[]; waiting: string[] };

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

const GROUP_TITLES: Record<string, string> = {
	calendar: "Calendar",
	reminders: "Reminders",
	location: "Location",
	health: "Apple Health",
	photos: "Photo Search",
	alarms: "Alarms",
	music: "Music",
	maps: "Maps",
	shortcuts: "Shortcuts",
	messages: "Messages",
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
			if (looksSecret(value)) throw new Error(`This setup kit has what looks like a password or key in ${at}, so it can't be used.`);
		} else if (Array.isArray(value)) value.forEach((v, i) => walk(v, `${at}[${i}]`));
		else if (value !== null && typeof value === "object") for (const [k, v] of Object.entries(value)) walk(v, at ? `${at}.${k}` : k);
	};
	for (const [field, value] of Object.entries(kit)) if (field !== "keys") walk(value, field);
}

function scheduleText(s: KitRoutine["schedule"]): string {
	if (s.kind === "every") return `Every ${s.every}`;
	const days = s.days && s.days.length < 7 ? ` on ${[...s.days].sort().map((d) => ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][d]).join(", ")}` : " daily";
	return `At ${s.time}${days}`;
}

/** A tier's row label in the Models card, which the apply step looks rows up by. */
export const tierLabel = (tier: string): string => `${tier[0]!.toUpperCase()}${tier.slice(1)} tier`;

/** What the kit does on this device, card by card. */
export function planKit(kit: Kit, ctx: KitContext): KitPlan {
	if (kit.format !== "divergent.setup-kit" || kit.version !== 1) throw new Error("This isn't a setup kit this app can use.");
	checkCredentials(kit);
	const sections: KitSection[] = [];
	const waiting: string[] = [];
	const existing = "Already set on this device";

	if (kit.models) {
		const rows: KitRow[] = [{ label: "Provider", detail: PROVIDER_TITLES[kit.models.provider] ?? kit.models.provider, state: ctx.fresh ? "set" : "skipped", reason: ctx.fresh ? undefined : existing }];
		for (const [tier, ref] of Object.entries(kit.models.tiers ?? {})) {
			const name = ctx.modelName(ref.provider, ref.model);
			const label = tierLabel(tier);
			const detail = `${PROVIDER_TITLES[ref.provider] ?? ref.provider} · ${name ?? ref.model}`;
			if (!ctx.fresh) rows.push({ label, detail, state: "skipped", reason: existing });
			// A model this app can't call would leave the tier unable to answer; the tier keeps its default instead.
			else if (name === undefined) rows.push({ label, detail, state: "skipped", reason: "This app doesn't know this model, so the tier keeps its default" });
			else rows.push({ label, detail, state: "set" });
		}
		sections.push({ id: "models", title: "Models", rows });
	}
	if (kit.keys) {
		sections.push({
			id: "keys",
			title: "Keys",
			rows: Object.keys(kit.keys).map((p) =>
				ctx.keyed.includes(p)
					? { label: PROVIDER_TITLES[p] ?? p, detail: "Key included", state: "skipped", reason: "This device already has a key for it" }
					: { label: PROVIDER_TITLES[p] ?? p, detail: "Key included", state: "included" },
			),
		});
	}
	if (kit.jarvis && (kit.jarvis.persona || kit.jarvis.directions)) {
		const rows: KitRow[] = [];
		const state: RowState = ctx.fresh ? "set" : "skipped";
		if (kit.jarvis.persona) rows.push({ label: "Persona", text: kit.jarvis.persona, state, reason: ctx.fresh ? undefined : existing });
		if (kit.jarvis.directions) rows.push({ label: "Directions", text: kit.jarvis.directions, state, reason: ctx.fresh ? undefined : existing });
		sections.push({ id: "jarvis", title: "Jarvis", rows });
	}

	const kitBots = new Set<string>(["jarvis"]);
	if (kit.bots?.length) {
		const rows: KitRow[] = [];
		let count = ctx.botNames.length;
		for (const bot of kit.bots) {
			const tools = (bot.tools ?? []).map((t) => (t === "web" ? "Web Search and Pages" : t.replace(/^mcp:/, ""))).join(", ");
			const text = [bot.persona ? `Persona: ${bot.persona}` : "", bot.directions ? `Directions: ${bot.directions}` : ""].filter(Boolean).join("\n\n");
			if (ctx.botNames.some((n) => lower(n) === lower(bot.name))) {
				rows.push({ label: bot.name, detail: bot.description, text, state: "skipped", reason: "A bot with this name is already here" });
			} else if (count >= ctx.botLimit) {
				rows.push({ label: bot.name, detail: bot.description, text, state: "skipped", reason: "This device has as many bots as it keeps" });
			} else {
				count++;
				kitBots.add(lower(bot.name));
				rows.push({ label: bot.name, detail: [bot.description, tools ? `Tools: ${tools}` : "Tools: none", "Handoffs off"].filter(Boolean).join(" · "), text, state: "added" });
			}
		}
		sections.push({ id: "bots", title: "Bots", rows });
	}
	if (kit.skills?.length) {
		sections.push({
			id: "skills",
			title: "Skills",
			rows: kit.skills.map((s) => {
				const row = { label: s.name, detail: `${s.bot}${s.description ? ` · ${s.description}` : ""}`, text: s.steps };
				if (!kitBots.has(lower(s.bot))) return { ...row, state: "skipped" as const, reason: `${s.bot} isn't being added` };
				if ((ctx.skills[lower(s.bot)] ?? []).includes(s.name)) return { ...row, state: "skipped" as const, reason: "A skill with this name is already here" };
				return { ...row, state: "added" as const };
			}),
		});
	}
	if (kit.routines?.length) {
		const rows = kit.routines.map((r) => {
			const row = { label: r.name, detail: `${r.bot} · ${scheduleText(r.schedule)} · ${r.time_zone}`, text: r.instruction };
			if (!kitBots.has(lower(r.bot))) return { ...row, state: "skipped" as const, reason: `${r.bot} isn't being added` };
			if (ctx.routines.includes(`${lower(r.bot)}/${lower(r.name)}`)) return { ...row, state: "skipped" as const, reason: "A routine with this name is already here" };
			return { ...row, state: "paused" as const };
		});
		if (rows.some((r) => r.state === "paused")) waiting.push("Resume the routines you want in Routines");
		sections.push({ id: "routines", title: "Routines", rows });
	}
	if (kit.tools?.groups?.length) {
		const available = GROUPS_BY_PLATFORM[ctx.platform];
		const rows: KitRow[] = kit.tools.groups.map((g) => {
			const policy = kit.tools?.write_policy?.[g];
			const row = { label: GROUP_TITLES[g] ?? g, detail: policy ? `Writes: ${policy === "ask" ? "Ask" : "Review"}` : undefined };
			if (!available.includes(g)) return { ...row, state: "skipped", reason: `Not on ${ctx.platform === "macos" ? "the Mac" : "iPhone or iPad"}` };
			if (!ctx.fresh) return { ...row, state: "skipped", reason: existing };
			return { ...row, state: "set" };
		});
		sections.push({ id: "tools", title: "Tools", rows });
	}
	if (kit.tasks_provider) {
		const state: RowState = ctx.fresh ? "set" : "skipped";
		sections.push({ id: "tasks", title: "Tasks Provider", rows: [{ label: TASKS_TITLES[kit.tasks_provider] ?? kit.tasks_provider, detail: kit.tasks_provider === "apple-reminders" ? undefined : "Sign in on this device", state, reason: ctx.fresh ? undefined : existing }] });
		if (ctx.fresh && kit.tasks_provider !== "apple-reminders") waiting.push(`Sign in to ${TASKS_TITLES[kit.tasks_provider]}`);
	}
	if (kit.home_area) {
		const state: RowState = ctx.fresh ? "set" : "skipped";
		sections.push({ id: "home", title: "Home Area", rows: [{ label: kit.home_area.name, detail: `${kit.home_area.latitude.toFixed(3)}, ${kit.home_area.longitude.toFixed(3)}`, state, reason: ctx.fresh ? undefined : existing }] });
	}
	if (kit.mcp_servers?.length) {
		let count = ctx.serverNames.length;
		const rows: KitRow[] = kit.mcp_servers.map((s) => {
			if (ctx.serverNames.some((n) => lower(n) === lower(s.name))) return { label: s.name, detail: s.url, state: "skipped", reason: "A server with this name is already here" };
			if (count >= ctx.serverLimit) return { label: s.name, detail: s.url, state: "skipped", reason: "This device has as many servers as it keeps" };
			count++;
			return { label: s.name, detail: s.url, state: "off" };
		});
		if (rows.some((r) => r.state === "off")) waiting.push("Review each MCP server in Settings before turning it on");
		sections.push({ id: "mcp", title: "MCP Servers", rows });
	}
	return { name: kit.name ?? "Setup kit", fresh: ctx.fresh, sections, waiting };
}

/** Whether a row of the plan applies. */
export function applies(plan: KitPlan, section: string, label: string): boolean {
	return plan.sections.find((s) => s.id === section)?.rows.some((r) => r.label === label && r.state !== "skipped") ?? false;
}

/** The after-card's lists: what was set up, and what is waiting. */
export function summary(plan: KitPlan): { set: string[]; waiting: string[] } {
	const set: string[] = [];
	for (const section of plan.sections) {
		const done = section.rows.filter((r) => r.state !== "skipped");
		if (done.length === 0) continue;
		set.push(section.id === "models" || section.id === "jarvis" ? section.title : `${section.title}: ${done.map((r) => r.label).join(", ")}`);
	}
	return { set, waiting: plan.waiting };
}
