// The setup-kit plan: what a kit sets, adds, pauses or skips on this device, and the credential filter.
import { expect, test } from "bun:test";
import { type Kit, type KitContext, planKit, summary } from "../src/agent/kits.ts";
import { english } from "../src/agent/said.ts";

const fresh: KitContext = { fresh: true, platform: "ios", botNames: ["Jarvis"], botLimit: 9, skills: { jarvis: [] }, routines: [], serverNames: ["Amap"], serverLimit: 24, keyed: [], modelName: (provider, id) => (provider === "openrouter" && id === "~deepseek/deepseek-flash-latest" ? "DeepSeek Flash Latest" : undefined) };

const kit: Kit = {
	format: "divergent.setup-kit",
	version: 1,
	name: "Family setup",
	models: { provider: "openrouter", tiers: { fast: { provider: "openrouter", model: "~deepseek/deepseek-flash-latest" } } },
	keys: { openrouter: "openrouter" },
	jarvis: { persona: "Short answers.", directions: "Call me Mum." },
	bots: [{ name: "Chef", description: "Cooks", tools: ["web", "mcp:Recipes"] }],
	skills: [
		{ bot: "Chef", name: "weekly-menu", steps: "Plan the week." },
		{ bot: "Jarvis", name: "ferry-check", steps: "Check the ferry." },
	],
	routines: [{ bot: "Jarvis", name: "Morning brief", schedule: { kind: "cron", time: "07:30" }, time_zone: "Europe/London", instruction: "Brief me.", delivery: "assistant" }],
	tools: { groups: ["calendar", "shortcuts", "health"], write_policy: { calendar: "ask" } },
	tasks_provider: "google-tasks",
	home_area: { name: "Home", latitude: 51.5, longitude: -0.12 },
	mcp_servers: [{ name: "Recipes", url: "https://recipes.example.com/mcp" }],
};

const state = (plan: ReturnType<typeof planKit>, section: string) => plan.sections.find((s) => s.id === section)?.rows.map((r) => `${english(r.label)}:${r.state}`);

test("a fresh device takes the whole kit, with routines paused and servers off", () => {
	const plan = planKit(kit, fresh);
	expect(plan.fresh).toBe(true);
	expect(state(plan, "models")).toEqual(["Provider:set", "Fast tier:set"]);
	expect(plan.sections[0]!.rows[1]!.detail).toBe("OpenRouter · DeepSeek Flash Latest");
	expect(state(plan, "keys")).toEqual(["OpenRouter:included"]);
	expect(state(plan, "bots")).toEqual(["Chef:added"]);
	expect(state(plan, "routines")).toEqual(["Morning brief:paused"]);
	expect(state(plan, "mcp")).toEqual(["Recipes:off"]);
	// A Mac-only group is skipped on an iPhone; Health is offered there.
	expect(state(plan, "tools")).toEqual(["Calendar:set", "Shortcuts:skipped", "Apple Health:set"]);
	expect(plan.waiting.map(english)).toContain("Sign in to Google Tasks");
	expect(plan.waiting.map(english)).toContain("Review each MCP server in Settings before turning it on");
	expect(planKit(kit, { ...fresh, platform: "macos" }).sections.find((s) => s.id === "tools")!.rows[2]!.state).toBe("skipped");
});

test("on a device already set up a kit only adds", () => {
	const ready: KitContext = { ...fresh, fresh: false, botNames: ["Jarvis", "chef"], keyed: ["openrouter"], skills: { jarvis: ["ferry-check"] }, routines: ["jarvis/morning brief"] };
	const plan = planKit(kit, ready);
	expect(state(plan, "models")).toEqual(["Provider:skipped", "Fast tier:skipped"]);
	expect(state(plan, "jarvis")).toEqual(["Persona:skipped", "Directions:skipped"]);
	expect(state(plan, "keys")).toEqual(["OpenRouter:skipped"]);
	expect(state(plan, "bots")).toEqual(["Chef:skipped"]);
	// A skill for a bot that isn't added, and one whose name is taken, are skipped too.
	expect(state(plan, "skills")).toEqual(["weekly-menu:skipped", "ferry-check:skipped"]);
	expect(state(plan, "routines")).toEqual(["Morning brief:skipped"]);
	expect(state(plan, "home")).toEqual(["Home:skipped"]);
	expect(summary(plan).set.map(english)).toEqual(["MCP Servers: Recipes"]);
});

test("limits on bots and servers skip what doesn't fit", () => {
	const plan = planKit(kit, { ...fresh, botNames: Array.from({ length: 9 }, (_, i) => `Bot ${i}`), serverNames: Array.from({ length: 24 }, (_, i) => `S${i}`) });
	expect(state(plan, "bots")).toEqual(["Chef:skipped"]);
	expect(state(plan, "mcp")).toEqual(["Recipes:skipped"]);
});

test("a kit with a credential in its text is refused, but its keys aren't checked", () => {
	expect(() => planKit({ ...kit, jarvis: { directions: "My key is sk-ant-abcdefghijklmnopqrstuvwxyz0123" } }, fresh)).toThrow("jarvis.directions");
	expect(() => planKit({ ...kit, skills: [{ bot: "Jarvis", name: "x", steps: "ghp_abcdefghijklmnopqrstuvwxyz0123456789" }] }, fresh)).toThrow("skills[0].steps");
	expect(() => planKit({ ...kit, keys: { openai: "sk-abcdefghijklmnopqrstuvwxyz012345" } }, fresh)).not.toThrow();
	expect(() => planKit({ ...kit, version: 2 as never }, fresh)).toThrow();
});

test("a tier naming a model this app can't run keeps its default", () => {
	const plan = planKit({ ...kit, models: { provider: "openrouter", tiers: { fast: { provider: "openrouter", model: "~deepseek/deepseek-flash-latest" }, smart: { provider: "openrouter", model: "maker/next-year-model" } } } }, fresh);
	expect(state(plan, "models")).toEqual(["Provider:set", "Fast tier:set", "Smart tier:skipped"]);
	expect(plan.sections[0]!.rows[2]!.detail).toBe("OpenRouter · maker/next-year-model");
});
