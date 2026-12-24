// The setup-kit plan: what a kit sets, adds, pauses or skips on this device, and the credential filter.
import { expect, test } from "bun:test";
import { type Kit, type KitContext, planKit, summary } from "../src/agent/kits.ts";
import { english } from "../src/agent/said.ts";

const fresh: KitContext = { fresh: true, platform: "ios", botNames: ["Jarvis"], botLimit: 9, skills: [], routines: [], serverNames: ["Amap"], serverLimit: 24, keyed: [], modelName: (provider, id) => (provider === "openrouter" && id === "~deepseek/deepseek-flash-latest" ? "DeepSeek Flash Latest" : undefined) };

const kit: Kit = {
	format: "divergent.setup-kit",
	version: 1,
	name: "Family setup",
	models: { provider: "openrouter", tiers: { fast: { provider: "openrouter", model: "~deepseek/deepseek-flash-latest" } } },
	keys: { openrouter: "openrouter" },
	jarvis: { persona: "Short answers.", directions: "Call me Mum." },
	bots: [{ name: "Chef", description: "Cooks"}],
	skills: [
		{ name: "weekly-menu", steps: "Plan the week." },
		{ name: "ferry-check", steps: "Check the ferry." },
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
	const android = planKit(kit, { ...fresh, platform: "android" }).sections.find((s) => s.id === "tools")!.rows;
	expect(android.map((r) => [r.state, english(r.reason!)])).toEqual(android.map(() => ["skipped", "Not on Android"]));
});

test("on a device already set up a kit only adds", () => {
	const ready: KitContext = { ...fresh, fresh: false, botNames: ["Jarvis", "chef"], keyed: ["openrouter"], skills: ["ferry-check"], routines: ["jarvis/morning brief"] };
	const plan = planKit(kit, ready);
	expect(state(plan, "models")).toEqual(["Provider:skipped", "Fast tier:skipped"]);
	expect(state(plan, "jarvis")).toEqual(["Persona:skipped", "Directions:skipped"]);
	expect(state(plan, "keys")).toEqual(["OpenRouter:skipped"]);
	expect(state(plan, "bots")).toEqual(["Chef:skipped"]);
	// Skills are every bot's, whether its bots are added or not; one whose name is taken is skipped.
	expect(state(plan, "skills")).toEqual(["weekly-menu:added", "ferry-check:skipped"]);
	expect(state(planKit({ ...kit, skills: [kit.skills![0]!, kit.skills![0]!] }, ready), "skills")).toEqual(["weekly-menu:added", "weekly-menu:skipped"]);
	expect(state(plan, "routines")).toEqual(["Morning brief:skipped"]);
	expect(state(plan, "home")).toEqual(["Home:skipped"]);
	expect(summary(plan).set.map(english)).toEqual(["Skills: weekly-menu", "MCP Servers: Recipes"]);
});

test("limits on bots and servers skip what doesn't fit", () => {
	const plan = planKit(kit, { ...fresh, botNames: Array.from({ length: 9 }, (_, i) => `Bot ${i}`), serverNames: Array.from({ length: 24 }, (_, i) => `S${i}`) });
	expect(state(plan, "bots")).toEqual(["Chef:skipped"]);
	expect(state(plan, "mcp")).toEqual(["Recipes:skipped"]);
});

test("a kit with a credential in its text is refused, but its keys aren't checked", () => {
	expect(() => planKit({ ...kit, jarvis: { directions: "My key is sk-ant-abcdefghijklmnopqrstuvwxyz0123" } }, fresh)).toThrow("jarvis.directions");
	expect(() => planKit({ ...kit, skills: [{ name: "x", steps: "ghp_abcdefghijklmnopqrstuvwxyz0123456789" }] }, fresh)).toThrow("skills[0].steps");
	expect(() => planKit({ ...kit, keys: { openai: "sk-abcdefghijklmnopqrstuvwxyz012345" } }, fresh)).not.toThrow();
	expect(() => planKit({ ...kit, version: 2 as never }, fresh)).toThrow();
});

test("a tier naming a model this app can't run keeps its default", () => {
	const plan = planKit({ ...kit, models: { provider: "openrouter", tiers: { fast: { provider: "openrouter", model: "~deepseek/deepseek-flash-latest" }, smart: { provider: "openrouter", model: "maker/next-year-model" } } } }, fresh);
	expect(state(plan, "models")).toEqual(["Provider:set", "Fast tier:set", "Smart tier:skipped"]);
	expect(plan.sections[0]!.rows[2]!.detail).toBe("OpenRouter · maker/next-year-model");
});

test("a kit's Jarvis is the bot of that name: with none on the device, what is for it is skipped", () => {
	const plan = planKit(kit, { ...fresh, botNames: ["Friday"] });
	expect(state(plan, "jarvis")).toEqual(["Persona:skipped", "Directions:skipped"]);
	expect(state(plan, "skills")).toEqual(["weekly-menu:added", "ferry-check:added"]);
	expect(state(plan, "routines")).toEqual(["Morning brief:skipped"]);
	expect(english(plan.sections.find((s) => s.id === "jarvis")!.rows[0]!.reason!)).toBe("There is no Jarvis on this device");
});
