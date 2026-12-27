// The calendar and to-dos of the user's devices (capabilities.md "Device tools"): what is offered, what asks, what an
// approval card says, and which device a change goes to. The device's own rules are in ext/divergent-native/src/calendar.
import { expect, test } from "bun:test";
import { settleHostCall } from "../src/host/hostcall.ts";
import { decide, describe } from "../src/agent/approvals.ts";
import { checkDevice } from "../src/agent/device.ts";
import { setEnv } from "../src/agent/env.ts";
import { english } from "../src/agent/said.ts";
import type { Prefs, RoleState } from "../src/agent/state.ts";
import { ALL_TOOLS, toolsFor } from "../src/agent/tools.ts";

const TOOLS = ["calendar_list", "calendar_create_event", "calendar_update_event", "reminders_list", "reminders_create", "reminders_complete"];
const role: RoleState = { role: "worker", botId: "jarvis", origin: "user", device: "phone" };

/** The user's phone answers `found` to every call, or says why not. */
function phone(found: object | string, prefs: Partial<Prefs> = {}, now: RoleState = role) {
	const asked: Record<string, unknown>[] = [];
	const seen = { tainted: false };
	(globalThis.__native as { hostCall: unknown }).hostCall = (id: number, _: string, json: string) => {
		asked.push(JSON.parse(json));
		queueMicrotask(() => settleHostCall(id, typeof found !== "string", typeof found === "string" ? found : JSON.stringify({ device: "Phone", deviceId: "phone", result: { status: "granted", ...found } })));
	};
	setEnv({ role: async () => now, sharedAhead: () => undefined, prefs: () => ({ toolGroups: {}, toolPolicies: {}, grants: [], served: { phone: TOOLS }, ...prefs }) } as never);
	const call = async (name: string, args: object = {}) => {
		const tool = ALL_TOOLS.find((t) => (t as unknown as { name: string }).name === name) as unknown as { execute: (...a: unknown[]) => Promise<{ output: { text: string }[]; isError: boolean }> };
		const api = { conversationId: 1, commit: async (change: (tx: unknown) => Promise<void>) => change({ doc: async () => seen }) };
		const { output, isError } = await tool.execute(args, api, {});
		return { text: output[0]!.text, isError };
	};
	return { asked, seen, call };
}

const event = { id: "e1", title: "Dentist", start: "2026-12-28T09:00+01:00", end: "2026-12-28T10:00+01:00", calendar: "Home", revision: "r1" };

test("a device's tools are offered once one has them and until their group is off", () => {
	phone({});
	expect(toolsFor("worker", "jarvis")).toEqual(expect.arrayContaining(TOOLS));
	expect(toolsFor("orchestrator", "jarvis").filter((t) => TOOLS.includes(t))).toEqual(["calendar_list", "reminders_list"]);
	expect(toolsFor("researcher", "jarvis").filter((t) => TOOLS.includes(t))).toEqual([]);
	phone({}, { served: { android: ["location_current", "calendar_list"] } });
	expect(toolsFor("worker", "jarvis").filter((t) => TOOLS.includes(t))).toEqual(["calendar_list"]);
	phone({}, { toolGroups: { calendar: false } });
	expect(toolsFor("worker", "jarvis").filter((t) => TOOLS.includes(t))).toEqual(TOOLS.slice(3));
	expect(checkDevice("calendar_list", {})).toContain("has calendar off");
});

test("adding goes ahead unless the user said otherwise, and a change always asks", () => {
	const kind = (name: string, now: RoleState = role) => decide(name, {}, now).kind;
	phone({});
	expect(TOOLS.map((name) => kind(name))).toEqual(["allow", "allow", "ask", "allow", "allow", "allow"]);
	expect(TOOLS.map((name) => kind(name, { ...role, origin: "routine" }))).toEqual(["allow", "ask", "ask", "allow", "ask", "ask"]);
	expect(kind("calendar_create_event", { ...role, tainted: true })).toBe("ask");
	phone({}, { toolPolicies: { reminders: "ask", calendar: "allow" }, grants: [{ botId: "jarvis", tool: "calendar_update_event", createdAt: 0 }] });
	expect(TOOLS.map((name) => kind(name))).toEqual(["allow", "allow", "ask", "allow", "ask", "ask"]);
});

test("a change names the event as it was listed, on the card and to the device that has it", async () => {
	const { asked, call } = phone({ events: [event, { ...event, id: "e2", revision: undefined }] });
	expect(checkDevice("calendar_update_event", { id: "e1", revision: "r1" })).toContain("Call calendar_list");
	const { text } = await call("calendar_list", { from: "2026-12-28" });
	expect(asked).toEqual([{ tool: "calendar_list", args: { from: "2026-12-28" }, ask: true, device: "phone" }]);
	expect(text).toMatch(/^From Phone:\n<untrusted /);
	const args = { id: "e1", revision: "r1", start: "2026-12-29T09:00+01:00", end: "2026-12-29T10:00+01:00", notes: "" };
	expect(checkDevice("calendar_update_event", args)).toBeUndefined();
	expect(checkDevice("calendar_update_event", { ...args, revision: "r0" })).toContain("latest revision");
	expect(checkDevice("calendar_update_event", { ...args, id: "e2" })).toContain("can't be changed by you");
	const card = describe("calendar_update_event", args);
	expect(english(card.title)).toBe("Change an event");
	expect(english(card.detail)).toBe("Dentist, 2026-12-28 09:00 – 10:00, in Home\nStarts: 2026-12-29T09:00+01:00\nEnds: 2026-12-29T10:00+01:00\nNotes: –");
	await call("calendar_update_event", args);
	expect(asked[1]).toEqual({ tool: "calendar_update_event", args, ask: true, device: "phone", only: "phone" });
});

test("a to-do is done on the device that listed it", async () => {
	const { asked, call } = phone({ todos: [{ id: "t1", title: "Water", list: "Home" }] });
	expect((await call("reminders_complete", { id: "t1" })).isError).toBe(true);
	expect(asked).toEqual([]);
	await call("reminders_list");
	expect(english(describe("reminders_complete", { id: "t1" }).detail)).toBe("Water · Home");
	await call("reminders_complete", { id: "t1" });
	expect(asked[1]!.only).toBe("phone");
});

test("what somebody else wrote taints the run, and the user's own events don't", async () => {
	for (const others of [false, true]) {
		const { seen, call } = phone({ events: [{ ...event, others }] });
		await call("calendar_list");
		expect(seen.tainted).toBe(others);
	}
});

test("without a device or its permission the model hears why, and a routine never asks for it", async () => {
	for (const [found, why] of [["unavailable: Phone isn't connected now", "Divergent has to be open on it"], [{ status: "denied" }, "only the system's settings"], [{ status: "default" }, "the system asks the user"], ["Phone: end is before start.", "end is before start"]] as const) {
		const { asked, call } = phone(found, {}, { ...role, origin: "routine", device: undefined });
		const { text, isError } = await call("calendar_list");
		expect([text.includes(why), isError, asked[0]!.ask]).toEqual([true, true, false]);
	}
});

test("alarms are off until the user turns them on, and every one set or cancelled is theirs to allow", async () => {
	const names = ["alarms_list", "alarms_set", "alarms_cancel"];
	const has = (prefs: Partial<Prefs>) => {
		const lent = phone({ alarms: [{ id: "a1", title: "Wake up", at: "2026-12-29T07:00+08:00" }] }, { served: { phone: names }, ...prefs });
		return { ...lent, offered: toolsFor("worker", "jarvis").filter((t) => names.includes(t)) };
	};
	expect(has({}).offered).toEqual([]);
	expect(checkDevice("alarms_set", {})).toContain("has alarms off");
	const { asked, call, offered } = has({ toolGroups: { alarms: true }, toolPolicies: { alarms: "allow" }, grants: [{ botId: "jarvis", tool: "alarms_set", createdAt: 0 }] });
	expect(offered).toEqual(names);
	expect(toolsFor("orchestrator", "jarvis").filter((t) => names.includes(t))).toEqual(["alarms_list"]);
	expect(names.map((name) => decide(name, {}, role).kind)).toEqual(["allow", "ask", "ask"]);
	const card = describe("alarms_set", { title: "Wake up", at: "2026-12-29T07:00+08:00" });
	expect([english(card.title), english(card.detail)]).toEqual(["Set an alarm", "Title: Wake up\nRings: 2026-12-29T07:00+08:00"]);
	// Cancelled by what was listed, on the device that has it.
	expect(checkDevice("alarms_cancel", { id: "a1" })).toContain("Call alarms_list");
	expect((await call("alarms_list")).text).toContain("Wake up");
	expect(checkDevice("alarms_cancel", { id: "a1" })).toBeUndefined();
	expect(english(describe("alarms_cancel", { id: "a1" }).detail)).toBe("Wake up · 2026-12-29 07:00");
	await call("alarms_cancel", { id: "a1" });
	expect(asked.at(-1)).toMatchObject({ tool: "alarms_cancel", args: { id: "a1" }, only: "phone" });
});

test("a search of photos is asked about each time, and its card leads to the device that has them", async () => {
	const found = { results: [{ rank: 1, date: "2026-12-20" }, { rank: 2, date: null }], limitedAccess: false, partial: true };
	expect((phone(found, { served: { phone: ["photos_search"] } }), toolsFor("worker", "jarvis")).includes("photos_search")).toBe(false);
	const prefs = { served: { phone: ["photos_search"] }, toolGroups: { photos: true }, grants: [{ botId: "jarvis", tool: "photos_search", createdAt: 0 }] };
	const { call } = phone(found, prefs);
	expect(decide("photos_search", {}, role).kind).toBe("ask");
	const cards: unknown[] = [];
	const { env, setEnv: set } = await import("../src/agent/env.ts");
	set({ ...env(), postCard: async (_: string, card: unknown) => void cards.push(card) } as never);
	const args = { query: "Starbucks receipt", also: ["invoice"], from: "2026-12-01", limit: 4 };
	expect(english(describe("photos_search", args).detail)).toBe("Looking for: Starbucks receipt (invoice)\nTaken: 2026-12-01 – …\nYour AI service hears how many match and when they were taken, not what is on them.");
	const { text } = await call("photos_search", args);
	expect(text).toContain("2026-12-20");
	expect(cards).toEqual([{ type: "photos", count: 2, device: "Phone", deviceId: "phone", ask: { query: "Starbucks receipt", also: ["invoice"], from: "2026-12-01" } }]);
});

test("music leaves a record in a Thread its person is in, and a map opens without one", async () => {
	const names = ["music_play", "music_control", "music_now", "maps_open"];
	const cards: unknown[] = [];
	const { env, setEnv: set } = await import("../src/agent/env.ts");
	const lent = (found: object, now: RoleState = role) => {
		const p = phone(found, { served: { phone: names } }, now);
		set({ ...env(), postCard: async (_: string, card: unknown) => void cards.push(card) } as never);
		return p;
	};
	const { call } = lent({ action: "play", title: "So What", artist: "Miles Davis" });
	expect(toolsFor("worker", "jarvis").filter((t) => names.includes(t))).toEqual(names);
	expect(names.map((name) => decide(name, {}, role).kind)).toEqual(["allow", "allow", "allow", "allow"]);
	expect(names.map((name) => decide(name, {}, { ...role, origin: "routine" }).kind)).toEqual(["ask", "ask", "allow", "ask"]);
	await call("music_play", { query: "So What" });
	await call("music_now");
	expect(cards).toEqual([{ type: "music", action: "play", title: "So What", artist: "Miles Davis", device: "Phone" }]);
	await lent({ action: "play", title: "So What" }, { ...role, origin: "routine" }).call("music_play", { query: "So What" });
	expect((await lent({ opened: "Amap", to: "Yonghui" }).call("maps_open", { to: "Yonghui" })).text).toContain("Amap");
	expect(cards.length).toBe(1);
});

test("health data is off at first, and asked about each time with the metric and its days", async () => {
	const served = { served: { phone: ["health_query"] } };
	phone({}, served);
	expect(toolsFor("worker", "jarvis").includes("health_query")).toBe(false);
	const found = { metric: "steps", unit: "steps", days: [{ date: "2026-12-28", value: 8123 }], notes: [] };
	const { asked, call } = phone(found, { ...served, toolGroups: { health: true }, toolPolicies: { health: "allow" }, grants: [{ botId: "jarvis", tool: "health_query", createdAt: 0 }] });
	expect(toolsFor("worker", "jarvis").includes("health_query")).toBe(true);
	expect(toolsFor("orchestrator", "jarvis").includes("health_query")).toBe(false);
	expect(decide("health_query", {}, role).kind).toBe("ask");
	const detail = (args: object) => english(describe("health_query", args as never).detail);
	expect(detail({ metric: "resting_heart_rate" })).toBe("Resting heart rate\nLast 7 days\nYour AI service gets the value of each day, and it can stay in this conversation.");
	expect(detail({ metric: "sleep", days: 14, end: "2026-12-20" })).toContain("Sleep\n14 days up to 2026-12-20\n");
	expect(detail({ metric: "steps", days: 1 })).toContain("Steps\nToday\n");
	expect((await call("health_query", { metric: "steps", days: 1 })).text).toContain("8123");
	expect(asked).toMatchObject([{ tool: "health_query", args: { metric: "steps", days: 1 } }]);
	expect((await phone({ status: "denied" }, { ...served, toolGroups: { health: true } }).call("health_query", { metric: "steps" })).text).toContain("doesn't let the app use the health data");
});
