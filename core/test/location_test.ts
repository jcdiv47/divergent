// Where the device is (capabilities.md "Location"): who may bring up the system's question, and what the model and the
// forecast service are told.
import { afterEach, expect, test } from "bun:test";
import { settleHostCall } from "../src/host/hostcall.ts";
import { setEnv } from "../src/agent/env.ts";
import { ALL_TOOLS, classOf, toolsFor } from "../src/agent/tools.ts";

const realFetch = globalThis.fetch;
afterEach(() => void (globalThis.fetch = realFetch));

/** Calls a tool in a run of `origin`, on a device that answers `found`. */
async function call(name: string, args: object, origin: string, found: object) {
	const asked: unknown[] = [];
	const urls: string[] = [];
	const cards: { place?: unknown }[] = [];
	(globalThis.__native as { hostCall: unknown }).hostCall = (id: number, service: string, json: string) => {
		asked.push([service, JSON.parse(json)]);
		queueMicrotask(() => settleHostCall(id, !("error" in found), "error" in found ? String(found.error) : JSON.stringify({ device: "Phone", result: found })));
	};
	globalThis.fetch = (async (url: string) => {
		urls.push(String(url));
		if (url.includes("geocoding")) return Response.json({ results: [{ name: "Oslo", latitude: 59.9, longitude: 10.7, country: "Norway" }] });
		return Response.json({ timezone: "UTC", daily: { time: ["2026-12-24"], weather_code: [0], temperature_2m_max: [3], temperature_2m_min: [-1] } });
	}) as never;
	setEnv({ role: async () => ({ role: "orchestrator", botId: "jarvis", origin, ...(origin === "user" ? { device: "p1" } : {}) }), prefs: () => ({ toolGroups: {} }), postCard: async (_: string, card: object) => void cards.push(card) } as never);
	const tool = ALL_TOOLS.find((t) => (t as unknown as { name: string }).name === name) as unknown as { execute: (...a: unknown[]) => Promise<{ output: { text: string }[]; isError: boolean }> };
	const result = await tool.execute(args, { conversationId: 1, taskId: 1 }, {});
	return { asked, urls, cards, text: result.output[0]!.text, isError: result.isError };
}

const HERE = { status: "granted", latitude: 31.23456, longitude: 121.47654, accuracy: 40 };

test("weather with no place is for where the device is, told to the service only roughly", async () => {
	const { asked, urls, cards, text } = await call("weather", {}, "user", HERE);
	expect(asked).toEqual([["device.tool", { tool: "location_current", args: {}, ask: true, device: "p1" }]]);
	expect(urls[0]).toContain("latitude=31.23&longitude=121.48&");
	expect(cards[0]!.place).toEqual({ key: "card.here" });
	expect(text).toStartWith("Where the user is (31.23, 121.48)");
});

test("a named place never reads the location", async () => {
	const { asked, cards } = await call("weather", { place: "Oslo" }, "user", HERE);
	expect(asked).toEqual([]);
	expect(cards[0]!.place).toBe("Oslo, Norway");
});

test("a routine never brings up the system's question", async () => {
	const { asked, urls, isError, text } = await call("weather", {}, "routine", { status: "default" });
	expect(asked).toEqual([["device.tool", { tool: "location_current", args: {}, ask: false }]]);
	expect(urls).toEqual([]);
	expect(isError).toBe(true);
	expect(text).toContain("ask them which city");
});

test("without permission the model hears why, and no forecast is guessed", async () => {
	const cases = [[{ status: "denied" }, "read the location of Phone"], [{ status: "unavailable" }, "location of Phone isn't available"], [{ status: "granted" }, "isn't available"], [{ error: "unavailable: nobody" }, "None of the user's devices is connected"]] as const;
	for (const [found, why] of cases) {
		const { urls, isError, text } = await call("weather", {}, "user", found);
		expect(text).toContain(why);
		expect(urls).toEqual([]);
		expect(isError).toBe(true);
		expect(text).toContain("ask them which city");
	}
});

test("location_current is a read that gives coordinates, offered where weather is", async () => {
	expect((await call("location_current", {}, "user", HERE)).text).toBe("latitude 31.2346, longitude 121.4765, within 40 m, says Phone");
	expect(classOf("location_current", {})).toBe("read");
	for (const role of ["orchestrator", "worker", "routine", "reader", "coder"]) expect(toolsFor(role, "jarvis").includes("location_current")).toBe(toolsFor(role, "jarvis").includes("weather"));
});
