// What a device shared ahead of time (shared.ts): it answers when no device is there, says how old it is, and is gone when
// sharing ends.
import { expect, test } from "bun:test";
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import { settleHostCall } from "../src/host/hostcall.ts";
import { emitted, keyed } from "./support/host.ts";
import { start, until } from "./support/live.ts";
import { RoleDoc } from "../src/agent/state.ts";

const day = (n: number, time = "") => new Date(Date.now() + n * 86_400_000).toISOString().slice(0, 10) + time;
const event = (title: string, n: number, more: object = {}) => ({ id: title, title, start: day(n, "T09:00+00:00"), end: day(n, "T10:00+00:00"), calendar: "Home", ...more });

test("a read is answered from what a device shared while none is there, and only from what is still shared", async () => {
	const asked: string[] = [];
	let there = false;
	(globalThis.__native as { hostCall: unknown }).hostCall = (id: number, _: string, json: string) => {
		const { tool } = JSON.parse(json) as { tool: string };
		asked.push(tool);
		queueMicrotask(() => (there ? settleHostCall(id, true, JSON.stringify({ device: "Phone", deviceId: "phone", result: { status: "granted", events: [event("Live", 1)] } })) : settleHostCall(id, false, "unavailable: none of the user's devices that are connected now has it")));
	};
	const a = await start();
	const phone = (message: object) => a.ask({ client: "device:phone", ...message });
	const share = (group: string, on = true) => phone({ type: "share-save", group, on, name: "Sam's phone", authenticated: true });
	const state = () => emitted.filter((m) => m.type === "state").at(-1)!;
	const calendar = { status: "granted", from: day(0, "T00:00+00:00"), to: day(14, "T00:00+00:00"), events: [event("Dentist", 1), event("Trip", 9), { ...event("Fair", 3), start: day(3), end: day(3), allDay: true }] };
	await phone({ type: "hello", serves: ["calendar_list", "location_current", "reminders_list"] });

	// Nothing is kept until its switch is on, which needs the person.
	await phone({ type: "tool-data", group: "calendar", result: calendar });
	expect((await phone({ type: "share-save", group: "calendar", on: true })).ok).toBe(false);
	expect((await a.ask({ type: "share-save", group: "calendar", on: true, authenticated: true })).ok).toBe(false);
	expect((await share("contacts")).ok).toBe(false);
	expect(a.app.sharedAhead("calendar_list", {})).toBeUndefined();
	for (const group of ["calendar", "location", "reminders"]) expect((await share(group)).ok).toBe(true);
	await phone({ type: "tool-data", group: "calendar", result: calendar });
	await a.ask({ type: "tool-data", client: "device:mac", group: "calendar", result: { status: "granted", events: [] } });
	await phone({ type: "tool-data", group: "location", result: { status: "granted", latitude: 31.23456, longitude: 121.5, accuracy: 40 } });
	await phone({ type: "tool-data", group: "reminders", result: { status: "granted", todos: [{ id: "1", title: "Milk", list: "Shop", due: day(1) }, { id: "2", title: "Paint", list: "House" }] } });
	await until("it to show", () => Object.keys(state()?.shared.phone ?? {}).length === 3 && state().sharing.phone.length === 3);

	const titles = (args: object) => ((a.app.sharedAhead("calendar_list", args as never)?.result.events ?? null) as { title: string }[] | null)?.map((e) => e.title);
	expect(titles({})).toEqual(["Dentist", "Fair"]);
	expect(titles({ from: day(3), to: day(3) })).toEqual(["Fair"]);
	expect(titles({ from: day(1, "T09:30"), to: day(1, "T11:00") })).toEqual(["Dentist"]);
	expect(titles({ from: day(4), to: day(4) })).toEqual([]);
	expect(titles({ from: day(20), to: day(21) })).toBeUndefined();
	expect(a.app.sharedAhead("calendar_list", { from: day(8), to: day(30) })!.result.covers).toContain("only");
	const todos = (args: object) => ((a.app.sharedAhead("reminders_list", args as never)?.result.todos ?? null) as { title: string }[] | null)?.map((e) => e.title);
	expect([todos({}), todos({ list: "shop" }), todos({ due_before: day(1) }), todos({ due_before: day(0) }), todos({ completed: true })]).toEqual([["Milk", "Paint"], ["Milk"], ["Milk"], [], undefined]);

	// As a routine gets it: with its age, and what others wrote taints.
	await phone({ type: "tool-data", group: "calendar", result: { ...calendar, events: [event("Party", 1, { others: true })] } });
	await a.make({ name: "Brief", instruction: "What is on?" });
	const brief = async () => {
		a.answers.push(fauxAssistantMessage([fauxToolCall("calendar_list", {}), fauxToolCall("location_current", {})], { stopReason: "toolUse" }), fauxAssistantMessage("NO_REPLY"));
		await a.due();
		return a.sent.at(-1)!;
	};
	let told = await brief();
	expect(told).toContain("From Sam's phone (it isn't connected now: this is what it shared 0 min ago");
	expect(told).toContain("Party");
	expect(told).toContain("31.2346");
	expect(asked).toEqual(["calendar_list", "location_current"]);
	// The device itself goes first.
	there = true;
	told = await brief();
	expect(told).toContain("Live");
	expect(told).not.toContain("Party");
	there = false;

	// Gone with the switch, the group, the permission or the device.
	await share("reminders", false);
	expect(todos({})).toBeUndefined();
	await phone({ type: "tool-data", group: "location", result: { status: "unavailable" } });
	expect(a.app.sharedAhead("location_current", {})).toBeDefined();
	await phone({ type: "tool-data", group: "location", result: { status: "denied" } });
	expect(a.app.sharedAhead("location_current", {})).toBeUndefined();
	await a.ask({ type: "tools-save", group: "calendar", on: false, authenticated: true });
	expect(titles({})).toBeUndefined();
	await phone({ type: "tool-data", group: "calendar", result: calendar });
	expect(titles({})).toBeUndefined();
	await a.ask({ type: "tools-save", group: "calendar", on: true, authenticated: true });
	await phone({ type: "tool-data", group: "calendar", result: calendar });
	expect(titles({})).toBeDefined();
	await a.ask({ type: "devices", ids: ["mac"] });
	expect(titles({})).toBeUndefined();
	await until("nothing shared", () => JSON.stringify(state().shared) === "{}");
	expect((await a.app.harness.snapshot(RoleDoc, a.app.threadOf("jarvis") as never, context))?.tainted).not.toBe(true);
	await a.app.close();
	keyed.clear();
}, 30_000);
