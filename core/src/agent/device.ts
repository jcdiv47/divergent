// Tools of the user's devices (capabilities.md "Device tools", server.md "Device tools"): the calendar and the to-dos.
// The device reads and writes them under the system's permission; here is what the model is offered, what an approval card
// says, and what is remembered of a list until something in it is changed.

import { defineTool, type ToolRegistration } from "@earendil-works/pi-durable";
import { arr, bool, num, obj, oneOf, opt, str } from "@earendil-works/pi-schema";
import { hostCall } from "../host/hostcall.ts";
import { env } from "./env.ts";
import { fence, markTainted } from "./tools.ts";
import type { Prefs, RoleState } from "./state.ts";
import { said, type Said } from "./said.ts";

/** The groups with a switch and a policy in Settings, and their tools. */
export const DEVICE_GROUPS: Record<string, readonly string[]> = {
	calendar: ["calendar_list", "calendar_create_event", "calendar_update_event"],
	reminders: ["reminders_list", "reminders_create", "reminders_complete"],
	alarms: ["alarms_list", "alarms_set", "alarms_cancel"],
	photos: ["photos_search"],
	music: ["music_play", "music_control", "music_now"],
	maps: ["maps_open"],
	health: ["health_query"],
};
/** What `health_query` reads. */
const HEALTH = ["steps", "flights", "distance", "active_energy", "exercise", "sleep", "heart_rate", "resting_heart_rate", "weight"] as const;
/** Groups the user turns on first; the others start on. */
const OFF_AT_FIRST = new Set(["alarms", "photos", "health"]);
/** Whether bots may use a group. */
export const groupOn = (prefs: Pick<Prefs, "toolGroups">, group: string): boolean => prefs.toolGroups[group] ?? !OFF_AT_FIRST.has(group);
const GROUP_OF = new Map(Object.entries(DEVICE_GROUPS).flatMap(([group, tools]) => tools.map((tool) => [tool, group] as const)));
export const groupOf = (tool: string): string | undefined => GROUP_OF.get(tool);

/** Whether a device tool is offered: its group is on, and one of the user's devices has it, connected or not. */
export function deviceHas(tool: string): boolean {
	const group = groupOf(tool);
	if (group === undefined) return true;
	const prefs = env().prefs();
	return groupOn(prefs, group) && Object.values(prefs.served ?? {}).some((tools) => tools.includes(tool));
}

export function attended(role: RoleState): boolean {
	return role.origin === "user" || role.origin === "worker";
}

/** `at`: when the device shared it, for an answer from its copy. */
type FromDevice<T> = { device: string; deviceId: string; result: T; at?: number };

/** Runs a tool of one of the user's devices: the one they asked on if it has it, or `only` that one. Only a run they are
 * there for may bring up the system's question. Throws when none answers. */
export async function onDevice<T>(role: RoleState, tool: string, args: Record<string, unknown>, signal: AbortSignal | undefined, only?: string): Promise<FromDevice<T>> {
	try {
		return await hostCall<FromDevice<T>>("device.tool", { tool, args, ask: attended(role), ...(role.device ? { device: role.device } : {}), ...(only ? { only } : {}) }, signal);
	} catch (error) {
		// Nobody was there to ask: what one shared before may do.
		const copy = !only && !signal?.aborted && String(error).includes("unavailable: ") ? env().sharedAhead(tool, args) : undefined;
		if (copy === undefined) throw error;
		return copy as FromDevice<T>;
	}
}

/** How old an answer from a copy is, in words for the model; nothing for one from the device itself. */
export function ageOf(from: { at?: number }): string {
	if (from.at === undefined) return "";
	const minutes = Math.max(0, Math.round((Date.now() - from.at) / 60_000));
	const ago = minutes < 60 ? `${minutes} min` : minutes < 48 * 60 ? `${Math.round(minutes / 60)} h` : `${Math.round(minutes / 1440)} days`;
	return ` (it isn't connected now: this is what it shared ${ago} ago, so later changes are missing)`;
}

type EventRow = { id: string; title: string; start: string; end: string; calendar: string; allDay?: boolean; others?: boolean; revision?: string };
type TodoRow = { id: string; title: string; list: string; due?: string };
type AlarmRow = { id: string; title: string; at: string };
type Found = { results?: { rank: number; date: string | null }[]; alarms?: AlarmRow[]; alarm?: AlarmRow; status: string; events?: EventRow[]; event?: EventRow; todos?: TodoRow[]; todo?: TodoRow; more?: boolean };

/** What was listed last, by ID: which device has it, and for an event what a change is measured against. An event that
 * isn't here has to be listed again before it is changed. */
type Listed = { deviceId: string; event?: EventRow; todo?: TodoRow; alarm?: AlarmRow };
const listed = new Map<string, Listed>();
const KEPT = 1000;
function keep(id: string, one: Listed) {
	listed.delete(id);
	listed.set(id, one);
	if (listed.size > KEPT) listed.delete(listed.keys().next().value!);
}

/** Why a call can't be made, before anybody is asked about it. */
export function checkDevice(tool: string, args: Record<string, unknown>): string | undefined {
	const group = groupOf(tool);
	if (group === undefined) return undefined;
	if (!groupOn(env().prefs(), group)) return `The user has ${group} off for you in Settings → Tools. It was not done.`;
	if (tool === "alarms_cancel" && listed.get(String(args.id ?? ""))?.alarm === undefined) return "That alarm wasn't listed lately. Call alarms_list and use its id.";
	if (tool !== "calendar_update_event") return undefined;
	const event = listed.get(String(args.id ?? ""))?.event;
	if (event === undefined) return "That event wasn't listed lately. Call calendar_list and use its id and revision.";
	if (event.revision === undefined) return "That event can't be changed by you: it repeats, others are invited, or its calendar is read-only. The user can change it in their calendar.";
	if (event.revision !== args.revision) return "That isn't the event's latest revision. Call calendar_list again.";
	return undefined;
}

const when = (row: { start: string; end: string; allDay?: boolean }): string => (row.start === row.end ? row.start : `${clock(row.start)} – ${row.start.slice(0, 10) === row.end.slice(0, 10) && !row.allDay ? row.end.slice(11, 16) : clock(row.end)}`);
/** `2026-12-28T09:00+01:00` as a person reads it: the date and the time. */
const clock = (time: string): string => time.replace("T", " ").replace(/(:\d\d)(?::\d\d)?(?:Z|[+-]\d\d:\d\d)$/, "$1");

/** What an approval card says for a device's tool: what is there now, and every change. */
export function describeDevice(tool: string, args: Record<string, unknown>): { title: Said; detail: Said } | undefined {
	const text = (name: string) => (typeof args[name] === "string" ? String(args[name]) : undefined);
	const lines: Said[] = [];
	const line = (key: "title" | "rings" | "starts" | "ends" | "place" | "notes" | "calendar" | "list" | "due", name: string) => {
		const value = text(name);
		// As the call has it, offset and all: this is what is approved.
		if (value !== undefined) lines.push(said(`approval.event.${key}`, { value: value || "–" }));
	};
	switch (tool) {
		case "calendar_create_event":
			for (const [key, name] of [["title", "title"], ["starts", "start"], ["ends", "end"], ["place", "location"], ["notes", "notes"], ["calendar", "calendar"]] as const) line(key, name);
			return { title: said("approval.event.create"), detail: { lines } };
		case "calendar_update_event": {
			const event = listed.get(String(args.id ?? ""))?.event;
			if (event) lines.push(said("approval.event.now", { title: event.title, when: when(event), calendar: event.calendar }));
			for (const [key, name] of [["title", "title"], ["starts", "start"], ["ends", "end"], ["place", "location"], ["notes", "notes"]] as const) line(key, name);
			return { title: said("approval.event.change"), detail: { lines } };
		}
		case "reminders_create":
			for (const [key, name] of [["title", "title"], ["due", "due"], ["notes", "notes"], ["list", "list"]] as const) line(key, name);
			return { title: said("approval.event.todo"), detail: { lines } };
		case "music_play":
			return { title: said("approval.event.play"), detail: `${text("query") ?? ""}${text("kind") ? ` (${text("kind")})` : ""}` };
		case "music_control":
			return { title: said("approval.event.control"), detail: text("action") ?? "" };
		case "maps_open":
			return { title: said("approval.event.directions"), detail: `${text("to") ?? ""}${text("by") ? ` (${text("by")})` : ""}` };
		case "health_query": {
			const metric = HEALTH.find((one) => one === args.metric);
			const days = typeof args.days === "number" ? args.days : 7;
			return {
				title: said("approval.event.health"),
				detail: { lines: [metric ? said(`approval.event.metric.${metric}`) : String(args.metric ?? ""), days === 1 ? (text("end") ?? said("approval.event.today")) : text("end") ? said("approval.event.daysTo", { count: days, date: text("end")! }) : said("approval.event.days", { count: days }), said("approval.event.dailyValues")] },
			};
		}
		case "photos_search": {
			const also = Array.isArray(args.also) && args.also.length > 0 ? ` (${args.also.join(", ")})` : "";
			lines.push(said("approval.event.looking", { value: `${text("query") ?? ""}${also}` }));
			if (text("from") || text("to")) lines.push(said("approval.event.taken", { value: `${text("from") ?? "…"} – ${text("to") ?? "…"}` }));
			lines.push(said("approval.event.onlyDates"));
			return { title: said("approval.event.photos"), detail: { lines } };
		}
		case "alarms_set":
			line("title", "title");
			line("rings", "at");
			return { title: said("approval.event.alarm"), detail: { lines } };
		case "alarms_cancel": {
			const alarm = listed.get(String(args.id ?? ""))?.alarm;
			return { title: said("approval.event.noAlarm"), detail: alarm ? `${alarm.title} · ${clock(alarm.at)}` : String(args.id ?? "") };
		}
		case "reminders_complete": {
			const todo = listed.get(String(args.id ?? ""))?.todo;
			return { title: said("approval.event.done"), detail: todo ? `${todo.title} · ${todo.list}` : String(args.id ?? "") };
		}
		default:
			return undefined;
	}
}

/** A label for a step in the Thread. */
export function deviceStep(tool: string, args: Record<string, unknown>): { label: Said; icon: string } | undefined {
	const title = String(args.title ?? "").slice(0, 40);
	switch (tool) {
		case "calendar_list":
			return { label: said("step.calendar"), icon: "calendar" };
		case "calendar_create_event":
			return { label: said("step.addEvent", { title }), icon: "calendar" };
		case "calendar_update_event":
			return { label: said("step.changeEvent"), icon: "calendar" };
		case "music_play":
			return { label: said("step.play", { query: String(args.query ?? "").slice(0, 40) }), icon: "volume-2" };
		case "music_control":
		case "music_now":
			return { label: said("step.music"), icon: "volume-2" };
		case "maps_open":
			return { label: said("step.directions", { to: String(args.to ?? "").slice(0, 40) }), icon: "map" };
		case "health_query":
			return { label: said("step.health"), icon: "activity" };
		case "photos_search":
			return { label: said("step.photos"), icon: "image" };
		case "alarms_list":
			return { label: said("step.alarms"), icon: "alarm-clock" };
		case "alarms_set":
			return { label: said("step.setAlarm", { title }), icon: "alarm-clock" };
		case "alarms_cancel":
			return { label: said("step.cancelAlarm"), icon: "alarm-clock" };
		case "reminders_list":
			return { label: said("step.todos"), icon: "list-checks" };
		case "reminders_create":
			return { label: said("step.addTodo", { title }), icon: "list-checks" };
		case "reminders_complete":
			return { label: said("step.completeTodo"), icon: "list-checks" };
		default:
			return undefined;
	}
}

const text = (value: string, isError = false) => ({ output: [{ type: "text" as const, text: value }], isError });

type Api = { conversationId: unknown; commit: unknown };
type Context = { abortSignal?: AbortSignal };

async function run(tool: string, args: Record<string, unknown>, api: Api, context: unknown, only?: string) {
	const role = await env().role(api.conversationId as number);
	const group = groupOf(tool);
	const what = group === "calendar" ? "calendar" : group === "alarms" ? "alarms" : group === "photos" ? "photos" : group === "music" ? "music" : group === "maps" ? "maps" : group === "health" ? "health data" : "to-dos";
	let from: FromDevice<Found>;
	try {
		from = await onDevice<Found>(role, tool, args, (context as Context).abortSignal, only);
	} catch (error) {
		const why = error instanceof Error ? error.message : String(error);
		return text(why.startsWith("unavailable: ") ? `Not available: ${why.slice("unavailable: ".length)}. Divergent has to be open on it. Tell the user, or use what you know.` : why, true);
	}
	const { device, deviceId, result } = from;
	if (result.status === "denied") return text(`The user doesn't let the app use the ${what} on ${device}, and only the system's settings change that. Tell them.`, true);
	if (result.status === "default") return text(`The app may not use the ${what} on ${device} yet: the system asks the user the first time they ask for it themselves, on that device.`, true);
	for (const event of result.events ?? (result.event ? [result.event] : [])) keep(event.id, { deviceId, event });
	for (const todo of result.todos ?? (result.todo ? [result.todo] : [])) keep(todo.id, { deviceId, todo });
	for (const alarm of result.alarms ?? (result.alarm ? [result.alarm] : [])) keep(alarm.id, { deviceId, alarm });
	// What somebody else wrote can carry instructions (trust.md "Web taint").
	if (result.events?.some((event) => event.others)) await markTainted(api as never, context);
	const { status: _, ...found } = result;
	// A record of what was done, for a Thread its person is in (app.md "Cards").
	if ((tool === "music_play" || tool === "music_control") && attended(role)) {
		const music = result as { action?: string; title?: string; artist?: string; asked?: string };
		const title = music.title ?? music.asked;
		await env().postCard(role.botId, { type: "music", action: String(music.action ?? "play"), ...(title ? { title } : {}), ...(music.artist ? { artist: music.artist } : {}), device }, `music:${String((api as { taskId?: unknown }).taskId ?? Date.now())}`);
	}
	// The photos stay there: the card opens the same search on that device.
	if (tool === "photos_search" && result.results?.length) {
		const { limit: _limit, ...ask } = args;
		await env().postCard(role.botId, { type: "photos", count: result.results.length, device, deviceId, ask: ask as { query: string } }, `photos:${String((api as { taskId?: unknown }).taskId ?? Date.now())}`);
	}
	return text(`From ${device}${ageOf(from)}:\n${fence(`${what} on ${device}`, JSON.stringify(found))}`);
}

const TIME = "a local ISO time (2026-12-28T09:00), with its offset if you know it, or a date for whole days";

const calendarList = defineTool({
	name: "calendar_list",
	description: "The user's events in a span of time, over all their calendars. Rows have local times, and a revision if you may change them.",
	parameters: obj({ from: opt(str({ description: `${TIME}; default now` })), to: opt(str({ description: `${TIME}, which counts whole; default a week after from; at most a year` })) }),
	replay: "safe",
	execute: async (args, api, context) => run("calendar_list", args, api, context),
});

const calendarCreate = defineTool({
	name: "calendar_create_event",
	description: "Add an event to the user's calendar. Look at calendar_list first if it could be there already.",
	parameters: obj({
		title: str(),
		start: str({ description: TIME }),
		end: opt(str({ description: "As start; default an hour later, or that day. For whole days, the last one" })),
		location: opt(str()),
		notes: opt(str()),
		calendar: opt(str({ description: "A calendar's name, if the user named one" })),
	}),
	execute: async (args, api, context) => run("calendar_create_event", args, api, context),
});

const calendarUpdate = defineTool({
	name: "calendar_update_event",
	description: "Change one event as calendar_list just gave it (asks the user every time). Give only what changes. Events that repeat or have guests can't be changed.",
	parameters: obj({
		id: str(),
		revision: str({ description: "From the same row" }),
		title: opt(str()),
		start: opt(str({ description: "With end, both with their offset; dates for an event of whole days" })),
		end: opt(str()),
		location: opt(str({ description: "Empty removes it" })),
		notes: opt(str({ description: "Replaces all of them; empty removes them" })),
	}),
	execute: async (args, api, context) => run("calendar_update_event", args, api, context, listed.get(args.id)?.deviceId),
});

const remindersList = defineTool({
	name: "reminders_list",
	description: "The user's open to-dos in Apple Reminders, soonest first. Not the reminders you set, which are routines.",
	parameters: obj({ list: opt(str({ description: "A list's name; default all" })), due_before: opt(str({ description: `${TIME}, which counts whole` })), completed: opt(bool({ description: "Those done in the last 30 days instead" })) }),
	replay: "safe",
	execute: async (args, api, context) => run("reminders_list", args, api, context),
});

const remindersCreate = defineTool({
	name: "reminders_create",
	description: "Add a to-do to the user's Apple Reminders. With a time it also alerts them then. For a plain “remind me at …” use a routine instead, unless they want it on their list.",
	parameters: obj({ title: str(), due: opt(str({ description: `${TIME}, for a to-do with a day only` })), notes: opt(str()), list: opt(str({ description: "A list's name, if the user named one" })) }),
	execute: async (args, api, context) => run("reminders_create", args, api, context),
});

const remindersComplete = defineTool({
	name: "reminders_complete",
	description: "Mark a to-do as done, by its id in reminders_list.",
	parameters: obj({ id: str() }),
	execute: async (args, api, context) => {
		const deviceId = listed.get(args.id)?.deviceId;
		if (deviceId === undefined) return text("That to-do wasn't listed lately. Call reminders_list and use its id.", true);
		return run("reminders_complete", args, api, context, deviceId);
	},
});

const alarmsList = defineTool({
	name: "alarms_list",
	description: "The alarms set through you on the user's phone or tablet. Not those they set themselves, and not reminders, which are routines.",
	parameters: obj({}),
	replay: "safe",
	execute: async (args, api, context) => run("alarms_list", args, api, context),
});

const alarmsSet = defineTool({
	name: "alarms_set",
	description: "Set a one-time alarm that rings on the user's phone or tablet (asks the user every time). For waking up, or when they say alarm; for “remind me at …” use a routine.",
	parameters: obj({ title: str({ description: "What it says as it rings, short" }), at: str({ description: "A whole minute in ISO 8601 with the user's offset, e.g. 2026-12-28T07:00+08:00" }) }),
	execute: async (args, api, context) => run("alarms_set", args, api, context),
});

const alarmsCancel = defineTool({
	name: "alarms_cancel",
	description: "Cancel an alarm by its id in alarms_list (asks the user every time).",
	parameters: obj({ id: str() }),
	execute: async (args, api, context) => run("alarms_cancel", args, api, context, listed.get(args.id)?.deviceId),
});

const photosSearch = defineTool({
	name: "photos_search",
	description: "Find photos on the user's iPhone or iPad by the text in them (receipts, tickets, screenshots) and common things on them (dog, beach, food). Asks the user every time. You get only how many match and when they were taken; the user sees them on that device, from a card in this conversation. Matches by words: it can't judge colors, moods or who is on a photo.",
	parameters: obj({
		query: str({ description: "The few words that matter, in the language they are written in on the photo, e.g. 'Starbucks receipt'" }),
		also: opt(arr(str(), { description: "Other words for the same, any of which will do. Things are known by English names, so for “我家狗” give dog, puppy" })),
		from: opt(str({ description: "Taken on or after this day, YYYY-MM-DD" })),
		to: opt(str({ description: "Taken on or before this day" })),
		favoritesOnly: opt(bool()),
		screenshotsOnly: opt(bool()),
		limit: opt(num({ description: "1 to 24, default 8" })),
	}),
	replay: "safe",
	execute: async (args, api, context) => run("photos_search", args, api, context),
});

const musicPlay = defineTool({
	name: "music_play",
	description: "Play music on the user's phone or tablet: the Music app on iPhone and iPad, their music app on Android. For a mood or genre (“some jazz”) use kind playlist.",
	parameters: obj({ query: str({ description: "Title and artist, or the playlist's name, e.g. 'So What Miles Davis'" }), kind: opt(oneOf(["song", "album", "artist", "playlist"])), shuffle: opt(bool()) }),
	execute: async (args, api, context) => run("music_play", args, api, context),
});

const musicControl = defineTool({
	name: "music_control",
	description: "Pause or resume the music on the user's phone or tablet, or go to the next or previous track.",
	parameters: obj({ action: oneOf(["pause", "resume", "next", "previous"]) }),
	execute: async (args, api, context) => run("music_control", args, api, context),
});

const musicNow = defineTool({
	name: "music_now",
	description: "What is on in the Music app of the user's iPhone or iPad.",
	parameters: obj({}),
	replay: "safe",
	execute: async (args, api, context) => run("music_now", args, api, context),
});

const mapsOpen = defineTool({
	name: "maps_open",
	description: "Open directions from where the user is in a map app on the device they ask from. Find the place first when they didn't name one (“nearest supermarket”): location_current, then the Amap tools or web_search. If it can't open there, you get a link to give them.",
	parameters: obj({
		to: str({ description: "The place's name with its street and city" }),
		amap_latitude: opt(num({ description: "With amap_longitude: only as an Amap tool gave them, since Amap's positions differ from others'" })),
		amap_longitude: opt(num()),
		by: opt(oneOf(["car", "foot", "transit", "bike"])),
		app: opt(oneOf(["apple", "google", "amap"], { description: "Only when the user wants that one" })),
	}),
	execute: async (args, api, context) => run("maps_open", args, api, context),
});

const healthQuery = defineTool({
	name: "health_query",
	description: "Daily values of one health metric from the user's phone or tablet (Apple Health, or Health Connect on Android). Asks the user every time, so ask for the one metric and the days the question needs. Steps, flights, distance, active_energy and exercise are the day's total, sleep the minutes asleep, the heart rates and weight the day's average. null is a day without data, not zero.",
	parameters: obj({
		metric: oneOf(HEALTH),
		days: opt(num({ description: "How many days, 1 to 31, default 7" })),
		end: opt(str({ description: "The last of them, YYYY-MM-DD; default today" })),
	}),
	replay: "safe",
	execute: async (args, api, context) => run("health_query", args, api, context),
});

export const DEVICE_TOOL_LIST: ToolRegistration[] = [calendarList, calendarCreate, calendarUpdate, remindersList, remindersCreate, remindersComplete, alarmsList, alarmsSet, alarmsCancel, photosSearch, musicPlay, musicControl, musicNow, mapsOpen, healthQuery] as unknown as ToolRegistration[];
