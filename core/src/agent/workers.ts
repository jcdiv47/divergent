// Durable tasks behind delegation and routines.
//
// A delegated task's worker conversation is owned by a background anchor task (`app.worker`), so it survives the
// orchestrator's turns and Stop (orchestration.md "Tasks"). The anchor submits the brief, sleeps until the worker
// settles, checks for a `report` (nudging up to three times), and delivers the report to the Thread unless an `await`
// is collecting it. A task waiting on a decision sleeps on the next round's key, which `steer_task` notifies.
//
// Each enabled routine has one sleeping task (`app.routine`) that wakes at its next due time
// (routines.md "The routine record"). A reminder posts its card with no model; a `run` routine gets a fresh worker in
// the `routine` role and delivers its final message as a card, to the assistant, or not at all (`NO_REPLY`).

import { plainText } from "./plain.ts";
import { configure, defineSignal, defineTask, SubmissionSettled } from "@earendil-works/pi-durable";
import { CodemodeStoreDoc } from "@earendil-works/pi-durable/codemode";
import { obj } from "@earendil-works/pi-schema";
import { CHECK_MODEL, checkCode, checkResult } from "./checks.ts";
import { env } from "./env.ts";
import { holds } from "./judge.ts";
import { nextDue } from "./schedule.ts";
import { CheckStoreDoc, PrefsDoc, RoleDoc, ROUTINE_CAP, isReminder, type RoutineEvent, type RoutineRecord, RoutinesDoc, type TaskRecord, TasksDoc } from "./state.ts";
import { briefText, fence, offeredFor, reportText, ROLES, toolsFor } from "./tools.ts";
import { type Said, said } from "./said.ts";

/** Wakes an event routine's sleeper: keyed `e<n>` by the routine's event count. */
export const EventSignal = defineSignal({ name: "app.routine-event", version: 1, schema: obj({}) });

const NUDGE = "You stopped without calling `report`. Call `report` now with your status, summary and result.";

type WorkerState = { phase: "start" } | { phase: "settled"; round: number; nudges: number };

export const WorkerTask = defineTask<{ taskId: string }, WorkerState, null>({
	name: "app.worker",
	version: 1,
	initial: () => ({ phase: "start" }),
	phases: {
		start: async (task, runtime, context) => {
			const tasks = await runtime.snapshot(TasksDoc, context);
			const record = tasks?.tasks[task.input.taskId];
			if (record === undefined || record.conversationId === undefined) {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			const conversation = await runtime.conversation(record.conversationId as never, context);
			await conversation!.submit(
				{ type: "input", content: briefText(record), requestId: `task:${record.id}:0`, notify: { taskId: runtime.taskId, key: "r0n0" } },
				context,
			);
			await runtime.commit(async (tx) => {
				const t = (await tx.doc(TasksDoc)).tasks[record.id];
				if (t && t.status === "queued") {
					t.status = "running";
					t.updatedAt = Date.now();
				}
				return { status: "sleeping", signals: [SubmissionSettled.key("r0n0")], checkpoint: { phase: "settled", round: 0, nudges: 0 } };
			}, context);
			env().changed();
		},
		settled: async (task, runtime, context) => {
			const { round, nudges } = task.state.checkpoint as { round: number; nudges: number };
			const tasks = await runtime.snapshot(TasksDoc, context);
			const record = tasks?.tasks[task.input.taskId];
			if (record === undefined) {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			const report = record.reports.find((r) => (r as { round?: number }).round === round);
			if (report === undefined && record.status !== "stopped") {
				if (nudges < 3) {
					const key = `r${round}n${nudges + 1}`;
					const conversation = await runtime.conversation(record.conversationId as never, context);
					await conversation!.submit({ type: "input", content: NUDGE, requestId: `nudge:${record.id}:${key}`, notify: { taskId: runtime.taskId, key } }, context);
					await runtime.commit(() => ({ status: "sleeping", signals: [SubmissionSettled.key(key)], checkpoint: { phase: "settled", round, nudges: nudges + 1 } }), context);
					return;
				}
				await runtime.commit(async (tx) => {
					const t = (await tx.doc(TasksDoc)).tasks[record.id]!;
					t.reports.push({ status: "failed", summary: "The worker stopped without reporting a result.", at: Date.now(), round } as never);
					t.status = "failed";
					t.updatedAt = Date.now();
					return undefined;
				}, context);
			}
			await deliver(task.input.taskId, round, runtime, context);
			const latest = (await runtime.snapshot(TasksDoc, context))?.tasks[task.input.taskId];
			env().changed();
			if (latest !== undefined && (latest.status === "needs_decision" || latest.status === "blocked")) {
				const key = `r${round + 1}n0`;
				await runtime.commit(() => ({ status: "sleeping", signals: [SubmissionSettled.key(key)], checkpoint: { phase: "settled", round: round + 1, nudges: 0 } }), context);
				return;
			}
			await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
		},
	},
	abort: async (task, runtime, context) => {
		await runtime.commit(async (tx) => {
			const t = (await tx.doc(TasksDoc)).tasks[task.input.taskId];
			if (t && !["done", "failed"].includes(t.status)) {
				t.status = "stopped";
				t.updatedAt = Date.now();
			}
			return { status: "terminal", outcome: { status: "aborted" } };
		}, context);
		env().changed();
	},
});

/** The report router (orchestration.md "Report routing"): an awaited report goes to its `await`, others to the Thread. */
async function deliver(
	taskId: string,
	round: number,
	runtime: { commit: (fn: (tx: import("@earendil-works/pi-durable").Tx) => Promise<undefined>, ctx: never) => Promise<void>; conversation: (id: never, ctx: never) => Promise<import("@earendil-works/pi-durable").ConversationHandle | undefined> },
	context: unknown,
): Promise<void> {
	let record: TaskRecord | undefined;
	let send = false;
	await runtime.commit(async (tx) => {
		const t = (await tx.doc(TasksDoc)).tasks[taskId];
		if (t === undefined) return undefined;
		record = JSON.parse(JSON.stringify(t)) as TaskRecord;
		if (!t.awaited && !t.delivered.includes(round)) {
			t.delivered.push(round);
			send = true;
			// What it read comes back with the report (trust.md "Web taint").
			if (t.tainted) (await tx.doc(RoleDoc, env().threadOf(t.botId) as never)).tainted = true;
		}
		return undefined;
	}, context as never);
	if (!send || record === undefined) return;
	const thread = await runtime.conversation(env().threadOf(record.botId) as never, context as never);
	await thread?.submit(
		{
			type: "input",
			content: reportText(record),
			whenBusy: "steer",
			requestId: `report:${taskId}:${round}`,
			entry: { kind: "app.input", data: { origin: "worker", source: "task", text: reportText(record), taskId } },
		},
		context as never,
	);
}

// ---- routines -------------------------------------------------------------

/** One run: when it was due, the event that started it, and what its check found (`tainted`: where others can write). */
type Due = { at: number; event?: RoutineEvent; found?: { payload: any; tainted: boolean }; screened?: true };
type RoutineState = { phase: "wait" } | ({ phase: "fire" } & Due) | ({ phase: "check"; conversationId: number } & Due) | ({ phase: "deliver"; conversationId: number } & Due);

export const RoutineTask = defineTask<{ routineId: string; test?: boolean }, RoutineState, null>({
	name: "app.routine",
	version: 1,
	initial: (input) => (input.test ? { phase: "fire", at: Date.now() } : { phase: "wait" }),
	phases: {
		wait: async (task, runtime, context) => {
			const state = await runtime.snapshot(RoutinesDoc, context);
			const routine = state?.routines[task.input.routineId];
			if (routine !== undefined && routine.status === "enabled" && routine.trigger.kind === "event") {
				// An event routine runs its queued event, or sleeps until the next one is queued.
				if (routine.pendingEvent !== undefined) {
					await runtime.commit(() => ({ status: "running", checkpoint: { phase: "fire", at: Date.now() } }), context);
					return;
				}
				await runtime.commit(() => ({ status: "sleeping", signals: [EventSignal.key(`e${(routine.eventSeq ?? 0) + 1}`)], checkpoint: { phase: "wait" } }), context);
				return;
			}
			if (routine === undefined || routine.status !== "enabled" || routine.nextAt === undefined) {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			await runtime.sleepUntil(routine.nextAt, { phase: "fire", at: routine.nextAt }, context);
		},
		fire: async (task, runtime, context) => {
			const { at, found, screened, ...due } = task.state.checkpoint as Due;
			let event = due.event;
			const state = await runtime.snapshot(RoutinesDoc, context);
			const routine = state?.routines[task.input.routineId];
			if (routine === undefined || (!task.input.test && routine.status !== "enabled")) {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			if (routine.trigger.kind === "event" && event === undefined && routine.pendingEvent !== undefined) {
				// Take the queued event in one commit: events arriving from now on queue the next run.
				await runtime.commit(async (tx) => {
					const r = (await tx.doc(RoutinesDoc)).routines[routine.id]!;
					event = r.pendingEvent;
					delete r.pendingEvent;
					return { status: "running", checkpoint: { phase: "fire", at, event } };
				}, context);
				return;
			}
			const e = env();
			const prefs = (await runtime.snapshot(PrefsDoc, context)) ?? e.prefs();
			const lastMessage = prefs.lastUserMessageAt[routine.botId] ?? Date.now();
			// A reminder never pauses; one that waits for its check isn't a reminder.
			const inactive = !isReminder(routine as RoutineRecord) && Date.now() - lastMessage > prefs.inactivityDays * 86_400_000;
			if (routine.check !== undefined && found === undefined && !inactive) {
				await runtime.commit(async (tx) => {
					const conversation = await tx.createConversation({ ownership: { kind: "task", taskId: runtime.taskId } });
					await configure(tx, conversation.id, {
						model: CHECK_MODEL,
						thinkingLevel: "off",
						tools: toolsFor("check", routine.botId).map((name) => ({ name })) as never,
						modelTools: [{ name: "codemode" }] as never,
						maxTurns: ROLES.check!.maxTurns,
					});
					Object.assign(await tx.doc(RoleDoc, conversation.id), { role: "check", botId: routine.botId, origin: event ? "event" : "routine", routineId: routine.id, ...(event ? { tainted: true } : {}) });
					const kept = (await tx.doc(CheckStoreDoc)).values[routine.id];
					if (kept !== undefined) (await tx.doc(CodemodeStoreDoc, conversation.id)).values = JSON.parse(JSON.stringify(kept));
					return { status: "running", checkpoint: { phase: "check", at, conversationId: conversation.id as number, ...(event ? { event } : {}) } };
				}, context);
				return;
			}
			// Before any model call of its own; one that is only a check and a text costs nothing. A test is the user's.
			if (!task.input.test && !inactive && (routine.action.kind === "run" || (routine.screen !== undefined && screened === undefined)) && (await e.dayIsSpent(routine.botId))) {
				await finishRun(task, runtime, context, at, said("outcome.dayLimit"));
				return;
			}
			if (routine.screen !== undefined && screened === undefined && !inactive) {
				if (!(await holds(e.threadOf(routine.botId), routine.screen, found?.payload ?? event?.payload))) {
					await finishRun(task, runtime, context, at, said("outcome.nothing"));
					return;
				}
				await runtime.commit(() => ({ status: "running", checkpoint: { phase: "fire", at, screened: true, ...(event ? { event } : {}), ...(found ? { found } : {}) } }), context);
				return;
			}
			if (routine.action.kind === "notify" && !inactive) {
				await e.postCard(routine.botId, { type: "reminder", routineId: routine.id, text: routine.action.text, at }, `reminder:${routine.id}:${at}`);
				e.notify(routine.botId, routine.name === routine.action.text ? said("card.reminder") : routine.name, routine.action.text, isReminder(routine as RoutineRecord) ? "reminder" : "routine", `reminder:${routine.id}@${at}`);
				await finishRun(task, runtime, context, at, said("outcome.reminded"));
				return;
			}
			if (inactive) {
				await finishRun(task, runtime, context, at, said("outcome.paused"), true);
				return;
			}
			const tier = (routine.action.kind === "run" ? routine.action.tier : undefined) ?? "fast";
			const model = e.models.resolve(prefs, tier);
			if (model === undefined) {
				await finishRun(task, runtime, context, at, said("outcome.noKey"));
				return;
			}
			// One commit makes the fresh worker and moves to `deliver`, so a crash before it makes nothing.
			await runtime.commit(async (tx) => {
				const conversation = await tx.createConversation({ ownership: { kind: "task", taskId: runtime.taskId } });
				await configure(tx, conversation.id, {
					model,
					thinkingLevel: e.models.thinking(model, tier),
					tools: toolsFor("routine", routine.botId).map((name) => ({ name })) as never,
					modelTools: offeredFor(toolsFor("routine", routine.botId)).map((name) => ({ name })) as never,
					maxTurns: ROLES.routine!.maxTurns,
				});
				// A webhook's run has `origin: event`: its payload is untrusted, and its writes ask (trust.md "Policy matrix").
				Object.assign(await tx.doc(RoleDoc, conversation.id), { role: "routine", botId: routine.botId, origin: event ? "event" : "routine", routineId: routine.id, ...(event || found?.tainted ? { tainted: true } : {}) });
				return { status: "running", checkpoint: { phase: "deliver", at, conversationId: conversation.id as number, ...(event ? { event } : {}), ...(found ? { found } : {}) } };
			}, context);
		},
		check: async (task, runtime, context) => {
			const { at, conversationId, event } = task.state.checkpoint as Due & { conversationId: number };
			const routine = (await runtime.snapshot(RoutinesDoc, context))?.routines[task.input.routineId];
			if (routine?.check === undefined) {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			const key = `check-${at}`;
			if ((await runtime.readSignal(SubmissionSettled, key, context)) === undefined) {
				const conversation = await runtime.conversation(conversationId as never, context);
				await conversation!.submit({ type: "input", content: checkCode(routine.check, event?.payload), requestId: `check:${routine.id}:${at}`, notify: { taskId: runtime.taskId, key } }, context);
				await runtime.commit(() => ({ status: "sleeping", signals: [SubmissionSettled.key(key)], checkpoint: { phase: "check", at, conversationId, ...(event ? { event } : {}) } }), context);
				return;
			}
			const result = checkResult((await runtime.context(conversationId as never, context)).entries);
			if ("error" in result) {
				// Told once, not at every due time it stays broken.
				if ((routine.lastOutcome as { key?: string } | undefined)?.key !== "outcome.checkFailed") {
					await env().postCard(routine.botId, { type: "notice", title: said("notice.check", { name: routine.name }), text: result.error, tone: "warning" }, `check:${routine.id}:${at}`);
				}
				await finishRun(task, runtime, context, at, said("outcome.checkFailed"));
				return;
			}
			await runtime.commit(async (tx) => {
				// A test leaves no trace, so the next due time finds what it would have found.
				if (!task.input.test) (await tx.doc(CheckStoreDoc)).values[routine.id] = JSON.parse(JSON.stringify((await tx.doc(CodemodeStoreDoc, conversationId as never)).values));
				if (result.found === null) return undefined;
				const tainted = (await tx.doc(RoleDoc, conversationId as never)).tainted === true;
				return { status: "running", checkpoint: { phase: "fire", at, found: { payload: result.found as never, tainted }, ...(event ? { event } : {}) } };
			}, context);
			if (result.found === null) await finishRun(task, runtime, context, at, said("outcome.nothing"));
		},
		deliver: async (task, runtime, context) => {
			const { at, conversationId, event, found } = task.state.checkpoint as Due & { conversationId: number };
			const state = await runtime.snapshot(RoutinesDoc, context);
			const routine = state?.routines[task.input.routineId];
			if (routine === undefined || routine.action.kind !== "run") {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			const key = `run-${at}`;
			const settled = await runtime.readSignal(SubmissionSettled, key, context);
			if (settled === undefined) {
				const conversation = await runtime.conversation(conversationId as never, context);
				const payload = event ? `\n\nThe ${event.source} event that started this run (delivery ${event.id}), as data:\n${fence(`webhook ${event.source}`, JSON.stringify(event.payload, null, 2))}` : "";
				const checked = found ? `\n\nWhat the routine's check found, as data:\n${fence("check", JSON.stringify(found.payload, null, 2))}` : "";
				const instruction = `${routine.action.instruction}${payload}${checked}\n\nDelivery: ${routine.delivery === "assistant" ? "assistant" : "direct"}. Routine: ${routine.name}. Now: ${new Date().toISOString()}.`;
				await conversation!.submit({ type: "input", content: instruction, requestId: `routine:${routine.id}:${at}`, notify: { taskId: runtime.taskId, key } }, context);
				await runtime.commit(() => ({ status: "sleeping", signals: [SubmissionSettled.key(key)], checkpoint: { phase: "deliver", at, conversationId, ...(event ? { event } : {}), ...(found ? { found } : {}) } }), context);
				return;
			}
			const { entries } = await runtime.context(conversationId as never, context);
			let answer = "";
			for (let i = entries.length - 1; i >= 0; i--) {
				const entry = entries[i]!;
				if (entry.kind !== "pi.assistant") continue;
				const message = (entry.model as { content?: { type: string; text?: string }[] }[] | undefined)?.[0];
				answer = (message?.content ?? []).filter((c) => c.type === "text").map((c) => c.text ?? "").join("").trim();
				if (answer) break;
			}
			const e = env();
			if (answer && answer !== "NO_REPLY" && routine.delivery !== "silent") {
				if (routine.delivery === "assistant") {
					await runtime.commit(async (tx) => {
						if ((await tx.doc(RoleDoc, conversationId as never)).tainted) (await tx.doc(RoleDoc, e.threadOf(routine.botId) as never)).tainted = true;
						return undefined;
					}, context);
					const thread = await runtime.conversation(e.threadOf(routine.botId) as never, context);
					const content = `[routine "${routine.name}" finished] ${answer}`;
					await thread?.submit({ type: "input", content, whenBusy: "steer", requestId: `routine-result:${routine.id}:${at}`, entry: { kind: "app.input", data: { origin: event ? "event" : "routine", source: "routine", text: content } } }, context);
				} else {
					await e.postCard(routine.botId, { type: "routine-result", routineId: routine.id, name: routine.name, text: answer, at }, `routine-result:${routine.id}:${at}`);
					e.notify(routine.botId, routine.name, plainText(answer, 180), "routine");
				}
			}
			// What it cost this month, which pauses it at its limit (runtime.md "Cost controls").
			const cost = await e.costOf(conversationId);
			const cap = routine.capUsd ?? ROUTINE_CAP;
			let over = false;
			await runtime.commit(async (tx) => {
				const r = (await tx.doc(RoutinesDoc)).routines[routine.id];
				if (r === undefined) return undefined;
				const usd = (r.month?.key === e.month() ? r.month.usd : 0) + cost;
				over = usd >= (r.capUsd ?? ROUTINE_CAP) && r.status === "enabled";
				r.month = { key: e.month(), usd, ...(over ? { reached: true as const } : {}) };
				return undefined;
			}, context);
			if (over) await e.postCard(routine.botId, { type: "notice", title: said("notice.routineLimit", { name: routine.name }), text: said("notice.routineLimitDetail", { amount: `$${cap}` }), tone: "warning" }, `limit:${routine.id}:${e.month()}:${cap}`);
			await finishRun(task, runtime, context, at, answer === "NO_REPLY" || !answer ? said("outcome.nothing") : said("outcome.delivered"), over);
		},
	},
	abort: async (_task, runtime, context) => {
		await runtime.commit(() => ({ status: "terminal", outcome: { status: "aborted" } }), context);
	},
});

async function finishRun(
	task: { input: { routineId: string; test?: boolean } },
	runtime: { commit: unknown },
	context: unknown,
	at: number,
	outcome: Said,
	pause = false,
): Promise<void> {
	await (runtime.commit as (fn: (tx: import("@earendil-works/pi-durable").Tx) => Promise<unknown>, ctx: unknown) => Promise<void>)(async (tx) => {
		const state = await tx.doc(RoutinesDoc);
		const routine = state.routines[task.input.routineId];
		if (routine === undefined) return { status: "terminal", outcome: { status: "completed", result: null } };
		routine.lastAt = at;
		routine.lastOutcome = outcome;
		routine.runs += 1;
		if (pause) routine.status = "paused";
		if (task.input.test) return { status: "terminal", outcome: { status: "completed", result: null } };
		if (routine.trigger.kind === "event") {
			delete routine.nextAt;
			if (routine.status !== "enabled") return { status: "terminal", outcome: { status: "completed", result: null } };
			// A queued event runs next; otherwise sleep until one is queued.
			if (routine.pendingEvent !== undefined) return { status: "running", checkpoint: { phase: "fire", at: Date.now() } };
			return { status: "sleeping", signals: [EventSignal.key(`e${(routine.eventSeq ?? 0) + 1}`)], checkpoint: { phase: "wait" } };
		}
		const next = routine.status === "enabled" ? nextDue(routine.trigger as never, routine.tz, Math.max(Date.now(), at), at) : undefined;
		if (next === undefined) delete routine.nextAt;
		else routine.nextAt = next;
		if (next === undefined) {
			if (routine.trigger.kind === "at" && routine.status === "enabled") routine.status = "done";
			return { status: "terminal", outcome: { status: "completed", result: null } };
		}
		return { status: "sleeping", until: next, checkpoint: { phase: "fire", at: next } };
	}, context);
	env().changed();
}
