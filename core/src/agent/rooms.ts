// Rooms for one person (bots.md "Rooms for one person"): two to eight of your bots discuss what you post. Members run
// one at a time in their own Threads with `origin: bot`; the coordinator, a durable task, fences the room context into
// each member's input, waits for that exact submission, and copies only its final text into the room. `PASS` stays out.
// A silent round, four rounds or eight requested turns end the discussion; so does Stop Discussion, a member busy
// elsewhere, or a member's handoffs turning off. Admission and the wait for the reply commit together, so the same task
// resumes after a restart.

import { defineDoc, defineDocFamily, defineTask, SubmissionSettled } from "@earendil-works/pi-durable";
import { env } from "./env.ts";
import { RoleDoc } from "./state.ts";
import { fence } from "./tools.ts";
import { english, said, type Said } from "./said.ts";

export const ROOM_MIN = 2;
export const ROOM_MAX = 8;
export const POST_LIMIT = 4000;
export const REPLY_LIMIT = 8000;
export const PAGE = 24;
const MAX_ROUNDS = 4;
const MAX_TURNS = 8;
const CONTEXT_LINES = 12;

export type Discussion = {
	id: string;
	/** The post that started it. */
	startedBy: string;
	round: number;
	turns: number;
	/** Who speaks next this round, in order. */
	queue: string[];
	/** Who was invited by name for the next round. */
	invited: string[];
	/** Whether anyone spoke this round. */
	spoke: boolean;
	/** The member answering now. */
	current?: string;
	status: "running" | "ended";
	endedReason?: Said;
};

export type Room = {
	id: string;
	name: string;
	members: string[];
	createdAt: number;
	status: "open" | "closed";
	discussion?: Discussion;
	/** Bumped on every change to the transcript, so the app knows to read it again. */
	rev: number;
	[key: string]: any;
};

/** The room directory, on the store's root conversation. */
export type RoomsState = { next: number; rooms: Record<string, Room>; [key: string]: any };

export const RoomsDoc = defineDoc<RoomsState>({
	kind: "app.rooms",
	version: 1,
	scope: "conversation",
	history: "latest",
	fork: "initial",
	initial: () => ({ next: 1, rooms: {} }),
	checkpointWhen: () => false,
});

export type RoomMessage = { id: string; author: string; text: Said; replyTo?: string; at: number; discussionId?: string; requestId?: string; [key: string]: any };

/** One room's transcript, keyed by room ID. */
export type RoomLog = { next: number; messages: RoomMessage[]; [key: string]: any };

export const RoomLogDoc = defineDocFamily<RoomLog, null>({
	kind: "app.room-log",
	version: 1,
	scope: "session",
	family: true,
	initial: () => ({ next: 1, messages: [] }),
	checkpointWhen: () => false,
});

/** `@Name` mentions of members, in the order they appear. */
export function mentions(text: string, names: { id: string; name: string }[]): string[] {
	const found: { id: string; at: number }[] = [];
	const lower = text.toLowerCase();
	for (const n of names) {
		const at = lower.indexOf(`@${n.name.toLowerCase()}`);
		if (at >= 0) found.push({ id: n.id, at });
	}
	return found.sort((a, b) => a.at - b.at).map((f) => f.id);
}

/** Who speaks first after your post: a mention wins over the reply target, then the author of a question at the end of
 * the conversation; otherwise every member, in the room's order. */
export function route(room: Room, log: RoomLog, post: RoomMessage, names: { id: string; name: string }[]): string[] {
	const mentioned = mentions(english(post.text), names).filter((id) => room.members.includes(id));
	if (mentioned.length) return mentioned;
	const replied = post.replyTo ? log.messages.find((m) => m.id === post.replyTo) : undefined;
	if (replied && room.members.includes(replied.author)) return [replied.author];
	const before = log.messages.filter((m) => m.id !== post.id);
	const last = before[before.length - 1];
	if (last && last.author !== "user" && room.members.includes(last.author) && english(last.text).trim().endsWith("?")) return [last.author];
	return [...room.members];
}

function nameOf(botId: string): string {
	return env().prefs().bots.find((b) => b.id === botId)?.name ?? english(said("bot.removed"));
}

/** What a member's model sees: the question that started the discussion, any quoted message, and up to 12 recent
 * lines, fenced as untrusted text. */
function roomContext(room: Room, log: RoomLog, discussion: Discussion, member: string): string {
	const start = log.messages.find((m) => m.id === discussion.startedBy);
	const quoted = start?.replyTo ? log.messages.find((m) => m.id === start.replyTo) : undefined;
	const recent = log.messages.slice(-CONTEXT_LINES).map((m) => `${m.author === "user" ? "User" : nameOf(m.author)}: ${english(m.text).replace(/\s+/g, " ").slice(0, 600)}`);
	const others = room.members.filter((id) => id !== member).map(nameOf);
	const body = [
		`Room: ${room.name}. Members besides you: ${others.join(", ")}.`,
		start ? `The question that started this discussion: ${english(start.text)}` : "",
		quoted ? `It replies to ${quoted.author === "user" ? "the user" : nameOf(quoted.author)}: ${english(quoted.text).slice(0, 1200)}` : "",
		`Recent lines:\n${recent.join("\n")}`,
	]
		.filter(Boolean)
		.join("\n\n");
	return [
		`You are taking part in a room discussion among the user's bots. Reply for the room in one short message. If you have nothing to add, reply exactly PASS. To invite another member for the next round, name them with @Name.`,
		fence(`room:${room.name}`, body),
	].join("\n");
}

type DiscussionState = { phase: "next"; waits?: number } | { phase: "reply"; member: string; key: string; conversationId: number };

/** The coordinator of one discussion. */
export const DiscussionTask = defineTask<{ roomId: string; discussionId: string; rootId: number }, DiscussionState, null>({
	name: "app.room",
	version: 1,
	initial: () => ({ phase: "next" }),
	phases: {
		next: async (task, runtime, context) => {
			const e = env();
			const { roomId, discussionId, rootId } = task.input;
			const rooms = (await runtime.snapshot(RoomsDoc, rootId as never, context)) as RoomsState | undefined;
			const room = rooms?.rooms[roomId];
			const discussion = room?.discussion;
			if (room === undefined || discussion?.id !== discussionId || discussion.status !== "running") {
				await runtime.commit(() => ({ status: "terminal", outcome: { status: "completed", result: null } }), context);
				return;
			}
			const end = async (reason: Said, notice?: Said) => {
				await runtime.commit(async (tx) => {
					const d = (await tx.doc(RoomsDoc, rootId as never)).rooms[roomId]?.discussion;
					if (d?.id === discussionId) {
						d.status = "ended";
						d.endedReason = reason;
						d.current = undefined;
					}
					if (notice) {
						const log = await tx.doc(RoomLogDoc, roomId, null);
						log.messages.push({ id: `m${log.next++}`, author: "system", text: notice, at: Date.now(), discussionId });
					}
					const r = (await tx.doc(RoomsDoc, rootId as never)).rooms[roomId];
					if (r) r.rev = (r.rev ?? 0) + 1;
					return { status: "terminal", outcome: { status: "completed", result: null } };
				}, context);
				e.changed();
			};
			let queue = [...discussion.queue];
			let round = discussion.round;
			let spoke = discussion.spoke;
			let invited = [...discussion.invited];
			if (queue.length === 0) {
				// The round is over: a silent round, four rounds or no invitation ends it.
				if (!spoke) return end(said("room.end.silent"));
				if (round >= MAX_ROUNDS) return end(said("room.end.rounds"));
				const next = invited.filter((id) => room.members.includes(id));
				if (next.length === 0) return end(said("room.end.done"));
				round += 1;
				queue = next;
				invited = [];
				spoke = false;
			}
			if (discussion.turns >= MAX_TURNS) return end(said("room.end.turns"));
			const member = queue.shift()!;
			const bot = e.prefs().bots.find((b) => b.id === member);
			if (bot === undefined || bot.handoffs !== true) return end(said("room.end.handoffs"), said("room.notice.off", { bot: bot?.name ?? said("room.aMember") }));
			if (e.isBusy(member)) {
				// A member that just answered may still be finishing its run: give it a few seconds before ending.
				const waits = (task.state.checkpoint as { waits?: number }).waits ?? 0;
				if (waits < 8) {
					await runtime.commit(() => ({ status: "sleeping", until: Date.now() + 1000, checkpoint: { phase: "next", waits: waits + 1 } }), context);
					return;
				}
				return end(said("room.end.busy"), said("room.notice.busy", { bot: bot.name }));
			}
			const conversationId = e.threadOf(member);
			const conversation = await runtime.conversation(conversationId as never, context);
			if (conversation === undefined) return end(said("room.end.gone"));
			const log = ((await runtime.snapshot(RoomLogDoc, roomId, context)) as RoomLog | undefined) ?? { next: 1, messages: [] };
			const turn = discussion.turns + 1;
			const key = `${discussionId}t${turn}`;
			const content = roomContext(room, log, { ...discussion, round }, member);
			// Admission and the wait for the reply commit together.
			await runtime.commit(async (tx) => {
				const d = (await tx.doc(RoomsDoc, rootId as never)).rooms[roomId]?.discussion;
				if (d === undefined || d.id !== discussionId || d.status !== "running") return { status: "terminal", outcome: { status: "completed", result: null } };
				Object.assign(await tx.doc(RoleDoc, conversationId as never), { origin: "bot" });
				await conversation.admit(tx, {
					type: "input",
					content,
					requestId: `room:${key}`,
					whenBusy: "reject",
					onAbort: "keep",
					notify: { taskId: runtime.taskId, key },
					entry: { kind: "app.input", data: { origin: "bot", source: "room", text: `${room.name}: ${english(log.messages.find((m) => m.id === d.startedBy)?.text ?? "").slice(0, 300)}`, from: "room", roomId, roomName: room.name, turnKey: key } },
				});
				d.queue = queue;
				d.round = round;
				d.spoke = spoke;
				d.invited = invited;
				d.turns = turn;
				d.current = member;
				return { status: "sleeping", signals: [SubmissionSettled.key(key)], checkpoint: { phase: "reply", member, key, conversationId } };
			}, context);
			e.changed();
		},
		reply: async (task, runtime, context) => {
			const e = env();
			const { roomId, discussionId, rootId } = task.input;
			const { member, key, conversationId } = task.state.checkpoint as { member: string; key: string; conversationId: number };
			const conversation = await e.harness.conversation(conversationId as never, context);
			let answer = "";
			if (conversation) {
				const page = (await conversation.entries({ order: "descending" }, 120, undefined, context)).items as unknown as { kind: string; data?: { turnKey?: string }; model?: { content?: unknown }[] }[];
				for (const entry of page) {
					if (entry.kind === "app.input" && entry.data?.turnKey === key) break;
					if (entry.kind !== "pi.assistant" || answer) continue;
					const content = entry.model?.[0]?.content;
					answer = (Array.isArray(content) ? (content as { type: string; text?: string }[]).filter((c) => c.type === "text").map((c) => c.text ?? "").join("") : String(content ?? "")).trim();
				}
			}
			const names = e.prefs().bots.map((b) => ({ id: b.id, name: b.name }));
			await runtime.commit(async (tx) => {
				const room = (await tx.doc(RoomsDoc, rootId as never)).rooms[roomId];
				const d = room?.discussion;
				// A stopped discussion publishes nothing more.
				if (room === undefined || d === undefined || d.id !== discussionId || d.status !== "running") return { status: "terminal", outcome: { status: "completed", result: null } };
				d.current = undefined;
				const pass = !answer || /^PASS\.?$/i.test(answer);
				if (!pass) {
					const log = await tx.doc(RoomLogDoc, roomId, null);
					log.messages.push({ id: `m${log.next++}`, author: member, text: answer.slice(0, REPLY_LIMIT), at: Date.now(), discussionId });
					if (log.messages.length > 400) log.messages.splice(0, log.messages.length - 400);
					d.spoke = true;
					room.rev = (room.rev ?? 0) + 1;
					for (const id of mentions(answer, names)) if (id !== member && room.members.includes(id) && !d.invited.includes(id)) d.invited.push(id);
				}
				return { status: "running", checkpoint: { phase: "next" } };
			}, context);
			e.changed();
		},
	},
	abort: async (_task, runtime, context) => {
		await runtime.commit(() => ({ status: "terminal", outcome: { status: "aborted" } }), context);
	},
});
