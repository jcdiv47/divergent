// Which rows a Thread shows, and the room its last answer keeps (docs/architecture/app.md "Surfaces"). The live state is
// a new object many times a second while an answer streams: these read from it only what changes the rows, so a streamed
// token reaches the live row and no other.

import { computed, signal } from "nsh";
import { currentBot, type Item, liveState, threadHasEarlier, threadItems } from "./agent";
import { heldHeight } from "./components/thread";
import { type Queued, queuedFor } from "./queue";

const EARLIER = { kind: "earlier", id: "earlier" } as const;
const LIVE = { kind: "live", id: "live" } as const;
const FAILURE = { kind: "failure", id: "failure" } as const;
const EMPTY = { kind: "empty", id: "empty" } as const;

export type RowData = Item | Queued | typeof EARLIER | typeof LIVE | typeof FAILURE | typeof EMPTY;

const hasLive = computed(() => liveState().live !== null);
const hasFailure = computed(() => liveState().failure !== null);
const lastItem = computed(() => threadItems().at(-1)?.id);

/** A run is going in the Thread shown. */
export const threadBusy = computed(() => liveState().busy);

/** The Thread's rows, oldest first. */
export const threadRows = computed((): RowData[] => {
	const items = threadItems();
	const waiting = queuedFor(currentBot());
	const out: RowData[] = items.length === 0 && waiting.length === 0 && !threadBusy() ? [EMPTY] : [...(threadHasEarlier() ? [EARLIER] : []), ...items];
	if (hasLive()) out.push(LIVE);
	if (hasFailure() && !threadBusy()) out.push(FAILURE);
	out.push(...waiting);
	return out;
});

/** A message this long after the row before it starts a new stretch of the conversation. */
const PAUSE = 60 * 60_000;

/** Which of your messages have the time above them, by row (docs/DESIGN.md "Times in the Thread"): the first, your
 * first of a day, and one that comes an hour or more after what is above it. */
const headed = computed(() => {
	const out = new Set<string>();
	let before: number | undefined;
	let day: string | undefined;
	for (const row of [...threadItems(), ...queuedFor(currentBot())]) {
		if (row.at === undefined) continue;
		if (row.kind === "user" || row.kind === "queued") {
			const its = new Date(row.at).toDateString();
			if (before === undefined || its !== day || row.at - before >= PAUSE) out.add(row.id);
			day = its;
		}
		before = row.at;
	}
	return out;
});

/** Today, as the Thread last looked: "Today" above a message turns to "Yesterday" while the app stays open. */
export const today = signal(new Date().toDateString());

/** When the row was sent or came, for the swipe that shows times. */
export const timeOf = (row: RowData) => ("at" in row ? row.at : undefined);
/** The time above the row, for a message that has one. */
export const timeAbove = (row: RowData) => (headed().has(row.id) ? timeOf(row) : undefined);

/** The room its trace had stays under the last answer until something comes after it or a new run starts. */
export const heldFor = (id: string) => (!hasLive() && lastItem() === id ? heldHeight() : undefined);
