// Which rows a Thread shows, and the room its last answer keeps (docs/architecture/app.md "Surfaces"). The live state is
// a new object many times a second while an answer streams: these read from it only what changes the rows, so a streamed
// token reaches the live row and no other.

import { computed } from "nsh";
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

/** When the row was sent or came, for the swipe that shows times. */
export const timeOf = (row: RowData) => ("at" in row ? row.at : undefined);

/** The room its trace had stays under the last answer until something comes after it or a new run starts. */
export const heldFor = (id: string) => (!hasLive() && lastItem() === id ? heldHeight() : undefined);
