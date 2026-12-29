// The bots you pinned to the top of the phone's list (docs/DESIGN.md "The list of bots"). Pins are this device's own, kept
// on it: the space isn't told.

import { signal, Storage, untracked } from "nsh";

const pins = signal<string[]>([]);

/** Every pin, in the order they were made. One whose bot is gone stays unseen. */
export const pinnedBots = () => pins();
export const isPinned = (id: string) => pins().includes(id);

export function pinBot(id: string, on: boolean) {
	const others = untracked(pins).filter((pin) => pin !== id);
	pins.set(on ? [...others, id] : others);
	void Storage.setItem("pinned-bots", JSON.stringify(untracked(pins)));
}

/** Reads the pins once, before the agent says which bots there are, so none jumps to its place. */
export async function recallPins() {
	try {
		pins.set(JSON.parse((await Storage.getItem("pinned-bots")) ?? "[]").filter((pin: unknown) => typeof pin === "string"));
	} catch (error) {
		console.error("pinned bots", error);
	}
}
