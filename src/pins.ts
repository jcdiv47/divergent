// The bots you pinned to the top of the phone's list (docs/DESIGN.md "The list of bots"), this device's and a paired Mac's
// alike. Pins are this device's own, kept on it: the Mac isn't told.

import { signal, Storage, untracked } from "nsh";

type Pin = { id: string; hub: string | null };
const pins = signal<Pin[]>([]);
const at = (id: string, hub: string | null) => (pin: Pin) => pin.id === id && pin.hub === hub;

/** Every pin, in the order they were made. One whose bot is gone stays unseen: a Mac that is away has sent no bots. */
export const pinnedBots = () => pins();
export const isPinned = (id: string, hub: string | null) => pins().some(at(id, hub));

export function pinBot(id: string, hub: string | null, on: boolean) {
	const others = untracked(pins).filter((pin) => !at(id, hub)(pin));
	pins.set(on ? [...others, { id, hub }] : others);
	void Storage.setItem("pinned-bots", JSON.stringify(untracked(pins)));
}

/** Reads the pins once, before the agent says which bots there are, so none jumps to its place. */
export async function recallPins() {
	try {
		pins.set(JSON.parse((await Storage.getItem("pinned-bots")) ?? "[]") as Pin[]);
	} catch (error) {
		console.error("pinned bots", error);
	}
}
