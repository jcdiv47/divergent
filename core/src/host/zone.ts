// The person's time zone (docs/architecture/server.md "Client protocol"): that of the device they used last, which a server
// elsewhere doesn't share.

import { native } from "./native.ts";

let theirs: string | undefined;
let systemZone: { value: string; at: number } | undefined;

/** Their zone, or the machine's own until a device has said one. */
export const localZone = (): string => {
	if (theirs !== undefined) return theirs;
	const now = Date.now();
	if (systemZone !== undefined && now - systemZone.at < 60_000) return systemZone.value;
	const value = native.localTimeZone() || "UTC";
	systemZone = { value, at: now };
	return value;
};

export function setLocalZone(zone: string | undefined): void {
	theirs = zone;
}

const offsetCache = new Map<string, number>();

/** Minutes east of UTC for `zone` at `epochMs`, cached by whole minute (zone transitions happen on minute boundaries). */
export function zoneOffset(zone: string, epochMs: number): number {
	if (zone === "UTC" || zone === "Etc/UTC" || zone === "GMT") return 0;
	const minute = Math.floor(epochMs / 60_000);
	const key = `${zone}\0${minute}`;
	const hit = offsetCache.get(key);
	if (hit !== undefined) return hit;
	const offset = native.zoneOffset(zone, epochMs);
	if (offsetCache.size >= 64) offsetCache.clear();
	offsetCache.set(key, offset);
	return offset;
}
