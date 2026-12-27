// The person's time zone (docs/architecture/server.md "Client protocol"): that of the device they used last, which a server
// elsewhere doesn't share.

import { native } from "./native.ts";

let theirs: string | undefined;

/** Their zone, or the machine's own until a device has said one. */
export const localZone = (): string => theirs ?? (native.localTimeZone() || "UTC");

export function setLocalZone(zone: string | undefined): void {
	theirs = zone;
}
