// Whether this device's location may be read (docs/architecture/capabilities.md "Location"). Settings only shows it: the
// system asks the first time a request needs it, and keeps the answer.

import { effect, lifecycle, signal, untracked } from "nsh";
import { Agent } from "divergent-native";

type Access = "default" | "granted" | "denied" | "unavailable";
const access = signal<Access | null>(null);

/** What the user allows, read as the page that shows it opens and each time the app comes back: it may have been answered
 * or changed in the system's settings meanwhile. Null until the system has said. */
export function locationAccess() {
	effect(() => {
		if (lifecycle() === "active") untracked(() => void Agent.locationAccess().then((now) => access.set(now as Access), () => access.set("unavailable")));
	});
	return access;
}
