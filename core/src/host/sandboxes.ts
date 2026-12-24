// Native codemode sandboxes: each script runs in a fresh QuickJS runtime on its own thread in divergent-host
// (`sandboxStart` / `sandboxDeliver` / `sandboxStop`), running Pi's own prelude and worker protocol.

import { CodemodeSandboxBase, type VmLauncher } from "../../node_modules/@earendil-works/pi-codemode/dist/runtime/execution.js";
import { PRELUDE_SOURCE } from "../../node_modules/@earendil-works/pi-codemode/dist/runtime/prelude-source.js";
import { native } from "./native.ts";

const handlers = new Map<number, (message: unknown) => void>();
let next = 1;

function fnv1a(text: string): string {
	let hash = 0x811c9dc5;
	for (let i = 0; i < text.length; i++) {
		hash ^= text.charCodeAt(i);
		hash = Math.imul(hash, 0x01000193);
	}
	return (hash >>> 0).toString(16).padStart(8, "0");
}

const FINGERPRINT = `divergent-host native quickjs 0.15.3, prelude ${fnv1a(PRELUDE_SOURCE)}, deterministic 1`;

/** Called by the host with each message a sandbox's script sends. */
export function sandboxEvent(id: number, json: string): void {
	try {
		handlers.get(id)?.(JSON.parse(json));
	} catch (error) {
		native.log("error", `sandbox ${id}: ${String(error)}`);
	}
}

const launch: VmLauncher = (data, events) => {
	const id = next++;
	handlers.set(id, (message) => events.message(message));
	native.sandboxStart(id, JSON.stringify({ ...data, fingerprint: `${FINGERPRINT}, heap ${data.memoryLimitBytes ?? "none"}` }), PRELUDE_SOURCE);
	return {
		post(message) {
			native.sandboxDeliver(id, JSON.stringify(message));
		},
		async stop() {
			handlers.delete(id);
			native.sandboxStop(id);
		},
	};
};

export const codemodeSandbox = new CodemodeSandboxBase({ timeoutMs: 120_000, memoryLimitBytes: 128 * 1024 * 1024 }, launch);
