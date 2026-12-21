// The agent core's entry, run by divergent-host on its own QuickJS VM. The UI's messages arrive through
// `__divergent.client(json)`; everything the agent says goes out through `__native.emit`.
import "./host/polyfills.ts";
import { App } from "./agent/app.ts";
import { native } from "./host/native.ts";

const app = new App();
const queue: string[] = [];
let ready = false;

async function drain(): Promise<void> {
	while (ready && queue.length > 0) {
		const json = queue.shift()!;
		const started = Date.now();
		const type = (JSON.parse(json) as { type: string }).type;
		const slow = setTimeout(() => native.log("warn", `client ${type} still running after 10 s`), 10_000);
		try {
			await app.client(JSON.parse(json));
			clearTimeout(slow);
			if (Date.now() - started > 2000) native.log("warn", `client ${type} took ${Date.now() - started} ms`);
		} catch (error) {
			native.log("error", `client message failed: ${String(error)}`);
		}
	}
}

(globalThis as Record<string, unknown>).__divergent = {
	client(json: string) {
		queue.push(json);
		void drain();
	},
};

app.open().then(
	() => {
		ready = true;
		native.emit(JSON.stringify({ type: "ready" }));
		void drain();
	},
	(error) => {
		native.log("error", `the agent failed to open: ${error instanceof Error ? `${error.message}\n${error.stack}` : String(error)}`);
		native.emit(JSON.stringify({ type: "fatal", message: error instanceof Error ? error.message : String(error) }));
	},
);
