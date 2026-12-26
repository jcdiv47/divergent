// The agent core's entry, run by divergent-host on its own QuickJS VM. The UI's messages arrive through
// `__divergent.client(json)`; everything the agent says goes out through `__native.emit`.
import "./host/polyfills.ts";
import { App } from "./agent/app.ts";
import { native } from "./host/native.ts";

const app = new App();
const queue: string[] = [];
let ready = false;

type Message = Parameters<App["client"]>[0];

async function drain(): Promise<void> {
	while (ready && queue.length > 0) {
		const message = JSON.parse(queue.shift()!) as Message;
		const done = answer(message);
		if (!isThumb(message)) await done;
	}
}

/** Whether a message asks for a small picture. The host makes it on another thread, and it changes nothing, so what
 * was sent after it doesn't wait for it. */
function isThumb(message: Message): boolean {
	const asked = message.type === "bot-request" ? (message.command as Message | undefined) : message;
	return asked?.type === "asset" && asked.thumb === true;
}

async function answer(message: Message): Promise<void> {
	const started = Date.now();
	const type = message.type;
	const slow = setTimeout(() => native.log("warn", `client ${type} still running after 10 s`), 10_000);
	try {
		await app.client(message);
		clearTimeout(slow);
		if (Date.now() - started > 2000) native.log("warn", `client ${type} took ${Date.now() - started} ms`);
	} catch (error) {
		native.log("error", `client message failed: ${String(error)}`);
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
