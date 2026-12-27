// The whole agent on a real Harness with a faux model and a real sandbox, for tests of what it does by itself.
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
import { CodemodeSandbox } from "@earendil-works/pi-codemode";
import { fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import { clean, emitted, keyed } from "./host.ts";
import { App } from "../../src/agent/app.ts";
import { CheckStoreDoc, type RoutineRecord, RoutinesDoc } from "../../src/agent/state.ts";

export async function until<T>(what: string, look: () => T | undefined | false | null | Promise<T | undefined | false | null>): Promise<T> {
	for (let i = 0; i < 600; i++) {
		const found = await look();
		if (found) return found;
		await new Promise((r) => setTimeout(r, 10));
	}
	throw new Error(`Timed out waiting for ${what}`);
}

export async function start() {
	clean();
	keyed.add("deepseek");
	const app = new App();
	app.sandbox = new CodemodeSandbox();
	const faux = fauxProvider({ provider: "faux", models: [{ id: "m", contextWindow: 100_000 }] });
	app.models.models.setProvider(faux.provider);
	app.models.resolve = () => ({ provider: "faux", modelId: "m" });
	app.models.thinking = () => "off";
	await app.open();
	const sent: string[] = [];
	const answers: ReturnType<typeof fauxAssistantMessage>[] = [];
	/** What the classifier was asked, and its answers: a no once they run out. What workers say goes before `answers`. */
	const judged: string[] = [];
	const verdicts: string[] = [];
	const workers: ReturnType<typeof fauxAssistantMessage>[] = [];
	faux.setResponses(Array.from({ length: 60 }, () => (request: unknown) => {
		const text = JSON.stringify(request);
		if (text.includes("You answer one question with YES or NO")) {
			judged.push(text);
			return fauxAssistantMessage(verdicts.shift() ?? "NO");
		}
		sent.push(text);
		return (text.includes("You are a worker") ? workers.shift() : undefined) ?? answers.shift() ?? fauxAssistantMessage("Done.");
	}));
	let n = 0;
	const ask = async (message: Record<string, unknown>) => {
		const requestId = `c${++n}`;
		await app.client({ requestId, ...message } as never);
		return emitted.findLast((m) => m.type === "reply" && m.requestId === requestId)!;
	};
	await ask({ type: "hello" });
	const routine = async (id = "r1") => (await app.harness.snapshot(RoutinesDoc, context))?.routines[id] as RoutineRecord | undefined;
	const items = () => (emitted.filter((m) => m.type === "thread" && m.botId === "jarvis").at(-1)?.items ?? []) as { kind: string; card?: { type: string; text: string; title?: unknown } }[];
	return {
		app,
		sent,
		answers,
		judged,
		verdicts,
		workers,
		items,
		ask,
		routine,
		cards: (type: string) => items().filter((i) => i.card?.type === type).map((i) => i.card!.text),
		/** Has the bot make one, as the user would ask for it. */
		make: async (args: Record<string, unknown>) => {
			answers.push(fauxAssistantMessage([fauxToolCall("routine", { op: "create", ...(args.event ? {} : { every: "1h" }), ...args })], { stopReason: "toolUse" }), fauxAssistantMessage("Set."));
			await ask({ type: "submit", text: "Watch it for me" });
			await until("the routine", () => routine());
			await until("the run to end", () => !app.isBusy("jarvis"));
			sent.length = 0;
		},
		/** Its next time comes. */
		due: async () => {
			const runs = (await routine())!.runs;
			await app.harness.commit(async (tx) => void ((await tx.doc(RoutinesDoc)).routines.r1!.nextAt = Date.now() + 20), context);
			await app.rearmRoutine("r1");
			await until("the run", async () => (await routine())!.runs > runs);
			return ((await routine())!.lastOutcome as { key: string }).key;
		},
		kept: async () => (await app.harness.snapshot(CheckStoreDoc, context))?.values.r1,
	};
}

