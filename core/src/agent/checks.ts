// Routine checks (docs/architecture/routines.md "Checks"): a script that looks whether a routine has anything to do, with
// no model. It runs as a codemode call in a conversation of its own, so it has the same sandbox, gate and recovery after a
// restart as any other script. In a model's place stands one that hands over the script it was given and stops.

import { fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";

export const CHECK_MODEL = { provider: "divergent-check", modelId: "script" } as const;
/** The most a check hands on, in characters of JSON: what a run is told of it. */
const MOST = 16_384;
const FOUND = "divergent-check:";

type Message = { role?: string; content?: string | { type?: string; text?: string }[]; isError?: boolean };

const textOf = (message: Message | undefined) => (typeof message?.content === "string" ? message.content : (message?.content ?? []).map((c) => c.text ?? "").join(""));

/** What stands in a model's place: no request leaves the device, and it costs nothing. */
export function checkProvider() {
	const faux = fauxProvider({ provider: CHECK_MODEL.provider, models: [{ id: CHECK_MODEL.modelId, contextWindow: 1_000_000 }] });
	const answer = (request: unknown) => {
		faux.appendResponses([answer]);
		const last = (request as { messages: Message[] }).messages.at(-1);
		return last?.role === "user" ? fauxAssistantMessage([fauxToolCall("codemode", { code: textOf(last) })], { stopReason: "toolUse" }) : fauxAssistantMessage("Checked.");
	};
	faux.setResponses([answer]);
	return faux.provider;
}

/** The script as it runs: `check` is the body of a function that gets `event`, what a webhook sent, or null. */
export function checkCode(check: string, event: unknown): string {
	return `const __found = JSON.stringify((await (async (event) => {\n${check}\n})(${JSON.stringify(event ?? null)})) ?? null);
if (__found.length > ${MOST}) throw new Error("A check returns at most ${MOST} characters of JSON");
text("${FOUND}" + __found);`;
}

/** What a check that ended found; null when there is nothing to do. */
export function checkResult(entries: readonly { model?: unknown }[]): { found: unknown } | { error: string } {
	const result = entries.flatMap((entry) => (Array.isArray(entry.model) ? (entry.model as Message[]) : [])).findLast((message) => message.role === "toolResult");
	const said = textOf(result);
	if (result === undefined || result.isError === true) {
		// The first line that says what went wrong, after what codemode puts before it.
		const lines = said.split("\n").map((line) => line.replace(/^\s*Script error:\s*/, "").trim());
		return { error: (lines.find((line) => line && !/^(Script failed|Wall time .*|Output:)$/.test(line)) ?? "It didn't run").slice(0, 300) };
	}
	const line = said.split("\n").findLast((l) => l.startsWith(FOUND));
	try {
		// `exit()` ends a script without a result.
		const found: unknown = line === undefined ? null : JSON.parse(line.slice(FOUND.length));
		return { found: found === false ? null : found };
	} catch {
		return { error: "It printed too much" };
	}
}
