// What the agent says to the user (docs/DESIGN.md "Language"): a key and values for the UI, English for the model.
import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import "./support/host.ts";
import en from "../../locales/en.json";
import { english, parts, refuse, said, saidOf } from "../src/agent/said.ts";
import { describeTrigger } from "../src/agent/schedule.ts";
import { stepLabel } from "../src/agent/tools.ts";
import { buildThread, failureText } from "../src/agent/view.ts";

test("a text is a key and its values, and reads in English", () => {
	const text = said("step.onHost", { host: "studio", command: "uptime" });
	expect(text).toEqual({ key: "step.onHost", values: { host: "studio", command: "uptime" } });
	expect(english(text)).toBe("On studio: uptime");
	expect(english(parts("Jarvis", undefined, "", said("bot.removed")))).toBe("Jarvis · A removed bot");
	expect(english({ lines: ["a", said("dataset.more", { count: 3 })] })).toBe("a\nand 3 more");
	expect(english(said("kit.set", { section: said("kit.bots"), items: { list: [said("bot.removed"), "home"] } }))).toBe("Bots: A removed bot, home");
});

test("a refusal's message is English and carries the text; another error is shown as it is", () => {
	const error = refuse("error.botTaken", { name: "Homelab" });
	expect(error.message).toBe("There is already a bot named Homelab");
	expect(saidOf(error)).toEqual({ key: "error.botTaken", values: { name: "Homelab" } });
	expect(saidOf(new Error("disk full"))).toBe("disk full");
});

test("schedules carry times and days for the UI to write", () => {
	expect(describeTrigger({ kind: "cron", time: "08:00", days: [1, 2, 3, 4, 5] })).toEqual({ key: "schedule.weekdays", values: { time: { time: "08:00" } } });
	const text = (trigger: Parameters<typeof describeTrigger>[0]) => english(describeTrigger(trigger));
	expect(text({ kind: "cron", time: "08:00" })).toBe("Daily at 8:00 AM");
	expect(text({ kind: "cron", time: "18:30", days: [3, 1] })).toBe("Mon, Wed at 6:30 PM");
	expect(text({ kind: "every", every: "2h" })).toBe("Every 2h");
	expect(text({ kind: "event", source: "ci", filter: { status: "failed" } })).toBe("When a ci event arrives with status = failed");
});

test("steps and failures are texts; what a call left out has a name of its own", () => {
	expect(english(stepLabel("weather", {}).label)).toBe("Checking the weather");
	expect(english(stepLabel("vault_append", {}).label)).toBe("Adding to a dataset");
	expect(stepLabel("vault_append", {}).label).toEqual({ key: "step.append", values: { dataset: { key: "step.aDataset" } } });
	expect(failureText("model_error")).toEqual({ key: "failure.model_error" });
	const call = (id: string) => ({ type: "toolCall", id, name: "vault_search", arguments: { query: id } });
	const { items } = buildThread([{ id: 1, kind: "pi.assistant", model: [{ role: "assistant", content: [call("a"), call("b")] }] }], undefined, false, undefined);
	expect(items).toMatchObject([{ kind: "answer", steps: [{ label: { key: "step.searchNotes" }, count: 2 }] }]);
});

test("every text the agent can say is used, with the values it takes", () => {
	const source = readdirSync(join(import.meta.dir, "../src/agent")).map((f) => readFileSync(join(import.meta.dir, "../src/agent", f), "utf8")).join("\n");
	const used = new Set([...source.matchAll(/"([a-z]\w*(?:\.\w+)+)"/g)].map((m) => m[1]!));
	const patterns = [...source.matchAll(/said\(`([\w.]+)\.\$\{/g)].map((m) => `${m[1]}.`);
	const keys = (texts: object, prefix = ""): string[] => Object.entries(texts).flatMap(([k, v]) => (typeof v === "string" ? [`${prefix}${k}`] : keys(v, `${prefix}${k}.`)));
	expect(keys(en.said).filter((key) => !used.has(key) && !patterns.some((p) => key.startsWith(p)))).toEqual([]);
});
