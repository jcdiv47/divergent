// The Persona: rules added to it, what the models read of it, and cards from when rules were called Directions.
import { expect, test } from "bun:test";
import { withRule } from "../src/agent/persona.ts";
import { personaText, workerPersona } from "../src/agent/prompts.ts";
import { classOf } from "../src/agent/tools.ts";
import { buildThread } from "../src/agent/view.ts";

test("a rule joins the list the Persona ends with, or starts one", () => {
	expect(withRule("", " Use metric units ")).toBe("- Use metric units");
	expect(withRule("Be dry.\n", "Use metric units")).toBe("Be dry.\n\n- Use metric units");
	expect(withRule("Be dry.\n\n- Use metric units", "Call me JC")).toBe("Be dry.\n\n- Use metric units\n- Call me JC");
});

test("the bot speaks with its Persona, and a worker reads only what the user wrote", () => {
	expect(personaText("Rack", "- Call me JC")).toEndWith("\n\n- Call me JC");
	expect(workerPersona("- Call me JC")).toEndWith("\n<persona>\n- Call me JC\n</persona>");
	expect(workerPersona("- Call me JC")).not.toContain("You are");
	expect(workerPersona(" ")).toBeUndefined();
});

test("adding to the Persona asks the user, and remembering a fact doesn't", () => {
	expect(classOf("remember", { kind: "persona", text: "x" })).toBe("admin");
	expect(classOf("remember", { kind: "fact", text: "x" })).toBe("draft");
});

test("cards from when rules were Directions show as the Persona's, or not at all", () => {
	const cards = [{ type: "direction-suggested", proposalId: "d1", text: "x" }, { type: "memory", kind: "direction", text: "x" }, { type: "directions-review", reviewId: "v1" }, { type: "notice", title: { key: "notice.secret.title" } }, { type: "memory", kind: "fact", text: "x" }];
	const { items } = buildThread(cards.map((data, i) => ({ id: i + 1, kind: "app.card", data })), undefined, false, undefined);
	expect(items.map((item) => item.kind === "card" && item.card)).toEqual([{ type: "persona-suggested", proposalId: "d1", text: "x" }, { type: "memory", kind: "persona", text: "x" }, { type: "memory", kind: "fact", text: "x" }]);
});
