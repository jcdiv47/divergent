import { expect, test } from "bun:test";
import "./support/host.ts";
import { digest } from "../src/agent/approvals.ts";

test("an approval is for one tool with exactly these arguments", () => {
	// The device works it out for itself (server/divergent-roster/src/proof.rs has the same).
	expect(digest("calendar_update_event", { revision: "r", id: "e1", title: "Zoë \"x\"\n" })).toBe("d695e4b1df533664d691a44dd122f4f4c588b7587d178e84de0604e66238f98a");
	const one = digest("ssh_exec", { host: "nas", command: "uptime", nested: { a: 1, b: [1, 2] } });
	expect(one).toMatch(/^[0-9a-f]{64}$/);
	expect(digest("ssh_exec", { nested: { b: [1, 2], a: 1 }, command: "uptime", host: "nas" })).toBe(one);
	for (const [name, args] of [["ssh_read", { host: "nas", command: "uptime", nested: { a: 1, b: [1, 2] } }], ["ssh_exec", { host: "nas", command: "uptime ", nested: { a: 1, b: [1, 2] } }], ["ssh_exec", { host: "nas", command: "uptime", nested: { a: 1, b: [2, 1] } }]] as const) expect(digest(name, args)).not.toBe(one);
});
