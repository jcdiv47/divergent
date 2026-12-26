import { expect, test } from "bun:test";
import "./support/host.ts";
import { digest } from "../src/agent/approvals.ts";

test("an approval is for one tool with exactly these arguments", () => {
	const one = digest("ssh_exec", { host: "nas", command: "uptime", nested: { a: 1, b: [1, 2] } });
	expect(one).toMatch(/^[0-9a-f]{64}$/);
	expect(digest("ssh_exec", { nested: { b: [1, 2], a: 1 }, command: "uptime", host: "nas" })).toBe(one);
	for (const [name, args] of [["ssh_read", { host: "nas", command: "uptime", nested: { a: 1, b: [1, 2] } }], ["ssh_exec", { host: "nas", command: "uptime ", nested: { a: 1, b: [1, 2] } }], ["ssh_exec", { host: "nas", command: "uptime", nested: { a: 1, b: [2, 1] } }]] as const) expect(digest(name, args)).not.toBe(one);
});
