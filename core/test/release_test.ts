import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { atLeast, macVersion, withVersion } from "../scripts/version.ts";

describe("a new Mac app's version", () => {
	test("goes up when Macs already have it", () => {
		expect(macVersion("0.0.1", "0.0.1")).toBe("0.0.2");
		expect(macVersion("0.0.9", "0.0.9")).toBe("0.0.10");
		expect(macVersion("0.0.1", "0.1.0")).toBe("0.1.1");
	});

	test("stays when it is already higher, or nothing was released", () => {
		expect(macVersion("0.1.0", "0.0.10")).toBe("0.1.0");
		expect(macVersion("0.0.10", "0.0.9")).toBe("0.0.10");
		expect(macVersion("1.0.0", "0.9.9")).toBe("1.0.0");
		expect(macVersion("0.0.1", null)).toBe("0.0.1");
	});

	test("is never lower than the last release's", () => {
		expect(atLeast("0.0.3", "0.0.10")).toBe("0.0.10");
		expect(atLeast("0.1.0", "0.0.10")).toBe("0.1.0");
		expect(atLeast("0.0.4", "0.0.4")).toBe("0.0.4");
	});

	test("must be three numbers", () => {
		expect(() => macVersion("0.1", "0.0.1")).toThrow("not a version");
	});

	test("is all that changes in nsh.json", () => {
		const text = readFileSync(join(import.meta.dir, "../../nsh.json"), "utf8");
		const { version: _, ...rest } = JSON.parse(text);
		const changed = withVersion(text, "9.8.7");
		expect(JSON.parse(changed)).toEqual({ version: "9.8.7", ...rest });
		expect(changed.split("\n").filter((line, i) => line !== text.split("\n")[i])).toEqual(['  "version": "9.8.7",']);
	});
});
