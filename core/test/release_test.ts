import { describe, expect, test } from "bun:test";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { outdated, uploads } from "../scripts/site.ts";
import { atLeast, macVersion, nextBuild, withVersion } from "../scripts/version.ts";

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

describe("a build number", () => {
	test("is above the highest used, and never the same for the two workflows", () => {
		for (const highest of [0, 21, 22]) {
			const [testFlight, others] = [nextBuild(highest, true), nextBuild(highest, false)];
			expect(Math.min(testFlight, others)).toBe(highest + 1);
			expect([testFlight % 2, others % 2]).toEqual([1, 0]);
		}
	});
});

describe("the copy of a release on our own site", () => {
	const mac = "Divergent-0.0.7-macos-aarch64.tar.gz";
	const apk = "Divergent-0.0.7-android-aarch64.apk";

	test("has its manifest last, made from site.json, and an address for the first install", () => {
		const names = uploads(["latest.json", "latest.json.sig", "release.json", "site.json", "site.json.sig", mac, apk]).map((u) => [u.file, u.as]);
		expect(names).toEqual([
			[apk, apk],
			[mac, mac],
			[apk, "Divergent.apk"],
			["site.json.sig", "latest.json.sig"],
			["site.json", "latest.json"],
		]);
	});

	test("isn't made from a release without a manifest for it", () => {
		expect(() => uploads(["latest.json", "latest.json.sig", mac])).toThrow("no site.json");
	});

	test("deletes only other releases' files, a month after", () => {
		const now = Date.parse("2027-02-01T00:00:00Z");
		const old = "2026-12-01T00:00:00Z";
		const objects = [
			{ key: mac, lastModified: old },
			{ key: "Divergent-0.0.6-macos-aarch64.tar.gz", lastModified: old },
			{ key: "Divergent-0.0.5-android-aarch64.apk", lastModified: "2027-01-20T00:00:00Z" },
			{ key: "latest.json", lastModified: old },
			{ key: "Divergent.apk", lastModified: old },
		];
		expect(outdated(objects, [mac, "Divergent.apk"], now)).toEqual(["Divergent-0.0.6-macos-aarch64.tar.gz"]);
	});
});
