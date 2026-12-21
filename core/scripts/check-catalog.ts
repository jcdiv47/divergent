// Checks the model catalog (core/catalog.json) against the rules in docs/architecture/runtime.md "The model catalog":
// its shape, that every listed model and tier default is one the pinned pi-ai can call, and, given CATALOG_BASE (a git
// ref), that "updated" moved forward when anything else in it changed. `bun run check:catalog`.

import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { problems } from "../src/agent/catalog.ts";
import { knows, PROVIDERS } from "./pi-models.ts";

const FILE = join(import.meta.dir, "..", "catalog.json");
const text = readFileSync(FILE, "utf8");
const catalog = JSON.parse(text);
const found = problems(catalog, PROVIDERS, knows);

if (text !== `${JSON.stringify(catalog, null, "\t")}\n`) found.push("catalog.json is not formatted as the sync writes it (tabs, one trailing newline)");

const base = process.env.CATALOG_BASE;
if (base) {
	let before: { updated?: string } | undefined;
	try {
		before = JSON.parse(execFileSync("git", ["show", `${base}:core/catalog.json`], { encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] }));
	} catch {
		// A catalog new on this branch has nothing to move past.
	}
	if (before) {
		const strip = (c: object) => JSON.stringify({ ...c, updated: undefined });
		if (strip(before) !== strip(catalog) && !(String(catalog.updated) > String(before.updated)))
			found.push(`the catalog changed but "updated" (${catalog.updated}) did not move past ${base}'s (${before.updated})`);
	}
}

if (found.length > 0) {
	for (const problem of found) console.error(`✗ ${problem}`);
	process.exit(1);
}
const count = Object.values(catalog.providers as Record<string, { models: unknown[] }>).reduce((n, p) => n + p.models.length, 0);
console.log(`✓ catalog.json: ${count} models across ${Object.keys(catalog.providers).length} providers, updated ${catalog.updated}`);
