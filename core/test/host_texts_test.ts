// Every refusal of the native module a person can read has its text in locales/ (docs/DESIGN.md "Language"): the UI
// finds it by its English text, so one worded differently here would show in English.
import { expect, test } from "bun:test";
import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import en from "../../locales/en.json";

const src = join(import.meta.dir, "../../ext/divergent-native/src");
const host = "../../../server/divergent-host/src";
/** The files whose errors reach Settings, a sheet or the pairing pages. The rest answer the agent, in English. */
const FILES = ["../../../server/divergent-server/src/secret.rs", "lib.rs", "login.rs", "pdf.rs", "keyfield.rs", "secrets.rs", ...["backup.rs", "home.rs", "photo.rs", "program.rs", "secrets.rs", "shell.rs", "ssh.rs", "webhook.rs"].map((f) => `${host}/${f}`), ...["space", "tunnel"].flatMap((d) => readdirSync(join(src, d)).filter((f) => f !== "tests.rs").map((f) => `${d}/${f}`))];

/** Not for people: messages to the helper or the model, HTTP's own, names, and a kit's faults named by field. */
const OTHER = [/^Bearer \*/, /^Bad [Rr]equest$/, /^Method Not Allowed$/, /^Not Found$/, /^Payload Too Large$/, /^Service Unavailable$/, /^Divergent /, /^Setup kit$/, /^A device$/, /^PRAGMA /, /^HTTP\//, /^(Tasks provider accounts|SSH hosts|MCP tokens|MCP servers)$/, /^The local shell is off\. The user/, /^Unknown server token/, /^Missing scopes$/, /^Name an address with its port/, /^No key storage$/, /^Not a private secret$/, /^\*\w* (must|holds?|is|isn't|can't)\b/, /^\*\*/, /^\*(model|name|url|tools|bot|every|time|time_zone|days|kind|schedule) /];

const shape = (text: string) => text.replace(/(?:%?\{[^}]*\})+/g, "*").replace(/\\"/g, '"');
const texts = (section: object): string[] => Object.values(section).flatMap((v) => (typeof v === "string" ? [shape(v)] : texts(v)));

test("each refusal in the native module has its text", () => {
	const known = new Set(texts(en.host));
	const missing: string[] = [];
	for (const file of FILES) {
		const code = readFileSync(join(src, file), "utf8").split("#[cfg(test)]")[0]!;
		for (const line of code.split("\n")) {
			if (/^\s*\/\/|log::|expect\(|panic!|assert/.test(line)) continue;
			for (const [, literal] of line.matchAll(/"((?:[^"\\]|\\.)*)"/g)) {
				const text = shape(literal!);
				if (!/^(\*|[A-Z])[^"]* [a-z]/.test(text) || known.has(text) || OTHER.some((o) => o.test(text))) continue;
				missing.push(`${file}: ${literal}`);
			}
		}
	}
	expect(missing).toEqual([]);
});
