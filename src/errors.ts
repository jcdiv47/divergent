// What went wrong, in the language the app shows. The agent's refusals arrive translated (said.ts). The native side's are
// in English, for its logs and the model: each is found here by its English text in locales/en.json (`host`) and shown in
// the app's language. A message that isn't one of them (the system's, another program's) shows as it is.

import { t, type TranslationKey } from "nsh/i18n";
import { host as texts } from "../locales/en.json";

const exact = new Map<string, string>();
const patterns: { key: string; pattern: RegExp; names: string[] }[] = [];

function read(section: object, prefix: string) {
	for (const [name, value] of Object.entries(section) as [string, string | object][]) {
		const key = `${prefix}.${name}`;
		if (typeof value !== "string") read(value, key);
		else if (!value.includes("%{")) exact.set(value, key);
		else {
			const names = [...value.matchAll(/%\{(\w+)\}/g)].map((m) => m[1]!);
			const pattern = value.split(/%\{\w+\}/).map((part) => part.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("([\\s\\S]+?)");
			patterns.push({ key, pattern: new RegExp(`^${pattern}$`), names });
		}
	}
}
read(texts, "host");
// The one that says most of its own comes first: "%{mac} can't be reached." would take many another's.
patterns.sort((a, b) => b.pattern.source.length - a.pattern.source.length);

const translate = t as (key: TranslationKey, values?: Record<string, string>) => string;

/** A message of the native side in the app's language. */
export function hostText(message: string): string {
	const key = exact.get(message);
	if (key !== undefined) return translate(key as TranslationKey);
	for (const { key, pattern, names } of patterns) {
		const found = pattern.exec(message);
		if (found) return translate(key as TranslationKey, Object.fromEntries(names.map((name, i) => [name, found[i + 1]!])));
	}
	return message;
}

/** What to show of something thrown. */
export function errorText(error: unknown): string {
	return hostText(error instanceof Error ? error.message : String((error as { message?: unknown } | null | undefined)?.message ?? error));
}
