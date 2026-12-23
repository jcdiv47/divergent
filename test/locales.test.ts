// Every language has every text, with the same parameters: nsh check only warns about one that lacks some.
import { expect, test } from "nsh/test";
import en from "../locales/en.json";
import zh from "../locales/zh.json";

type Texts = { [key: string]: string | Texts };

/** Each text's key and the parameters it takes, sorted. */
function shape(texts: Texts, prefix = ""): string[] {
	return Object.entries(texts)
		.flatMap(([key, value]) => {
			if (typeof value !== "string") return shape(value, `${prefix}${key}.`);
			if (value.trim() === "") return [`${prefix}${key} is empty`];
			return [`${prefix}${key} ${[...new Set(value.match(/%\{\w+\}/g) ?? [])].sort().join(" ")}`.trim()];
		})
		.sort();
}

test("Simplified Chinese has every text English has, with the same parameters", () => {
	expect(shape(zh)).toEqual(shape(en));
});
