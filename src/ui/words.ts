// The words the library draws or says by itself, in the app's language: it has its own in English alone.

import { effect } from "nsh";
import { t } from "nsh/i18n";
import { type Label, setTranslator } from "nsh-ui";
import { formatLocale } from "../language";

const day = (n: number) => new Date(Date.UTC(2023, 0, 1 + n)).toLocaleDateString(formatLocale(), { weekday: "short", timeZone: "UTC" }); // 1 January 2023 was a Sunday.
const month = (n: number, length: "short" | "long") => new Date(Date.UTC(2023, n - 1, 1)).toLocaleDateString(formatLocale(), { month: length, timeZone: "UTC" });

/** A word by the library's key; null for one the app never shows, which stays the library's. */
function word(key: Label): string | null {
	const numbered = /^(weekday|month-short|month)-(\d+)$/.exec(key);
	if (numbered) return numbered[1] === "weekday" ? day(Number(numbered[2])) : month(Number(numbered[2]), numbered[1] === "month" ? "long" : "short");
	switch (key) {
		case "loading":
			return t("common.loading");
		case "close":
			return t("common.close");
		case "back":
			return t("common.back");
		case "cancel":
			return t("common.cancel");
		case "done":
			return t("common.done");
		case "remove":
			return t("common.remove");
		case "clear":
			return t("common.clearSearch");
		case "search":
			return t("place.search");
		case "pick-a-date":
			return t("control.chooseDate");
		case "previous-month":
			return t("control.previousMonth");
		case "next-month":
			return t("control.nextMonth");
		default:
			return null;
	}
}

// Asked again for every word once the language changes.
effect(() => {
	t("locale");
	formatLocale();
	setTranslator(word);
});
