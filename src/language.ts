// The app's language (docs/DESIGN.md "Language"): the device's own unless one is chosen in Settings → Appearance, kept on
// this device. The text itself is in locales/, one file per language. Beside it, the clock its times are written on.

import { locale, signal, Storage } from "nsh";
import { setLocale, t } from "nsh/i18n";

export type Language = "system" | "en" | "zh";

/** Each language by its own name, whatever language the app shows. */
export const LANGUAGES: { value: Exclude<Language, "system">; name: string }[] = [
	{ value: "en", name: "English" },
	{ value: "zh", name: "简体中文" },
];

const chosen = signal<Language>("system");
export const language = () => chosen();

function show(value: Language) {
	chosen.set(value);
	setLocale(value === "system" ? null : value);
}

export function chooseLanguage(value: Language) {
	show(value);
	void Storage.setItem("language", value);
}

void Storage.getItem("language").then((v) => {
	if (v === "system" || LANGUAGES.some((l) => l.value === v)) show(v as Language);
});

/** Which form of a counted text to show: its `.one` or its `.other` key. NSH has no `Intl.PluralRules`; English and
 * Chinese need no other forms. */
export const plural = (count: number) => (count === 1 ? "one" : "other");

/** The locale dates and numbers are written in: the device's region where it is of the language the text shows in, so
 * "Yesterday" never stands beside a date in another language. */
export function formatLocale(): string {
	const shown = t("locale");
	const device = locale();
	return device === shown || device.startsWith(`${shown}-`) ? device : shown;
}

/** The clock times are written on: the one usual where the dates are from, unless one is chosen. */
export type Hours = "system" | "12" | "24";

const chosenHours = signal<Hours>("system");
export const hours = () => chosenHours();

export function chooseHours(value: Hours) {
	chosenHours.set(value);
	void Storage.setItem("hours", value);
}

void Storage.getItem("hours").then((v) => {
	if (v === "system" || v === "12" || v === "24") chosenHours.set(v);
});
