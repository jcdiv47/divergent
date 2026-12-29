// Settings → While You're Away (trust.md "Away mode"): what bots may do without asking until a time, in the person's own
// words. Starting it authenticates, since it lets routines act; ending it doesn't.

import { signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { confirmedFor, request, SPACE, spaceView } from "../agent";
import { errorText } from "../errors";
import { dayAndTime } from "../format";
import { Button, gliding, Group, pointer, Segmented, TextArea, toastError } from "../ui";

const HOURS = { "3": 3, "8": 8, "24": 24, "72": 72, "168": 168 } as const;
type Length = keyof typeof HOURS;
const CAPS = { none: undefined, "1": 1, "5": 5, "20": 20 } as const;
type Cap = keyof typeof CAPS;

const now = () => {
	const away = spaceView()?.away;
	return away && away.until > Date.now() ? away : null;
};
/** Whether bots act under a mandate now. */
export const isAway = () => now() !== null;

export function AwayPage() {
	const text = signal("");
	const length = signal<Length>("8");
	const cap = signal<Cap>("none");
	const busy = signal(false);
	const run = async (work: () => Promise<unknown>) => {
		if (busy()) return;
		busy.set(true);
		try {
			await work();
		} catch (error) {
			toastError(t("away.failed"), errorText(error));
		} finally {
			busy.set(false);
		}
	};
	const start = () => run(() => confirmedFor(SPACE, "away", { text: text().trim(), until: Date.now() + HOURS[length()] * 3_600_000, capUsd: CAPS[cap()] ?? null }, t("away.reason")));
	const end = () => run(() => request("away-end"));
	const pad = `gap-3 ${pointer ? "p-3" : "p-4"}`;
	const label = `${pointer ? "text-[13px]" : "text-[15px]"} text-foreground`;
	return (
		<If
			when={now()}
			else={
				<Group note={t("away.note")}>
					<View class={pad}>
						<TextArea variant="field" label={t("away.what")} value={text()} onChange={text.set} placeholder={t("away.placeholder")} testID="away-text" />
						<Text class={label}>{t("away.length")}</Text>
						<Segmented label={t("away.length")} options={(Object.keys(HOURS) as Length[]).map((value) => ({ value, label: t(`away.for.${value}`) }))} value={length()} onChange={length.set} />
						<Text class={label}>{t("away.cap")}</Text>
						<Segmented label={t("away.cap")} options={(Object.keys(CAPS) as Cap[]).map((value) => ({ value, label: value === "none" ? t("away.noCap") : `$${value}` }))} value={cap()} onChange={cap.set} />
						<Button label={t("away.start")} variant="primary" size="sm" disabled={!text().trim()} loading={busy()} onPress={() => gliding(() => void start())} class="self-start" testID="away-start" />
					</View>
				</Group>
			}
		>
			<Group title={t("away.until", { time: dayAndTime(now()?.until ?? 0) })} note={t("away.activeNote")}>
				<View class={pad}>
					<Text class={`select-text ${label}`} testID="away-mandate">{now()?.text ?? ""}</Text>
					<If when={now()?.capUsd}>
						<Text class="text-[13px] text-muted-foreground">{t("away.capped", { amount: `$${now()?.capUsd ?? ""}` })}</Text>
					</If>
					<Button label={t("away.end")} variant="secondary" size="sm" loading={busy()} onPress={() => gliding(() => void end())} class="self-start" testID="away-end" />
				</View>
			</Group>
		</If>
	);
}
