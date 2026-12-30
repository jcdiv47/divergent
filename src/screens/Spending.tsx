// Settings → Spending (DESIGN.md "Spending"): what this month and today cost, and the person's own limits, which stop
// routines and never a message of theirs. What each model cost is on the Models page.

import { signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type Routine, request, spaceView } from "../agent";
import { errorText } from "../errors";
import { formatLocale } from "../language";
import { say } from "../said";
import { Button } from "nsh-ui";
import { gliding, Group, pointer, Row, Segmented, SettingSwitch, TextField, toastError } from "../ui";

export const dollars = (n: number) => (n > 0 && n < 0.01 ? "< $0.01" : `$${n.toLocaleString(formatLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
/** A limit someone chose: "$2", "$2.50". */
const limit = (n: number) => `$${n.toLocaleString(formatLocale(), { minimumFractionDigits: Number.isInteger(n) ? 0 : 2, maximumFractionDigits: 2 })}`;
/** What was typed as an amount, or null. */
export function amount(text: string): number | null {
	const n = Number(text.trim().replace(/^\$/, "").replace(",", "."));
	return text.trim() && Number.isFinite(n) && n > 0 && n <= 10_000 ? n : null;
}

const spending = () => spaceView()?.spending ?? null;
const attempt = (work: Promise<unknown>) => work.catch((error: unknown) => toastError(t("spending.failed"), errorText(error)));
const pad = () => `gap-3 p-4`;

/** An amount to type, with the button that takes it. */
function Amount(props: { label: string; button: string; from?: number; onSave: (usd: number) => Promise<unknown>; testID: string }) {
	const text = signal(props.from === undefined ? "" : String(props.from));
	const busy = signal(false);
	const save = async () => {
		const usd = amount(text());
		if (usd === null || busy()) return;
		busy.set(true);
		await props.onSave(usd);
		busy.set(false);
	};
	return (
		<View class="gap-2">
			<TextField label={props.label} value={text()} onChange={text.set} placeholder="$" autoCapitalize="none" testID={props.testID} />
			<Button size="sm" disabled={amount(text()) === null} loading={busy()} onPress={() => void save()} class="self-start" testID={`${props.testID}-save`}>{props.button}</Button>
		</View>
	);
}

const AMOUNTS = ["1", "2", "5"] as const;

function DailyLimit() {
	const other = signal(false);
	const daily = () => spending()?.dailyUsd ?? null;
	const reached = () => daily() !== null && (spending()?.today ?? 0) >= daily()!;
	const choice = () => (other() || !AMOUNTS.includes(String(daily()) as (typeof AMOUNTS)[number]) ? "other" : String(daily()));
	const save = (dailyUsd: number | null) => attempt(request("limits-save", { dailyUsd }));
	return (
		<Group title={t("spending.own")} note={t("spending.dailyNote")}>
			<Row
				first
				title={t("spending.daily")}
				detail={reached() ? t("spending.reached") : daily() === null ? t("common.off") : t("spending.dailyOn", { amount: limit(daily()!) })}
				icon={reached() ? "triangle-alert" : "gauge"}
				iconTone={reached() ? "warning" : undefined}
				action={<SettingSwitch hideLabel label={t("spending.daily")} checked={daily() !== null} onChange={(on) => { other.set(false); void save(on ? 2 : null); }} testID="daily-limit" />}
			/>
			<If when={daily() !== null}>
				<View class={`border-t border-border ${pad()}`}>
					<Segmented label={t("spending.daily")} options={[...AMOUNTS.map((value) => ({ value: value as string, label: `$${value}` })), { value: "other", label: t("spending.other") }]} value={choice()} onChange={(value) => { other.set(value === "other"); if (value !== "other") void save(Number(value)); }} />
					<If when={choice() === "other"}>
						<Amount label={t("spending.otherAmount")} button={t("common.save")} from={AMOUNTS.includes(String(daily()) as (typeof AMOUNTS)[number]) ? undefined : (daily() ?? undefined)} onSave={(usd) => save(usd)} testID="daily-other" />
					</If>
				</View>
			</If>
		</Group>
	);
}

const month = () => {
	const now = new Date();
	return `${now.getFullYear()}-${String(now.getMonth() + 1).padStart(2, "0")}`;
};

function RoutineLimit(props: { routine: Routine; first: boolean }) {
	const open = signal(false);
	const r = () => props.routine;
	const cap = () => r().capUsd ?? spending()?.routineUsd ?? 0;
	const used = () => (r().month?.key === month() ? r().month!.usd : 0);
	const paused = () => r().status === "paused" && r().month?.reached === true;
	const bot = () => ((spaceView()?.bots.length ?? 0) > 1 ? spaceView()?.bots.find((b) => b.id === r().botId)?.name : undefined);
	const save = async (capUsd: number) => {
		await attempt(request("routine", { id: r().id, op: "limit", capUsd }));
		gliding(() => open.set(false));
	};
	return (
		<View class={props.first ? "" : "border-t border-border"}>
			<Row
				first
				title={r().name}
				detail={[bot(), paused() ? t("spending.paused") : t("spending.used", { used: dollars(used()), amount: limit(cap()) })].filter(Boolean).join(" · ")}
				icon={paused() ? "circle-pause" : "alarm-clock"}
				iconTone={paused() ? "warning" : undefined}
				action={<Button variant={paused() ? "default" : "secondary"} size="sm" onPress={() => gliding(() => open.set(!open()))} testID={`limit-${r().id}`}>{t(paused() ? "spending.raise" : "spending.change")}</Button>}
			/>
			<If when={open()}>
				<View class={pad()}>
					<Amount label={t("spending.newLimit")} button={t(paused() ? "spending.raise" : "common.save")} onSave={save} testID={`limit-amount-${r().id}`} />
				</View>
			</If>
		</View>
	);
}

export function SpendingPage() {
	const costly = () =>
		(spaceView()?.routines ?? [])
			.filter((r) => r.status !== "done" && r.status !== "draft" && r.action.kind === "run")
			.sort((a, b) => Number(b.month?.reached === true && b.status === "paused") - Number(a.month?.reached === true && a.status === "paused") || say(a.name).localeCompare(say(b.name)));
	return (
		<>
			<Group note={t("spending.estimate")}>
				<View class={`${pad()} flex-row items-end justify-between`} testID="spending">
					<View class="gap-0.5">
						<Text class="text-[13px] text-muted-foreground">{t("spending.month")}</Text>
						<Text class="text-3xl font-semibold text-foreground">{dollars(spending()?.month ?? 0)}</Text>
					</View>
					<View class="items-end gap-0.5">
						<Text class="text-[13px] text-muted-foreground">{t("spending.today")}</Text>
						<Text class="text-lg text-foreground">{dollars(spending()?.today ?? 0)}</Text>
					</View>
				</View>
			</Group>
			<DailyLimit />
			<If when={costly().length > 0}>
				<Group title={t("spending.each")} note={t("spending.eachNote")}>
					<Each of={costly()} key={(r) => r.id}>{(r, i) => <RoutineLimit routine={r()} first={i() === 0} />}</Each>
				</Group>
			</If>
		</>
	);
}
