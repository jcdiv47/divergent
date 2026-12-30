// The Thread's rows (docs/architecture/app.md "Cards", orchestration.md "Narration and answers"): your messages, one
// answer per run with its folded steps, the cards, and the live progress of a run that is going.

import { Agent } from "divergent-native";
import { Clipboard, computed, createMotion, effect, cleanup, fontScale, Image, type JSX, linkedSignal, openUrl, platform, Scroll, signal, Text, untracked, View, type ViewRef } from "nsh";
import type { TextViewRef } from "nsh/base";
import { isAvailable as desktopAvailable } from "nsh/desktop";
import { t } from "nsh/i18n";
import { spaceStatus, type Approval, appState, type Artifact, type Card, confirmed, currentBot, type Item, type Live, offers, request, spaceThere, spaceView, type Step, type Task, threadItems } from "../agent";
import { errorText } from "../errors";
import { clockAt, elapsed, shortDate } from "../format";
import { cite, messageParts, openCitation, spotlight, uncut } from "../citations";
import { plural } from "../language";
import { locate, plainText, selectionMarkdown } from "../markdown";
import { goToSettings, openArtifact, openRoom, push } from "../nav";
import { notificationAccess, turnOnNotifications } from "../notifications";
import { type Said, say, sky } from "../said";
import { Badge, type BadgeVariant, Button, Spinner, toast } from "nsh-ui";
import { Arrive, Disclosure, distance, haptics, Icon, IconButton, type IconName, type IconTone, Markdown, ObjectMenu, pointer, Pressable, toastError } from "../ui";
import { icons } from "../ui/icons";
import { ArtifactBody } from "./ArtifactView";
import { artifactIcon } from "./look";
import { PICTURE, pictureOf, wantPicture } from "../page-pictures";
import { SentFiles } from "./Attachments";
import { CitationChip } from "./Citation";
import { MessageTime } from "./MessageTime";

const continuous = { borderCurve: "continuous" } as const;

function iconFor(name: string): IconName {
	return (name in icons ? name : "wrench") as IconName;
}

function linkHandler(url: string) {
	if (url.startsWith("artifact:")) openArtifact(url.slice("artifact:".length).split("@")[0]!);
}

/** On iPhone and iPad the menu is Cite, Copy, Copy as Markdown (ext/divergent-native/src/selection_menu.rs). It is
 * asked for as an answer is laid out, so it is there for the first selection. */
async function orderMenu() {
	if (platform.os !== "ios") return;
	try {
		await Agent.orderSelectionMenu();
	} catch {
		// The menu keeps the system's order.
	}
}

/** One run of an answer's text. A selection in it can be cited or copied as Markdown, around the system's Copy: a held
 * finger brings the menu up on phones, a right click with a pointer. Text with no `entry` (a live answer) can only be
 * copied. */
function AnswerProse(props: { text: string; streaming?: boolean; entry?: number }) {
	let selected = { text: "", start: 0 };
	const selecting = signal(false);
	let area: ViewRef | undefined;
	let view: TextViewRef | undefined;
	const mark = computed(() => {
		const s = spotlight();
		return s && s.entry === props.entry ? locate(plainText(props.text), uncut(s.text)) : undefined;
	});
	effect(() => {
		const range = mark();
		if (range) untracked(() => view?.revealRange(range));
	});
	const done = () => area?.clearSelection();
	const copyMarkdown = async () => {
		const { text, start } = selected;
		if (!text) return;
		await Clipboard.writeText(selectionMarkdown(props.text, text, start));
		done();
	};
	const menu = () => {
		// With a pointer the menu also opens over text that isn't selected, where neither item means anything.
		if (pointer && !selecting()) return undefined;
		const entry = props.entry;
		return [
			...(entry === undefined ? [] : [{ label: t("citation.cite"), onSelect: () => { cite(entry, selected.text); done(); } }]),
			{ label: t("citation.copyMarkdown"), onSelect: () => void copyMarkdown() },
		];
	};
	return (
		<View
			ref={(r) => (area = r)}
			selectable
			selectionMenu={menu()}
			onSelectionChange={({ text, start }) => {
				selected = { text, start: start ?? 0 };
				selecting.set(text !== "");
			}}
			onLayout={() => void orderMenu()}
			testID="answer-text"
		>
			<Markdown ref={(r) => (view = r)} text={props.text} streaming={props.streaming} selectable mark={mark()} onLink={linkHandler} />
		</View>
	);
}

/** Answer text with live artifact embeds: `![Title](artifact:id)` on its own line draws the artifact's card. `entry` is
 * where the Thread keeps it, which makes it citable. */
export function AnswerText(props: { text: string; streaming?: boolean; entry?: number }) {
	const blocks = () => {
		const out: { kind: "text" | "embed"; value: string }[] = [];
		let buffer: string[] = [];
		for (const line of props.text.split("\n")) {
			const m = /^\s*!\[[^\]]*\]\(artifact:([\w-]+)(?:@\d+)?\)\s*$/.exec(line);
			if (m) {
				if (buffer.join("\n").trim()) out.push({ kind: "text", value: buffer.join("\n") });
				buffer = [];
				out.push({ kind: "embed", value: m[1]! });
			} else buffer.push(line);
		}
		if (buffer.join("\n").trim() || out.length === 0) out.push({ kind: "text", value: buffer.join("\n") });
		return out;
	};
	return (
		<View class="gap-2.5">
			<Each of={blocks()} key={(b) => `${b.kind}:${b.kind === "embed" ? b.value : ""}`}>
				{(block) => (block().kind === "embed" ? <ArtifactEmbed id={block().value} /> : <AnswerProse text={block().value} streaming={props.streaming} entry={props.entry} />)}
			</Each>
		</View>
	);
}

function ArtifactEmbed(props: { id: string }) {
	const artifact = () => appState()?.artifacts.find((a) => a.id === props.id);
	return (
		<If when={artifact()} else={<Text class="text-sm text-muted-foreground">{t("artifact.missing")}</Text>}>
			{(a) => (
				<If when={a().htmlRev !== undefined && !a().error && pictureOf(a()) !== null} else={<CardEmbed artifact={a()} />}>
					<PageEmbed artifact={a()} />
				</If>
			)}
		</If>
	);
}

/** An HTML page's card: a picture of its top over its title. A press anywhere opens the page. */
function PageEmbed(props: { artifact: Artifact }) {
	const a = () => props.artifact;
	effect(() => {
		const artifact = a();
		// Each new revision, and light or dark, is another picture.
		void wantPicture(artifact);
	});
	return (
		<Pressable label={t("artifact.open", { title: a().title })} hint={a().summary} onPress={() => openArtifact(a().id)} class="overflow-hidden rounded-(--panel-radius) border border-border bg-card" testID={`page-embed-${a().id}`}>
			{/* Its place is there from the start, so the Thread doesn't move when the picture comes. */}
			<View class="w-full overflow-hidden bg-background" style={{ aspectRatio: PICTURE.width / PICTURE.height }}>
				<If when={pictureOf(a())}>{(uri) => <Arrive from={0} class="size-full"><Image src={uri()} accessibilityElementsHidden class="size-full" style={{ objectFit: "cover" }} testID="page-picture" /></Arrive>}</If>
			</View>
			<View class="flex-row items-center gap-3 border-t border-border px-3.5 py-3">
				<Icon name={artifactIcon(a().icon)} size={20} tone="primary" />
				<View class="min-w-0 flex-1">
					<Text class="truncate text-sm font-semibold text-foreground">{a().title}</Text>
					<Text class="truncate text-xs text-muted-foreground">{a().summary || t("artifact.page")}</Text>
				</View>
				<Icon name="chevron-right" size={13} tone="faint" />
			</View>
		</Pressable>
	);
}

function CardEmbed(props: { artifact: Artifact }) {
	const a = () => props.artifact;
	return (
		<View class={`gap-2.5 rounded-(--panel-radius) p-3.5 bg-card`} style={continuous}>
			<Pressable label={t("artifact.open", { title: a().title })} onPress={() => openArtifact(a().id)} class="flex-row items-center gap-2">
				<Icon name={artifactIcon(a().icon)} size={16} tone="primary" />
				<Text class="shrink-0 text-sm font-semibold text-foreground">{a().title}</Text>
				<Text class="flex-1 truncate text-right text-xs text-muted-foreground">{a().summary}</Text>
				<Icon name="chevron-right" size={13} tone="faint" />
			</Pressable>
			<ArtifactBody artifact={a()} view="card" compact />
		</View>
	);
}

/** `onReply`: where there is a composer to reply in. The bubble offers it to a right click, and to screen readers as an
 * action; a finger swipes it. */
export function UserMessage(props: { item: Extract<Item, { kind: "user" }>; onReply?: () => void }) {
	const bubble = () => (
		<View class="max-w-full rounded-(--panel-radius) bg-bubble px-3.5 py-2" style={continuous}>
			<Text
				class={`${pointer ? "text-sm leading-[1.45]" : "text-base leading-[1.4]"} text-bubble-foreground`}
				accessibilityActions={!pointer && props.onReply ? [{ name: "reply", label: t("room.reply") }] : undefined}
				onAccessibilityAction={({ actionName }) => actionName === "reply" && props.onReply?.()}
			>
				{/* A sent message never changes, so its parts are drawn once. */}
				{messageParts(props.item.text, props.item.citations?.length ?? 0).map((part) => {
					if (typeof part === "string") return part;
					const citation = props.item.citations![part]!;
					return <CitationChip citation={citation} tone="bubble" onPress={() => openCitation.set({ citation })} testID="sent-citation" />;
				})}
			</Text>
		</View>
	);
	return (
		<View class={`items-end gap-1.5 ${pointer ? "pl-[22%]" : "pl-12"}`}>
			<If when={props.item.attachments}>{(files) => <SentFiles files={files()} />}</If>
			<If when={props.item.text}>
				<If when={pointer && props.onReply} else={bubble()}>
					<ObjectMenu class="max-w-full" actions={[{ id: "reply", label: t("room.reply"), icon: "reply", onSelect: () => props.onReply?.() }]}>{bubble()}</ObjectMenu>
				</If>
			</If>
			<MessageTime at={props.item.at} class="px-1" testID={`sent-${props.item.id}`} />
		</View>
	);
}

/** `brief` leaves out what the model thought: in the live trace the thinking box shows it. */
function StepRow(props: { step: Step; brief?: boolean }) {
	const tone = () => (props.step.status === "error" ? "destructive" : props.step.status === "declined" ? "muted" : "muted");
	return (
		<View class="flex-row items-start gap-2 py-1">
			<View class="mt-0.5 w-4 items-center">
				<If when={props.step.status === "running"} else={<Icon name={props.step.kind === "thinking" ? "sparkles" : props.step.kind === "note" ? "message-square" : props.step.status === "error" ? "circle-alert" : props.step.status === "declined" ? "octagon-x" : iconFor(props.step.icon)} size={14} tone={tone()} />}>
					<Spinner class="size-3.5 text-muted-foreground" />
				</If>
			</View>
			<View class="flex-1 gap-0.5">
				<Text class={`text-[13px] ${props.step.kind === "note" ? "text-muted-foreground italic" : "text-foreground"}`}>
					{say(props.step.label)}
					{props.step.count && props.step.count > 1 ? ` ×${props.step.count}` : ""}
					{props.step.status === "declined" ? ` · ${t("steps.stepDeclined")}` : props.step.status === "error" ? ` · ${t("steps.stepFailed")}` : ""}
				</Text>
				<If when={!props.brief && props.step.detail && props.step.kind === "thinking"}>
					<Text class="text-xs leading-snug text-muted-foreground line-clamp-8">{props.step.detail}</Text>
				</If>
				<If when={props.step.detail && props.step.kind === "tool"}>
					<Text class="text-xs leading-snug text-destructive line-clamp-3">{props.step.detail}</Text>
				</If>
			</View>
		</View>
	);
}

function stepSummary(steps: Step[]): string {
	const count = steps.filter((s) => s.kind === "tool").reduce((n, s) => n + (s.count ?? 1), 0);
	const failed = steps.filter((s) => s.status === "error").length;
	const declined = steps.filter((s) => s.status === "declined").length;
	const thinking = steps.some((s) => s.kind === "thinking");
	const parts = [count > 0 ? t(`steps.count.${plural(count)}`, { count }) : thinking ? t("steps.thought") : t(`steps.count.${plural(steps.length)}`, { count: steps.length })];
	if (failed) parts.push(t("steps.failed", { count: failed }));
	if (declined) parts.push(t("steps.declined", { count: declined }));
	return parts.join(" · ");
}

/** Answer steps open one at a time. */
const openSteps = signal<string | null>(null);

/** The height the latest run's trace had (its header, steps and thinking box). The answer that takes its place is at
 * least as tall, while it streams and once it has landed, so its first short line doesn't let the Thread fall back. Another Thread starts without one. */
export const heldHeight = linkedSignal<number | undefined>(() => {
	currentBot();
	return undefined;
});

/** `hold`: the least height of its steps and text together. `onReply`: where there is a composer to reply in. */
export function Answer(props: { item: Extract<Item, { kind: "answer" }>; hold?: number; onReply?: () => void }) {
	const copied = signal(false);
	const copy = async () => {
		await Clipboard.writeText(props.item.text);
		copied.set(true);
		setTimeout(() => copied.set(false), 1500);
	};
	return (
		<View class="gap-2 pr-4">
			<If when={props.item.preamble}>
				<AnswerText text={props.item.preamble!} entry={props.item.preambleEntry} />
			</If>
			<If when={props.item.steps.length > 0 || props.item.text}>
				<View class="gap-2" style={{ minHeight: props.hold }}>
					<If when={props.item.steps.length > 0}>
						<Disclosure title={stepSummary(props.item.steps)} icon="list-checks" open={openSteps() === props.item.id} onOpenChange={(open) => openSteps.set(open ? props.item.id : null)}>
							<View class="ml-1 border-l border-border pl-3">
								<Each of={props.item.steps} key={(s) => s.id}>
									{(step) => <StepRow step={step()} />}
								</Each>
							</View>
						</Disclosure>
					</If>
					<If when={props.item.text}>
						<AnswerText text={props.item.text} entry={props.item.entry} />
						<View class="-ml-1.5 flex-row items-center gap-0.5">
							<IconButton icon={copied() ? "check" : "copy"} label={copied() ? t("thread.copied") : t("thread.copy")} size="sm" tone="muted" onPress={() => void copy()} />
							<If when={props.onReply}>
								<IconButton icon="reply" label={t("room.reply")} size="sm" tone="muted" onPress={() => props.onReply?.()} testID={`reply-${props.item.id}`} />
							</If>
							{/* In the buttons' row, whose room is kept while the answer streams: it lands without moving the Thread. */}
							<MessageTime at={props.item.at} class="ml-1 shrink" testID={`sent-${props.item.id}`} />
						</View>
					</If>
				</View>
			</If>
			<If when={!props.item.text && props.item.preamble}>
				<MessageTime at={props.item.at} testID={`sent-${props.item.id}`} />
			</If>
		</View>
	);
}

// ---- cards -----------------------------------------------------------------

function CardFrame(props: { children: JSX.Element; tone?: "warning" | "default"; testID?: string }) {
	return (
		<View
			testID={props.testID}
			class={`gap-2.5 rounded-(--panel-radius) p-3.5 ${props.tone === "warning" ? "bg-warning-surface" : "bg-card"}`}
			style={continuous}
		>
			{props.children}
		</View>
	);
}

function CardHeader(props: { icon: IconName; title: string; trailing?: JSX.Element; tone?: Extract<IconTone, "primary" | "success" | "warning" | "destructive" | "muted"> }) {
	return (
		<View class="flex-row items-center gap-2">
			<Icon name={props.icon} size={16} tone={props.tone ?? "primary"} />
			<Text role="header" class="flex-1 text-[13px] font-semibold text-foreground">{props.title}</Text>
			{props.trailing}
		</View>
	);
}

const WEATHER_ICONS: [number[], IconName][] = [
	[[0, 1], "sun"],
	[[2], "cloud-sun"],
	[[3], "cloud"],
	[[45, 48], "cloud-fog"],
	[[51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82], "cloud-rain"],
	[[71, 73, 75, 77, 85, 86], "cloud-snow"],
	[[95, 96, 99], "cloud-lightning"],
];
function weatherIcon(code: number): IconName {
	return WEATHER_ICONS.find(([codes]) => codes.includes(code))?.[1] ?? "cloud";
}

/** The weather now in words: the sky, what it feels like, the wind. */
function weatherNow(now: NonNullable<Extract<Card, { type: "weather" }>["current"]>): string {
	return [sky(now.code, now.label), now.feels !== undefined ? t("weather.feelsLike", { temp: now.feels }) : null, now.wind !== undefined ? t("weather.wind", { speed: now.wind }) : null].filter(Boolean).join(" · ");
}

const MUSIC = ["play", "pause", "resume", "next", "previous"] as const;

/** Something that was done with the music: a record, with nothing to press (DESIGN.md "Music in the Thread"). */
function MusicCard(props: { card: Extract<Card, { type: "music" }> }) {
	const action = () => MUSIC.find((one) => one === props.card.action) ?? "play";
	return (
		<CardFrame testID="music-card">
			<CardHeader icon="volume-2" title={t(`music.${action()}`)} />
			<If when={props.card.title}>
				<Text class="select-text text-[15px] text-foreground">{props.card.title}</Text>
			</If>
			<Text class="select-text text-[13px] text-muted-foreground">{[props.card.artist, props.card.device].filter(Boolean).join(" · ")}</Text>
		</CardFrame>
	);
}

/** A search of a device's photos: they show on that device alone, on a page of its own. */
function PhotosCard(props: { card: Extract<Card, { type: "photos" }> }) {
	const here = () => spaceStatus().deviceId === props.card.deviceId;
	return (
		<CardFrame testID="photos-card">
			<CardHeader icon="image" title={t(`photos.card.${plural(props.card.count)}`, { count: props.card.count })} />
			<Text class="text-[13px] text-muted-foreground">{`“${props.card.ask.query}”`}</Text>
			<If when={here()} else={<Text class="text-[13px] text-muted-foreground">{t("photos.card.there", { device: props.card.device })}</Text>}>
				<Button variant="secondary" size="sm" onPress={() => push({ name: "photo-search", ask: props.card.ask })} class="self-start" testID="photos-show">{t("photos.card.show")}</Button>
			</If>
		</CardFrame>
	);
}

function WeatherCard(props: { card: Extract<Card, { type: "weather" }> }) {
	const coldest = () => Math.min(...props.card.days.map((d) => d.min));
	const warmest = () => Math.max(...props.card.days.map((d) => d.max));
	const failed = signal(false);
	const open = async () => {
		try {
			await openUrl(props.card.sourceUrl);
		} catch {
			failed.set(true);
		}
	};
	return (
		<CardFrame testID="weather-card">
			<View class="flex-row items-start gap-3">
				<View class="flex-1 gap-0.5">
					<Text class="text-[15px] font-semibold text-foreground">{say(props.card.place)}</Text>
					<Text class="text-xs text-muted-foreground">{props.card.localTime ? t("weather.localTime", { time: clockAt(props.card.localTime.slice(11, 16)) }) : ""}</Text>
				</View>
				<If when={props.card.current}>
					<View class="flex-row items-center gap-2">
						<Icon name={weatherIcon(props.card.current!.code)} size={28} tone="primary" />
						<Text class="text-3xl font-light tabular-nums text-foreground">{`${props.card.current!.temp}°`}</Text>
					</View>
				</If>
			</View>
			<If when={props.card.current}>
				<Text class="text-sm text-muted-foreground">{weatherNow(props.card.current!)}</Text>
			</If>
			<View>
				<Each of={props.card.days}>
					{(day) => {
						const words = () => [sky(day().code, day().label), day().rain !== undefined && day().rain! > 0 ? `${day().rain}%` : null].filter(Boolean).join(" · ");
						const name = () => (day().date === props.card.localTime?.slice(0, 10) ? t("weather.today") : shortDate(day().date));
						return (
							<View class="flex-row items-center gap-3 border-t border-border py-2" accessibilityLabel={`${name()}, ${words()}, ${day().min}° – ${day().max}°`}>
								<Icon name={weatherIcon(day().code)} size={18} tone="muted" />
								<View class="min-w-0 flex-1">
									<Text class="text-[13px] text-foreground">{name()}</Text>
									<Text class="text-xs text-muted-foreground line-clamp-1">{words()}</Text>
								</View>
								<Text class="w-8 text-right text-[13px] tabular-nums text-muted-foreground">{`${day().min}°`}</Text>
								<TemperatureRange low={day().min} high={day().max} from={coldest()} to={warmest()} />
								<Text class="w-7 text-right text-[13px] font-medium tabular-nums text-foreground">{`${day().max}°`}</Text>
							</View>
						);
					}}
				</Each>
			</View>
			<Pressable role="link" label={t("weather.source", { source: props.card.source })} onPress={() => void open()} class={`-my-1 flex-row items-center gap-1 self-start ${pointer ? "min-h-6" : "min-h-9"} cursor-pointer`}>
				<Text class="text-xs text-muted-foreground underline">{props.card.source}</Text>
				<Icon name="arrow-up-right" size={11} tone="muted" />
			</Pressable>
			<If when={failed()}>
				<Text class="select-text text-xs text-muted-foreground">{props.card.sourceUrl}</Text>
			</If>
		</CardFrame>
	);
}

/** Where a day's temperatures sit in the span of all the days shown, so warm and cold days compare at a glance. */
function TemperatureRange(props: { low: number; high: number; from: number; to: number }) {
	const span = () => Math.max(1, props.to - props.from);
	return (
		<View accessibilityElementsHidden class={`h-1 ${pointer ? "w-32" : "w-16"} rounded-full bg-fill`}>
			<View class="absolute top-0 bottom-0 rounded-full bg-primary" style={{ left: `${((props.low - props.from) / span()) * 100}%`, right: `${((props.to - props.high) / span()) * 100}%`, minWidth: 4 }} />
		</View>
	);
}

/** How a task stands, in the colors of its state: amber waits on you, green is done, red failed. */
export const TASK_TONE = {
	queued: "secondary",
	running: "info",
	needs_decision: "warning",
	blocked: "warning",
	done: "success",
	failed: "destructive",
	stopped: "secondary",
} as const satisfies Record<Task["status"], BadgeVariant>;

function TaskCard(props: { taskId: string }) {
	const task = () => appState()?.tasks.find((task) => task.id === props.taskId);
	const now = signal(Date.now());
	effect(() => {
		if (!task() || !["queued", "running"].includes(task()!.status)) return;
		const id = setInterval(() => now.set(Date.now()), 1000);
		cleanup(() => clearInterval(id));
	});
	return (
		<If when={task()}>
			{(task) => (
				<Pressable label={t("task.label", { title: task().title, status: t(`task.status.${task().status}`) })} onPress={() => push({ name: "task", id: task().id })}>
					<CardFrame testID="task-card">
						<CardHeader
							icon={task().status === "done" ? "circle-check" : task().status === "failed" ? "circle-alert" : task().status === "needs_decision" ? "circle-help" : "send"}
							tone={task().status === "done" ? "success" : task().status === "failed" ? "destructive" : task().status === "needs_decision" || task().status === "blocked" ? "warning" : "primary"}
							title={task().title}
							trailing={<Badge variant={TASK_TONE[task().status]}>{t(`task.status.${task().status}`)}</Badge>}
						/>
						<If when={["queued", "running"].includes(task().status)}>
							<View class="flex-row items-center gap-2">
								<Spinner class="size-3.5 text-muted-foreground" />
								<Text class="text-xs text-muted-foreground">{t("task.working", { elapsed: elapsed(now() - task().createdAt) })}</Text>
							</View>
						</If>
						<If when={task().reports.length > 0}>
							<Text class="text-[13px] leading-snug text-muted-foreground line-clamp-3">{task().reports[task().reports.length - 1]!.summary}</Text>
						</If>
					</CardFrame>
				</Pressable>
			)}
		</If>
	);
}

function ApprovalCard(props: { approvalId: string }) {
	const pending = () => appState()?.approvals.find((a) => a.id === props.approvalId);
	const answered = () => appState()?.answeredApprovals[props.approvalId];
	return (
		<If when={pending()} else={<If when={answered()}>{(a) => <CardFrame><CardHeader icon={a().allowed ? "circle-check" : "octagon-x"} title={say(a().title)} tone={a().allowed ? "success" : "muted"} trailing={<Badge variant={a().allowed ? "success" : "secondary"}>{a().allowed ? t("approval.allowed") : t("approval.denied")}</Badge>} /></CardFrame>}</If>}>
			{(a) => (
				<CardFrame tone="warning">
					<CardHeader icon={a().admin ? "shield-check" : "hand"} title={say(a().title)} tone="warning" trailing={<Badge variant="warning">{t("approval.waiting")}</Badge>} />
				</CardFrame>
			)}
		</If>
	);
}

/** On phones the two answers share the card's width, each under a thumb. */
const half = pointer ? "min-w-20" : "min-w-[40%] flex-1";

export function ApprovalBody(props: { approval: Approval }) {
	const busy = signal<"allow" | "deny" | "always" | null>(null);
	const answer = async (allow: boolean, always = false) => {
		busy.set(allow ? (always ? "always" : "allow") : "deny");
		haptics.impact(allow ? "medium" : "light");
		try {
			if (allow) {
				// The key names the exact call; the space checks it against the signature.
				const sent = await confirmed("approval", { id: props.approval.id, key: props.approval.key, allow: true, always }, props.approval.admin ? t("approval.reasonConfirm", { title: say(props.approval.title) }) : t("approval.reasonAllow", { title: say(props.approval.title) }));
				if (!sent) busy.set(null);
			} else await request("approval", { id: props.approval.id, allow: false });
		} catch (error) {
			busy.set(null);
			toastError(t("approval.gone"), errorText(error));
		}
	};
	return (
		<Arrive from={distance.item}>
			<CardFrame tone="warning" testID="approval-card">
				<CardHeader icon={props.approval.admin ? "shield-check" : "hand"} title={props.approval.admin ? t("approval.confirmTitle") : t("approval.needed")} tone="warning" />
				<Text class="text-[15px] font-semibold text-foreground">{say(props.approval.title)}</Text>
				<If when={say(props.approval.detail)}>
					{/* The exact action, all of it: a long one scrolls in place, so Allow and Deny stay on screen. */}
					<Scroll class="max-h-44 rounded-(--radius-lg) bg-fill" contentClass="px-3 py-2.5" style={continuous}>
						<Text class={`select-text font-mono ${pointer ? "text-xs" : "text-[13px]"} leading-relaxed text-foreground`}>{say(props.approval.detail)}</Text>
					</Scroll>
				</If>
				{/* Answering needs the space: pressed without it, it says so. */}
				<View class={`flex-row flex-wrap gap-2 ${spaceThere() ? "" : "opacity-50"}`} testID="approval-answers">
					<Button variant="secondary" class={half} loading={busy() === "deny"} disabled={busy() !== null && busy() !== "deny"} onPress={() => void answer(false)} testID="approval-deny">{t("approval.deny")}</Button>
					<Button class={half} loading={busy() === "allow"} disabled={busy() !== null && busy() !== "allow"} onPress={() => void answer(true)} testID="approval-allow">{props.approval.admin ? t("approval.confirm") : t("policy.allow")}</Button>
					<If when={props.approval.canAlways}>
						<Button variant="ghost" size={pointer ? "md" : "sm"} class={pointer ? "" : "w-full"} loading={busy() === "always"} disabled={busy() !== null} onPress={() => void answer(true, true)}>{t("approval.always", { tool: props.approval.tool })}</Button>
					</If>
				</View>
			</CardFrame>
		</Arrive>
	);
}

function DecisionCard(props: { decisionId: string }) {
	const pending = () => appState()?.decisions.find((d) => d.id === props.decisionId);
	const answered = () => appState()?.answeredDecisions[props.decisionId];
	const chosen = signal<string | null>(null);
	const choose = async (option: string) => {
		chosen.set(option);
		try {
			await request("decision", { id: props.decisionId, option });
		} catch (error) {
			chosen.set(null);
			toastError(t("decision.closed"), errorText(error));
		}
	};
	const data = () => pending() ?? answered();
	return (
		<If when={data()}>
			{(d) => (
				<CardFrame testID="decision-card">
					<CardHeader icon="circle-help" title={d().question} />
					<View class="gap-1.5">
						<Each of={d().options} key={(o) => o.id}>
							{(option) => {
								const isChosen = () => chosen() === option().id || answered()?.chosen === option().id;
								return (
									<Button variant={isChosen() ? "default" : pending() && pending()!.default === option().id ? "outline" : "secondary"} disabled={!pending() || (chosen() !== null && !isChosen())} onPress={() => void choose(option().id)} class="self-stretch"><If when={isChosen()}><Icon name="check" tone="onPrimary" /></If>{option().label}</Button>
								);
							}}
						</Each>
					</View>
					<If when={!pending() && !answered()?.chosen}>
						<Text class="text-xs text-muted-foreground">{t("decision.expired")}</Text>
					</If>
				</CardFrame>
			)}
		</If>
	);
}

/** A rule the bot suggests for its Persona (memory.md "Curation"): Add saves it after device authentication; Dismiss drops it. */
function SuggestedRuleCard(props: { card: Extract<Card, { type: "persona-suggested" }> }) {
	const status = () => appState()?.proposals?.[props.card.proposalId];
	const busy = signal<"add" | "dismiss" | null>(null);
	const answer = async (accept: boolean) => {
		busy.set(accept ? "add" : "dismiss");
		try {
			if (accept) {
				const sent = await confirmed("proposal", { id: props.card.proposalId, accept: true }, t("suggestion.reason"));
				if (!sent) busy.set(null);
			} else await request("proposal", { id: props.card.proposalId, accept: false });
		} catch (error) {
			busy.set(null);
			toastError(t("suggestion.answered"), errorText(error));
		}
	};
	return (
		<CardFrame testID="persona-suggested-card">
			<CardHeader
				icon="user-round"
				title={t("suggestion.suggested")}
				trailing={<If when={status() !== undefined && status() !== "open"}><Badge variant="secondary">{t("suggestion.answeredBadge")}</Badge></If>}
			/>
			<Text class="select-text text-[15px] text-foreground">{props.card.text}</Text>
			<If when={status() === "open"}>
				<View class="flex-row gap-2">
					<Button variant="secondary" size="sm" loading={busy() === "dismiss"} disabled={busy() !== null && busy() !== "dismiss"} onPress={() => void answer(false)}>{t("suggestion.dismiss")}</Button>
					<Button size="sm" loading={busy() === "add"} disabled={busy() !== null && busy() !== "add"} onPress={() => void answer(true)} testID="suggestion-add">{t("common.add")}</Button>
				</View>
			</If>
		</CardFrame>
	);
}

function RoutineCreatedCard(props: { card: Extract<Card, { type: "routine-created" }> }) {
	const routine = () => appState()?.routines.find((r) => r.id === props.card.routineId);
	/** One for a single time is gone once it ran: what it posted tells it from one that was removed. */
	const ran = computed(() => routine() === undefined && threadItems().some((item) => item.kind === "card" && (item.card.type === "reminder" || item.card.type === "routine-result") && item.card.routineId === props.card.routineId));
	/** What it reads of the devices that none shares ahead of time: it does without while they are away. */
	const unshared = () => (props.card.needs ?? []).filter((kind) => !Object.values(spaceView()?.sharing ?? {}).some((kinds) => kinds.includes(kind)));
	/** A reminder of this device's that can't reach you. */
	const silent = () => routine()?.action.kind === "notify" && routine()?.status === "enabled" && (notificationAccess() === "default" || notificationAccess() === "denied");
	return (
		<CardFrame testID="routine-card">
			<CardHeader icon="alarm-clock" title={props.card.name} trailing={<Badge variant="secondary">{routine()?.status === "paused" ? t("routine.paused") : props.card.draft && routine()?.status === "draft" ? t("routine.draft") : routine() ? (routine()!.trigger.kind === "event" ? t("routine.listening") : t("routine.scheduled")) : ran() ? t("routine.done") : t("routine.removed")}</Badge>} />
			{/* Once it ran, when it was due is past: the row has the time it came, as every row does. */}
			<If when={!ran()}>
				<Text class="text-[13px] text-muted-foreground" testID="routine-schedule">{say(props.card.schedule)}</Text>
			</If>
			<If when={silent()}>
				<View class="flex-row items-center gap-3" testID="notifications-offer">
					<Text class="flex-1 text-[13px] leading-snug text-warning-ink">{t("notifications.offer")}</Text>
					<Button variant="outline" size="sm" onPress={() => void turnOnNotifications()} testID="offer-turn-on">{t("settings.notifications.turnOn")}</Button>
				</View>
			</If>
			<If when={routine() && unshared().length > 0}>
				<View class="flex-row items-center gap-3" testID="share-offer">
					<Text class="flex-1 text-[13px] leading-snug text-muted-foreground">{t("routine.needs", { what: unshared().map((kind) => t(`settings.share.${kind}.what`)).join(t("list.separator")) })}</Text>
					<Button variant="outline" size="sm" onPress={() => goToSettings("tools")} testID="offer-share">{t("routine.share")}</Button>
				</View>
			</If>
			<If when={routine() && routine()!.status !== "done"}>
				<View class="flex-row gap-2">
					<If when={routine()!.status === "draft"}>
						<Button size="sm" onPress={() => void request("routine", { id: props.card.routineId, op: "enable" })}>{t("routine.enable")}</Button>
					</If>
					<Button variant="secondary" size="sm" onPress={() => void request("routine", { id: props.card.routineId, op: "delete" })}>{props.card.draft ? t("routine.discard") : t("common.undo")}</Button>
				</View>
			</If>
		</CardFrame>
	);
}

/** One side of a handoff between two of the user's bots, collapsed: "Asked Homelab" or "Reply from Homelab". It opens
 * to plain text, read-only, with no links or actions (DESIGN.md "Switching bots and reading handoffs"). */
function HandoffCard(props: { handoffId: string; direction: "asked" | "reply" }) {
	const handoff = () => spaceView()?.handoffs[props.handoffId];
	const title = () => {
		const h = handoff();
		if (h === undefined) return props.direction === "asked" ? t("handoff.askedOther") : t("handoff.replyOther");
		if (props.direction === "asked") return t("handoff.asked", { bot: say(h.toName) });
		return h.status === "unanswered" ? t("handoff.noReply", { bot: say(h.toName) }) : t("handoff.reply", { bot: say(h.toName) });
	};
	const body = () => (props.direction === "asked" ? handoff()?.request : handoff()?.answer) ?? "";
	return <HandoffText title={title()} text={body()} icon={props.direction === "asked" ? "arrow-up-right" : "bot"} />;
}

/** A request another bot handed to this one, as it arrived. */
export function HandoffRow(props: { item: Extract<Item, { kind: "handoff" }> }) {
	return <HandoffText title={props.item.roomId ? t("handoff.inRoom", { room: say(props.item.fromName) }) : t("handoff.request", { bot: say(props.item.fromName) })} text={props.item.text} icon={props.item.roomId ? "users" : "bot"} onOpenRoom={props.item.roomId && spaceView()?.rooms.some((r) => r.id === props.item.roomId) ? () => openRoom(props.item.roomId!) : undefined} />;
}

function HandoffText(props: { title: string; text: string; icon: IconName; onOpenRoom?: () => void }) {
	return (
		<View class="px-1">
			<Disclosure title={props.title} icon={props.icon}>
				<Text class={`select-text ${pointer ? "text-sm" : "text-sm"} leading-relaxed text-muted-foreground`}>
					{props.text || t("handoff.nothing")}
				</Text>
				<If when={props.onOpenRoom}>
					<Button variant="secondary" size="sm" onPress={() => props.onOpenRoom?.()} class="mt-2 self-start">{t("handoff.openRoom")}</Button>
				</If>
			</Disclosure>
		</View>
	);
}

/** `still` for a card that was in the Thread already: only one that comes while you watch rises in. */
export function CardRow(props: { item: Extract<Item, { kind: "card" }>; still?: boolean }) {
	const card = () => props.item.card;
	return (
		<Arrive still={props.still}>
			{(() => {
				const c = card();
				switch (c.type) {
					case "weather":
						return <WeatherCard card={c} />;
					case "music":
						return <MusicCard card={c} />;
					case "photos":
						return <PhotosCard card={c} />;
					case "task":
						return <TaskCard taskId={c.taskId} />;
					case "approval":
						return <ApprovalCard approvalId={c.approvalId} />;
					case "decision":
						return <DecisionCard decisionId={c.decisionId} />;
					case "routine-created":
						return <RoutineCreatedCard card={c} />;
					case "persona-suggested":
						return <SuggestedRuleCard card={c} />;
					case "reminder":
						return (
							<CardFrame testID="reminder-card">
								<CardHeader icon="bell-ring" title={t("card.reminder")} />
								<Text class="text-[15px] text-foreground">{c.text}</Text>
							</CardFrame>
						);
					case "routine-result":
						return (
							<CardFrame>
								<CardHeader icon="repeat" title={c.name} />
								<AnswerText text={c.text} />
							</CardFrame>
						);
					case "memory":
						return (
							<View class="flex-row items-center gap-2 px-1">
								<Icon name={c.kind === "persona" ? "user-round" : "brain"} size={13} tone="muted" />
								<Text class="flex-1 text-xs text-muted-foreground line-clamp-2">{t(`card.memory.${c.kind}`, { text: c.text })}</Text>
							</View>
						);
					case "vault-conflict":
						return (
							<CardFrame>
								<CardHeader icon="triangle-alert" title={t("card.conflict.title")} tone="warning" />
								<Text class="text-[13px] text-muted-foreground">{t("card.conflict.detail", { path: c.path, copy: c.copy })}</Text>
							</CardFrame>
						);
					case "kit-applied":
						return (
							<CardFrame testID="kit-applied-card">
								<CardHeader icon="package" title={t("card.kit.title", { kit: say(c.name) })} />
								<Each of={c.set}>{(line) => <Text class="text-[13px] text-foreground">{say(line())}</Text>}</Each>
								<If when={c.waiting.length > 0}>
									<Text class="pt-1 text-xs font-medium text-muted-foreground">{t("card.kit.waiting")}</Text>
									<Each of={c.waiting}>{(line) => <Text class="text-[13px] text-muted-foreground">{say(line())}</Text>}</Each>
								</If>
							</CardFrame>
						);
					case "handoff":
						return <HandoffCard handoffId={c.handoffId} direction={c.direction} />;
					case "notice":
						return (
							<CardFrame tone={c.tone === "warning" ? "warning" : "default"}>
								<CardHeader icon={c.tone === "warning" ? "triangle-alert" : c.tone === "danger" ? "circle-alert" : "info"} tone={c.tone === "warning" ? "warning" : c.tone === "danger" ? "destructive" : "primary"} title={say(c.title)} />
								<Text class="text-[13px] text-muted-foreground">{say(c.text)}</Text>
							</CardFrame>
						);
					default:
						return null;
				}
			})()}
		</Arrive>
	);
}

// ---- live progress ----------------------------------------------------------

/** The breathing dot that leads what a run is doing. */
function BreathingDot() {
	const motion = createMotion({ enter: { keyframes: { opacity: [0.35, 1, 0.35] }, duration: 1600, easing: "easeInOut", iterations: Infinity } });
	return <View style={motion.style} class="size-2 rounded-full bg-primary" />;
}

/** The thinking box's height: three lines of its text (12pt at 1.375) at the user's text size, and its padding. It never
 * depends on the text, so the Thread stays still while the model thinks. */
const thinkingHeight = () => Math.ceil(3 * 12 * 1.375 * fontScale()) + 16;

/** What the model is thinking now, in a box of one height: its newest lines at the bottom, the older ones moving up and
 * fading out at the top. */
function Thinking(props: { text: string }) {
	const height = signal(0);
	const overflows = () => height() > thinkingHeight();
	return (
		<View class="overflow-hidden rounded-(--radius-lg) bg-card px-3" style={continuous} testID="live-thinking">
			<View class="justify-end overflow-hidden" style={{ height: thinkingHeight(), maskImage: overflows() ? "linear-gradient(to bottom, rgb(0 0 0 / 0) 0px, rgb(0 0 0 / 1) 24px)" : undefined }}>
				<View class="shrink-0 py-2" onLayout={({ bounds }) => height.set(bounds.size.height)}>
					<Text class="text-xs leading-snug text-muted-foreground">{props.text}</Text>
				</View>
			</View>
		</View>
	);
}

export function LiveProgress(props: { live: Live }) {
	const now = signal(Date.now());
	const id = setInterval(() => now.set(Date.now()), 1000);
	cleanup(() => clearInterval(id));
	const showAll = signal(false);
	/** Opened, the trace can be taller than the screen: that much room under a short answer would be a hole. */
	const measure = (height: number) => {
		if (!untracked(showAll)) heldHeight.set(height);
	};
	const steps = () => props.live.steps;
	const visibleSteps = () => (showAll() ? steps() : steps().slice(-3));
	return (
		<View class="gap-2 pr-4" testID="live-progress">
			<If when={props.live.preamble}>
				<AnswerText text={props.live.preamble!} />
			</If>
			<If when={!props.live.text}>
				<View class="gap-2" onLayout={({ bounds }) => measure(bounds.size.height)}>
					<View class="flex-row items-center gap-2">
						<BreathingDot />
						<Text role="status" class="text-[13px] font-medium text-foreground">{say(props.live.label)}</Text>
						<Text class="text-[13px] tabular-nums text-muted-foreground">{elapsed(now() - props.live.startedAt)}</Text>
					</View>
					<If when={props.live.waiting}>
						<Text class="text-xs text-muted-foreground">{t("thread.modelUnavailable")}</Text>
					</If>
					<If when={steps().length > 3}>
						<Button variant="ghost" size="sm" onPress={() => showAll.update((v) => !v)} class={pointer ? "-ml-2 self-start" : "-ml-3 self-start"}><Icon name={showAll() ? "chevron-up" : "chevron-down"} size={14} tone="muted" />{showAll() ? t("steps.fewer") : t(`steps.more.${plural(steps().length - 3)}`, { count: steps().length - 3 })}</Button>
					</If>
					<View class="ml-1 border-l border-border pl-3">
						<Each of={visibleSteps()} key={(s) => s.id}>
							{(step) => (
								<Arrive from={distance.label}>
									<StepRow step={step()} brief={!showAll()} />
								</Arrive>
							)}
						</Each>
					</View>
					<If when={props.live.thinking}>
						<Thinking text={props.live.thinking!} />
					</If>
				</View>
			</If>
			<If when={props.live.text}>
				<View class="gap-2" style={{ minHeight: heldHeight() }}>
					<If when={steps().length > 0}>
						<Text class="text-xs font-medium text-muted-foreground">{stepSummary(steps())}</Text>
					</If>
					<AnswerText text={props.live.text!} streaming />
				</View>
			</If>
		</View>
	);
}

/** The Settings category that fixes a failure: a refused key in AI Service, a quota or a missing model in Models where the
 * space lets a device choose them (app.md "When a run fails"). */
function setupFor(failure: { reason: string; detail?: string }): "ai" | "models" | null {
	const detail = failure.detail ?? "";
	if (/\b(401|403)\b|api key|unauthori[sz]ed|authentication/i.test(detail)) return "ai";
	if (failure.reason === "no_model" || /\b(402|429)\b|quota|billing|insufficient|credit/i.test(detail)) return offers("models") ? "models" : "ai";
	return null;
}

export function FailureRow(props: { failure: { reason: string; detail?: string; text: Said }; onRetry: () => void }) {
	const retrying = signal(false);
	return (
		<View class="gap-2 pr-4" testID="run-failure">
			<View class="flex-row items-center gap-2">
				<Icon name="circle-alert" size={16} tone="destructive" />
				<Text class="text-[14px] font-medium text-foreground">{say(props.failure.text)}</Text>
			</View>
			<If when={props.failure.detail}>
				<Text class="text-xs leading-snug text-muted-foreground line-clamp-4">{props.failure.detail}</Text>
			</If>
			<View class="flex-row flex-wrap gap-2">
				<Button variant="secondary" size="sm" loading={retrying()} onPress={() => {
						retrying.set(true);
						props.onRetry();
					}}><Icon name="rotate-ccw" size={14} />{props.failure.reason === "turn_limit" ? t("common.continue") : t("thread.tryAgain")}</Button>
				<If when={setupFor(props.failure)}>
					{(page) => <Button variant="ghost" size="sm" onPress={() => goToSettings(page())} testID="failure-settings"><Icon name="settings" size={14} tone="muted" />{t(page() === "ai" ? "ai.title" : "settings.category.models")}</Button>}
				</If>
			</View>
		</View>
	);
}

export { toast };
