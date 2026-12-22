// The Thread's rows (docs/architecture/app.md "Cards", orchestration.md "Narration and answers"): your messages, one
// answer per run with its folded steps, the cards, and the live progress of a run that is going.

import { Clipboard, computed, createMotion, effect, cleanup, type JSX, signal, Text, untracked, View, type ViewRef } from "nsh";
import type { TextViewRef } from "nsh/base";
import { isAvailable as desktopAvailable } from "nsh/desktop";
import { appState, type Approval, type Card, confirmed, confirmedFor, currentBot, currentHub, deviceState, type Item, type Live, request, showInFinder, type Step, type Task } from "../agent";
import { clock, dayAndTime, elapsed, shortDate } from "../format";
import { cite, messageParts, openCitation, spotlight } from "../citations";
import { locate, plainText, selectionMarkdown } from "../markdown";
import { openArtifact, push } from "../nav";
import { Badge, Button, Disclosure, Icon, type IconName, IconButton, Markdown, pointer, Spinner, toast, toastError } from "../ui";
import { icons } from "../ui/icons";
import { ArtifactBody } from "./ArtifactView";
import { CitationChip } from "./Citation";

const continuous = { borderCurve: "continuous" } as const;

/** Rises and fades in once, when it arrives while the screen is open (`slow`, 8pt). */
function Arrive(props: { children: JSX.Element; distance?: number }) {
	const motion = createMotion({ enter: { keyframes: { opacity: [0, 1], translateY: [props.distance ?? 8, 0] }, duration: 360, easing: "easeOut" } });
	return <View style={motion.style}>{props.children}</View>;
}

function iconFor(name: string): IconName {
	return (name in icons ? name : "wrench") as IconName;
}

/** Selects a vault file in the Finder; its conflict copy sits beside it. */
function showInVault(path: string) {
	void showInFinder(path).catch((e) => toastError("Couldn't show it in the Finder", e instanceof Error ? e.message : String(e)));
}

function linkHandler(url: string) {
	if (url.startsWith("artifact:")) openArtifact(url.slice("artifact:".length).split("@")[0]!);
}

/** One run of an answer's text. A selection in it can be cited or copied as Markdown, beside the system's Copy: a held
 * finger brings the menu up on phones, a right click with a pointer. Text with no `entry` (a live answer) can only be
 * copied. */
function AnswerProse(props: { text: string; streaming?: boolean; entry?: number }) {
	let selected = { text: "", start: 0 };
	const selecting = signal(false);
	let area: ViewRef | undefined;
	let view: TextViewRef | undefined;
	const mark = computed(() => {
		const s = spotlight();
		return s && s.entry === props.entry ? locate(plainText(props.text), s.text) : undefined;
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
			...(entry === undefined ? [] : [{ label: "Cite", onSelect: () => { cite(entry, selected.text); done(); } }]),
			{ label: "Copy as Markdown", onSelect: () => void copyMarkdown() },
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
		<If when={artifact()} else={<Text class="text-sm text-muted-foreground">An artifact that no longer exists</Text>}>
			{(a) => (
				<View class={`gap-2.5 rounded-(--radius-lg) p-3.5 bg-muted`} style={continuous}>
					<View role="button" accessibilityLabel={`Open ${a().title}`} onPress={() => openArtifact(a().id)} class="flex-row items-center gap-2">
						<Icon name={iconFor(a().icon === "list" ? "list-checks" : a().icon === "grid" ? "layout-grid" : a().icon === "chart" ? "chart-line" : a().icon)} size={16} tone="primary" />
						<Text class="flex-1 text-sm font-semibold text-foreground">{a().title}</Text>
						<Text class="text-xs text-muted-foreground">{a().summary}</Text>
						<Icon name="chevron-right" size={13} tone="faint" />
					</View>
					<ArtifactBody artifact={a()} view="card" compact />
				</View>
			)}
		</If>
	);
}

export function UserMessage(props: { item: Extract<Item, { kind: "user" }> }) {
	return (
		<View class="flex-row justify-end pl-12">
			<View class="max-w-full rounded-(--radius-lg) bg-bubble px-3.5 py-2" style={continuous}>
				<Text class={`${pointer ? "text-[14px] leading-[1.45]" : "text-base leading-[1.4]"} text-bubble-foreground`}>
					{/* A sent message never changes, so its parts are drawn once. */}
					{messageParts(props.item.text, props.item.citations?.length ?? 0).map((part) => {
						if (typeof part === "string") return part;
						const citation = props.item.citations![part]!;
						return <CitationChip citation={citation} tone="bubble" onPress={() => openCitation.set({ citation })} testID="sent-citation" />;
					})}
				</Text>
			</View>
		</View>
	);
}

function StepRow(props: { step: Step }) {
	const tone = () => (props.step.status === "error" ? "destructive" : props.step.status === "declined" ? "muted" : "muted");
	return (
		<View class="flex-row items-start gap-2 py-1">
			<View class="mt-0.5 w-4 items-center">
				<If when={props.step.status === "running"} else={<Icon name={props.step.kind === "thinking" ? "sparkles" : props.step.kind === "note" ? "message-square" : props.step.status === "error" ? "circle-alert" : props.step.status === "declined" ? "octagon-x" : iconFor(props.step.icon)} size={14} tone={tone()} />}>
					<Spinner size={13} tone="muted" />
				</If>
			</View>
			<View class="flex-1 gap-0.5">
				<Text class={`text-[13px] ${props.step.kind === "note" ? "text-muted-foreground italic" : "text-foreground"}`}>
					{props.step.label}
					{props.step.count && props.step.count > 1 ? ` ×${props.step.count}` : ""}
					{props.step.status === "declined" ? " · Declined" : props.step.status === "error" ? " · Failed" : ""}
				</Text>
				<If when={props.step.detail && props.step.kind === "thinking"}>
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
	const parts = [count > 0 ? `${count} ${count === 1 ? "step" : "steps"}` : thinking ? "Thought process" : `${steps.length} steps`];
	if (failed) parts.push(`${failed} failed`);
	if (declined) parts.push(`${declined} declined`);
	return parts.join(" · ");
}

/** Answer steps open one at a time. */
const openSteps = signal<string | null>(null);

export function Answer(props: { item: Extract<Item, { kind: "answer" }> }) {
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
			<If when={props.item.steps.length > 0}>
				<Disclosure title={stepSummary(props.item.steps)} icon="list-checks" open={openSteps() === props.item.id} onOpenChange={(open) => openSteps.set(open ? props.item.id : null)}>
					<View class="ml-1 border-l border-hairline pl-3">
						<Each of={props.item.steps} key={(s) => s.id}>
							{(step) => <StepRow step={step()} />}
						</Each>
					</View>
				</Disclosure>
			</If>
			<If when={props.item.text}>
				<AnswerText text={props.item.text} entry={props.item.entry} />
				<View class="-ml-1.5 flex-row items-center gap-0.5">
					<IconButton icon={copied() ? "check" : "copy"} label={copied() ? "Copied" : "Copy"} size="sm" tone="muted" onPress={() => void copy()} />
				</View>
			</If>
		</View>
	);
}

// ---- cards -----------------------------------------------------------------

function CardFrame(props: { children: JSX.Element; tone?: "warning" | "default"; testID?: string }) {
	return (
		<View
			testID={props.testID}
			class={`gap-2.5 rounded-(--radius-lg) p-3.5 ${props.tone === "warning" ? "bg-warning-surface" : "bg-muted"}`}
			style={continuous}
		>
			{props.children}
		</View>
	);
}

function CardHeader(props: { icon: IconName; title: string; trailing?: JSX.Element; tone?: "primary" | "warning" | "muted" }) {
	return (
		<View class="flex-row items-center gap-2">
			<Icon name={props.icon} size={16} tone={props.tone === "muted" ? "muted" : "primary"} />
			<Text class="flex-1 text-[13px] font-semibold text-foreground">{props.title}</Text>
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

function WeatherCard(props: { card: Extract<Card, { type: "weather" }> }) {
	return (
		<CardFrame testID="weather-card">
			<View class="flex-row items-start gap-3">
				<View class="flex-1 gap-0.5">
					<Text class="text-[15px] font-semibold text-foreground">{props.card.place}</Text>
					<Text class="text-xs text-muted-foreground">{props.card.saved ? "Saved home · " : ""}{props.card.localTime ? `Local time ${props.card.localTime.slice(11, 16)}` : ""}</Text>
				</View>
				<If when={props.card.current}>
					<View class="flex-row items-center gap-2">
						<Icon name={weatherIcon(props.card.current!.code)} size={28} tone="primary" />
						<Text class="text-3xl font-light tabular-nums text-foreground">{`${props.card.current!.temp}°`}</Text>
					</View>
				</If>
			</View>
			<If when={props.card.current}>
				<Text class="text-sm text-muted-foreground">{`${props.card.current!.label}${props.card.current!.feels !== undefined ? ` · Feels like ${props.card.current!.feels}°` : ""}${props.card.current!.wind !== undefined ? ` · Wind ${props.card.current!.wind} km/h` : ""}`}</Text>
			</If>
			<View class="gap-0">
				<Each of={props.card.days}>
					{(day) => (
						<View class="flex-row items-center gap-3 border-t border-hairline py-1.5">
							<Text class="w-24 text-[13px] text-foreground">{shortDate(day().date)}</Text>
							<Icon name={weatherIcon(day().code)} size={16} tone="muted" />
							<Text class="flex-1 text-[13px] text-muted-foreground line-clamp-1">{day().label}{day().rain !== undefined && day().rain! > 0 ? ` · ${day().rain}%` : ""}</Text>
							<Text class="text-[13px] tabular-nums text-foreground">{`${day().min}° – ${day().max}°`}</Text>
						</View>
					)}
				</Each>
			</View>
			<Text class="text-[11px] text-faint underline" accessibilityLabel={`Source: ${props.card.source}`}>{props.card.source}</Text>
		</CardFrame>
	);
}

const TASK_STATUS: Record<Task["status"], { label: string; tone: "neutral" | "primary" }> = {
	queued: { label: "Queued", tone: "neutral" },
	running: { label: "Running", tone: "primary" },
	needs_decision: { label: "Needs you", tone: "primary" },
	blocked: { label: "Blocked", tone: "neutral" },
	done: { label: "Done", tone: "primary" },
	failed: { label: "Failed", tone: "neutral" },
	stopped: { label: "Stopped", tone: "neutral" },
};

function TaskCard(props: { taskId: string }) {
	const task = () => appState()?.tasks.find((t) => t.id === props.taskId);
	const now = signal(Date.now());
	effect(() => {
		if (!task() || !["queued", "running"].includes(task()!.status)) return;
		const id = setInterval(() => now.set(Date.now()), 1000);
		cleanup(() => clearInterval(id));
	});
	return (
		<If when={task()}>
			{(t) => (
				<View role="button" accessibilityLabel={`Task: ${t().title}, ${TASK_STATUS[t().status].label}`} onPress={() => push({ name: "task", id: t().id })}>
					<CardFrame testID="task-card">
						<CardHeader
							icon={t().status === "done" ? "circle-check" : t().status === "failed" ? "circle-alert" : t().status === "running" || t().status === "queued" ? "loader" : "send"}
							title={t().title}
							trailing={<Badge label={TASK_STATUS[t().status].label} tone={TASK_STATUS[t().status].tone} />}
						/>
						<If when={["queued", "running"].includes(t().status)}>
							<View class="flex-row items-center gap-2">
								<Spinner size={13} tone="muted" />
								<Text class="text-xs text-muted-foreground">{`Working · ${elapsed(now() - t().createdAt)}`}</Text>
							</View>
						</If>
						<If when={t().reports.length > 0}>
							<Text class="text-[13px] leading-snug text-muted-foreground line-clamp-3">{t().reports[t().reports.length - 1]!.summary}</Text>
						</If>
					</CardFrame>
				</View>
			)}
		</If>
	);
}

function ApprovalCard(props: { approvalId: string }) {
	const pending = () => appState()?.approvals.find((a) => a.id === props.approvalId);
	const answered = () => appState()?.answeredApprovals[props.approvalId];
	return (
		<If when={pending()} else={<If when={answered()}>{(a) => <CardFrame><CardHeader icon={a().allowed ? "circle-check" : "octagon-x"} title={a().title} tone="muted" trailing={<Badge label={a().allowed ? "Allowed" : "Denied"} />} /></CardFrame>}</If>}>
			{(a) => (
				<CardFrame tone="warning">
					<CardHeader icon={a().admin ? "shield-check" : "hand"} title={a().title} tone="warning" trailing={<Badge label="Waiting for you" />} />
				</CardFrame>
			)}
		</If>
	);
}

export function ApprovalBody(props: { approval: Approval }) {
	const busy = signal<"allow" | "deny" | "always" | null>(null);
	const answer = async (allow: boolean, always = false) => {
		busy.set(allow ? (always ? "always" : "allow") : "deny");
		try {
			if (allow) {
				// The key names the exact call; a hub checks it against the signature a paired device sends.
				const sent = await confirmed("approval", { id: props.approval.id, key: props.approval.key, allow: true, always }, props.approval.admin ? `Confirm: ${props.approval.title}` : `Allow: ${props.approval.title}`);
				if (!sent) busy.set(null);
			} else await request("approval", { id: props.approval.id, allow: false });
		} catch (error) {
			busy.set(null);
			toastError("That request is no longer waiting", error instanceof Error ? error.message : String(error));
		}
	};
	return (
		<Arrive distance={16}>
			<CardFrame tone="warning" testID="approval-card">
				<CardHeader icon={props.approval.admin ? "shield-check" : "hand"} title={props.approval.admin ? "Confirm a change" : "Approval needed"} tone="warning" />
				<Text class="text-[15px] font-semibold text-foreground">{props.approval.title}</Text>
				<If when={props.approval.detail}>
					<Text class="rounded-(--radius-sm) bg-fill px-2.5 py-2 font-mono text-xs leading-relaxed text-foreground" style={continuous}>{props.approval.detail}</Text>
				</If>
				<View class="flex-row flex-wrap gap-2">
					<Button label="Deny" variant="secondary" size="md" loading={busy() === "deny"} disabled={busy() !== null && busy() !== "deny"} onPress={() => void answer(false)} testID="approval-deny" />
					<Button label={props.approval.admin ? "Confirm" : "Allow"} variant="primary" size="md" loading={busy() === "allow"} disabled={busy() !== null && busy() !== "allow"} onPress={() => void answer(true)} testID="approval-allow" />
					<If when={props.approval.canAlways}>
						<Button label={`Always Allow This for ${props.approval.tool}`} variant="ghost" size="md" loading={busy() === "always"} disabled={busy() !== null} onPress={() => void answer(true, true)} />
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
			toastError("That question is closed", error instanceof Error ? error.message : String(error));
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
									<Button
										label={option().label}
										variant={isChosen() ? "primary" : pending() && pending()!.default === option().id ? "tinted" : "secondary"}
										disabled={!pending() || (chosen() !== null && !isChosen())}
										onPress={() => void choose(option().id)}
										class="self-stretch"
									/>
								);
							}}
						</Each>
					</View>
					<If when={!pending() && !answered()?.chosen}>
						<Text class="text-xs text-muted-foreground">This question expired.</Text>
					</If>
				</CardFrame>
			)}
		</If>
	);
}

/** A Direction the bot suggests (memory.md "Curation"): Add saves it after device authentication; Dismiss drops it. */
function SuggestedDirectionCard(props: { card: Extract<Card, { type: "direction-suggested" }> }) {
	const status = () => appState()?.proposals?.[props.card.proposalId];
	const busy = signal<"add" | "dismiss" | null>(null);
	const answer = async (accept: boolean) => {
		busy.set(accept ? "add" : "dismiss");
		try {
			if (accept) {
				const sent = await confirmed("proposal", { id: props.card.proposalId, accept: true }, "Add a Direction");
				if (!sent) busy.set(null);
			} else await request("proposal", { id: props.card.proposalId, accept: false });
		} catch (error) {
			busy.set(null);
			toastError("That suggestion was already answered", error instanceof Error ? error.message : String(error));
		}
	};
	return (
		<CardFrame testID="direction-suggested-card">
			<CardHeader
				icon="shield-check"
				title="Suggested direction"
				trailing={<If when={status() !== undefined && status() !== "open"}><Badge label="Answered" /></If>}
			/>
			<Text class="select-text text-[15px] text-foreground">{props.card.text}</Text>
			<If when={status() === "open"}>
				<View class="flex-row gap-2">
					<Button label="Dismiss" variant="secondary" size="sm" loading={busy() === "dismiss"} disabled={busy() !== null && busy() !== "dismiss"} onPress={() => void answer(false)} />
					<Button label="Add" variant="primary" size="sm" loading={busy() === "add"} disabled={busy() !== null && busy() !== "add"} onPress={() => void answer(true)} testID="direction-add" />
				</View>
			</If>
		</CardFrame>
	);
}

const REVIEW_STATUS = { accepted: "Accepted", kept: "Kept current", replaced: "Changed again", secret: "Closed" } as const;

/** `Directions.md` changed outside the app (vault.md "Changes made outside the app"): what the change removes and adds.
 * Keep Current is the default; Accept needs device authentication, on the bot's own device. */
function DirectionsReviewCard(props: { card: Extract<Card, { type: "directions-review" }> }) {
	const status = () => appState()?.directionsReviews?.[props.card.reviewId];
	const busy = signal<"accept" | "keep" | null>(null);
	const answer = async (accept: boolean) => {
		busy.set(accept ? "accept" : "keep");
		try {
			if (accept) await confirmedFor(currentBot(), "directions-review", { id: props.card.reviewId, accept: true }, "Accept changed Directions");
			else await request("directions-review", { id: props.card.reviewId, accept: false });
		} catch (error) {
			toastError("The change wasn't answered", error instanceof Error ? error.message : String(error));
		} finally {
			busy.set(null);
		}
	};
	const line = (sign: "−" | "+", text: string) => (
		<View class="flex-row gap-2" accessibilityLabel={`${sign === "+" ? "Added" : "Removed"}: ${text}`}>
			<Text class={`w-3 font-mono text-[13px] ${sign === "+" ? "text-primary" : "text-destructive"}`}>{sign}</Text>
			<Text class={`flex-1 select-text text-[13px] leading-snug ${sign === "+" ? "text-foreground" : "text-muted-foreground line-through"}`}>{text}</Text>
		</View>
	);
	return (
		<CardFrame tone={status() === "open" ? "warning" : "default"} testID="directions-review-card">
			<CardHeader
				icon="shield-check"
				title="Directions changed outside Divergent"
				tone={status() === "open" ? "warning" : "muted"}
				trailing={<If when={status() !== undefined && status() !== "open"}><Badge label={REVIEW_STATUS[status() as keyof typeof REVIEW_STATUS] ?? "Closed"} /></If>}
			/>
			<View class="gap-1">
				<Each of={props.card.removed}>{(text) => line("−", text())}</Each>
				<Each of={props.card.added}>{(text) => line("+", text())}</Each>
				<If when={props.card.removed.length + props.card.added.length === 0}>
					<Text class="text-[13px] text-muted-foreground">Only spacing or the order of blank lines changed.</Text>
				</If>
			</View>
			<If when={status() === "open"}>
				<Text class="text-xs text-muted-foreground">Your bot follows the previous Directions until you accept this.</Text>
				<If when={currentHub() === null} else={<Text class="text-xs text-muted-foreground">Review it on the Mac.</Text>}>
					<View class="flex-row gap-2">
						<Button label="Keep Current" variant="primary" size="sm" loading={busy() === "keep"} disabled={busy() !== null && busy() !== "keep"} onPress={() => void answer(false)} testID="directions-keep" />
						<Button label="Accept" variant="secondary" size="sm" loading={busy() === "accept"} disabled={busy() !== null && busy() !== "accept"} onPress={() => void answer(true)} testID="directions-accept" />
					</View>
				</If>
			</If>
		</CardFrame>
	);
}

function RoutineCreatedCard(props: { card: Extract<Card, { type: "routine-created" }> }) {
	const routine = () => appState()?.routines.find((r) => r.id === props.card.routineId);
	return (
		<CardFrame testID="routine-card">
			<CardHeader icon="alarm-clock" title={props.card.name} trailing={<Badge label={routine()?.status === "paused" ? "Paused" : props.card.draft && routine()?.status === "draft" ? "Draft" : routine() ? (props.card.schedule.startsWith("When ") ? "Listening" : "Scheduled") : "Removed"} />} />
			<Text class="text-[13px] text-muted-foreground">{props.card.schedule}</Text>
			<If when={routine() && routine()!.status !== "done"}>
				<View class="flex-row gap-2">
					<If when={routine()!.status === "draft"}>
						<Button label="Enable" variant="primary" size="sm" onPress={() => void request("routine", { id: props.card.routineId, op: "enable" })} />
					</If>
					<Button label={props.card.draft ? "Discard" : "Undo"} variant="secondary" size="sm" onPress={() => void request("routine", { id: props.card.routineId, op: "delete" })} />
				</View>
			</If>
		</CardFrame>
	);
}

/** One side of a handoff between two of the user's bots, collapsed: "Asked Homelab" or "Reply from Homelab". It opens
 * to plain text, read-only, with no links or actions (DESIGN.md "Switching bots and reading handoffs"). */
function HandoffCard(props: { handoffId: string; direction: "asked" | "reply" }) {
	const handoff = () => deviceState()?.handoffs[props.handoffId];
	const title = () => {
		const h = handoff();
		if (h === undefined) return props.direction === "asked" ? "Asked another bot" : "Reply from another bot";
		if (props.direction === "asked") return `Asked ${h.toName}`;
		return h.status === "unanswered" ? `No reply from ${h.toName}` : `Reply from ${h.toName}`;
	};
	const body = () => (props.direction === "asked" ? handoff()?.request : handoff()?.answer) ?? "";
	return <HandoffText title={title()} text={body()} icon={props.direction === "asked" ? "arrow-up-right" : "bot"} />;
}

/** A request another bot handed to this one, as it arrived. */
export function HandoffRow(props: { item: Extract<Item, { kind: "handoff" }> }) {
	return <HandoffText title={props.item.roomId ? `In ${props.item.fromName}` : `Request from ${props.item.fromName}`} text={props.item.text} icon={props.item.roomId ? "users" : "bot"} />;
}

function HandoffText(props: { title: string; text: string; icon: IconName }) {
	return (
		<View class="px-1">
			<Disclosure title={props.title} icon={props.icon}>
				<Text class={`select-text ${pointer ? "text-[13px]" : "text-sm"} leading-relaxed text-muted-foreground`}>
					{props.text || "Nothing was shared."}
				</Text>
			</Disclosure>
		</View>
	);
}

export function CardRow(props: { item: Extract<Item, { kind: "card" }> }) {
	const card = () => props.item.card;
	return (
		<Arrive>
			{(() => {
				const c = card();
				switch (c.type) {
					case "weather":
						return <WeatherCard card={c} />;
					case "task":
						return <TaskCard taskId={c.taskId} />;
					case "approval":
						return <ApprovalCard approvalId={c.approvalId} />;
					case "decision":
						return <DecisionCard decisionId={c.decisionId} />;
					case "routine-created":
						return <RoutineCreatedCard card={c} />;
					case "direction-suggested":
						return <SuggestedDirectionCard card={c} />;
					case "directions-review":
						return <DirectionsReviewCard card={c} />;
					case "reminder":
						return (
							<CardFrame testID="reminder-card">
								<CardHeader icon="bell-ring" title="Reminder" trailing={<Text class="text-xs text-muted-foreground">{clock(c.at)}</Text>} />
								<Text class="text-[15px] text-foreground">{c.text}</Text>
							</CardFrame>
						);
					case "routine-result":
						return (
							<CardFrame>
								<CardHeader icon="repeat" title={c.name} trailing={<Text class="text-xs text-muted-foreground">{dayAndTime(c.at)}</Text>} />
								<AnswerText text={c.text} />
							</CardFrame>
						);
					case "memory":
						return (
							<View class="flex-row items-center gap-2 px-1">
								<Icon name={c.kind === "direction" ? "shield-check" : "brain"} size={13} tone="muted" />
								<Text class="flex-1 text-xs text-muted-foreground line-clamp-2">{`${c.kind === "direction" ? "Direction saved" : "Remembered"}: ${c.text}`}</Text>
							</View>
						);
					case "vault-conflict":
						return (
							<CardFrame>
								<CardHeader icon="triangle-alert" title="A file changed while saving" tone="warning" />
								<Text class="text-[13px] text-muted-foreground">{`Nothing was overwritten. Compare ${c.path} with ${c.copy} and keep what you want.`}</Text>
								{/* A paired Mac's files aren't on this device. */}
								<If when={desktopAvailable && currentHub() === null}>
									<Button label="Show in Finder" size="sm" onPress={() => showInVault(c.copy)} class="self-start" testID="conflict-reveal" />
								</If>
							</CardFrame>
						);
					case "kit-applied":
						return (
							<CardFrame testID="kit-applied-card">
								<CardHeader icon="package" title={`Set up with ${c.name}`} />
								<Each of={c.set}>{(line) => <Text class="text-[13px] text-foreground">{line()}</Text>}</Each>
								<If when={c.waiting.length > 0}>
									<Text class="pt-1 text-xs font-medium text-muted-foreground">Waiting on you</Text>
									<Each of={c.waiting}>{(line) => <Text class="text-[13px] text-muted-foreground">{line()}</Text>}</Each>
								</If>
							</CardFrame>
						);
					case "handoff":
						return <HandoffCard handoffId={c.handoffId} direction={c.direction} />;
					case "notice":
						return (
							<CardFrame tone={c.tone === "warning" ? "warning" : "default"}>
								<CardHeader icon="info" title={c.title} />
								<Text class="text-[13px] text-muted-foreground">{c.text}</Text>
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

/** The tallest the thinking box's text gets, in points. */
const THINKING_HEIGHT = 96;

/** What the model is thinking now: its newest lines, the older ones fading out at the top once it overflows. */
function Thinking(props: { text: string }) {
	const height = signal(0);
	const overflows = () => height() > THINKING_HEIGHT;
	return (
		<View class="overflow-hidden rounded-(--radius) bg-fill px-3" style={continuous} testID="live-thinking">
			<View class="justify-end overflow-hidden" style={{ maxHeight: THINKING_HEIGHT, maskImage: overflows() ? "linear-gradient(to bottom, rgb(0 0 0 / 0) 0px, rgb(0 0 0 / 1) 32px)" : undefined }}>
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
	const steps = () => props.live.steps;
	const visibleSteps = () => (showAll() ? steps() : steps().slice(-3));
	return (
		<View class="gap-2 pr-4" testID="live-progress">
			<If when={props.live.preamble}>
				<AnswerText text={props.live.preamble!} />
			</If>
			<If when={!props.live.text}>
				<View class="flex-row items-center gap-2">
					<BreathingDot />
					<Text role="status" class="text-[13px] font-medium text-foreground">{props.live.label}</Text>
					<Text class="text-[13px] tabular-nums text-muted-foreground">{elapsed(now() - props.live.startedAt)}</Text>
				</View>
				<If when={props.live.waiting}>
					<Text class="text-xs text-muted-foreground">{"The model is unavailable right now; trying again shortly."}</Text>
				</If>
				<If when={steps().length > 3 && !showAll()}>
					<Button label={`${steps().length - 3} more steps · Show All`} variant="ghost" size="sm" onPress={() => showAll.set(true)} class="self-start" />
				</If>
				<View class="ml-1 border-l border-hairline pl-3">
					<Each of={visibleSteps()} key={(s) => s.id}>
						{(step) => (
							<Arrive distance={4}>
								<StepRow step={step()} />
							</Arrive>
						)}
					</Each>
				</View>
				<If when={props.live.thinking}>
					<Thinking text={props.live.thinking!} />
				</If>
			</If>
			<If when={props.live.text}>
				<If when={steps().length > 0}>
					<Text class="text-xs font-medium text-muted-foreground">{stepSummary(steps())}</Text>
				</If>
				<AnswerText text={props.live.text!} streaming />
			</If>
		</View>
	);
}

export function FailureRow(props: { failure: { reason: string; detail?: string; text: string }; onRetry: () => void }) {
	const retrying = signal(false);
	return (
		<View class="gap-2 pr-4" testID="run-failure">
			<View class="flex-row items-center gap-2">
				<Icon name="circle-alert" size={16} tone="destructive" />
				<Text class="text-[14px] font-medium text-foreground">{props.failure.text}</Text>
			</View>
			<If when={props.failure.detail}>
				<Text class="text-xs leading-snug text-muted-foreground line-clamp-4">{props.failure.detail}</Text>
			</If>
			<Button
				label={props.failure.reason === "turn_limit" ? "Continue" : "Try Again"}
				icon="rotate-ccw"
				size="sm"
				loading={retrying()}
				onPress={() => {
					retrying.set(true);
					props.onRetry();
				}}
				class="self-start"
			/>
		</View>
	);
}

export { toast };
