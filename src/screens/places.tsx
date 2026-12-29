// The places beside the Thread (docs/architecture/app.md "Surfaces"): Tasks, Routines, Notes and Search, and the pages
// pushed from them and from the Board (Board.tsx).

import { AlertDialog } from "nsh/base";
import { batch, effect, keyboardFrame, keymap, platform, resource, safeArea, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { appState, type Bot, currentBot, currentBotRecord, type Found, inOrder, request, requestMove, type Routine, searchThread, selectBot, spaceThere, spaceView, type Task, timesReached } from "../agent";
import { errorText } from "../errors";
import { ArtifactBody } from "../components/ArtifactView";
import { HtmlPage } from "../components/HtmlPage";
import { AnswerText, TASK_TONE } from "../components/thread";
import { BotTitle } from "../components/BotTitle";
import { FormatBar, FormatTools, noteFormat } from "../components/NoteFormat";
import { headerMenu, Page, PageScroll } from "../components/Page";
import { ago, dayAndTime, elapsed, plainExcerpt, plainStart, sentence } from "../format";
import { avatarOf } from "../components/look";
import { back, composerSeed, openArtifact, openPlace, push, showBot } from "../nav";
import { notesSaved, saveOrWait, takeOut, waitingNotes } from "../queue";
import { type Said, say } from "../said";
import { type Action, ActionMenu, Badge, Button, Empty, Field, gliding, Group, Icon, type IconName, IconButton, KeyValue, Markdown, pointer, Pressable, Row, SearchField, Segmented, Separator, Spinner, Switch, TextArea, toast, toastError } from "../ui";
import { TIERS } from "./ModelTier";

const continuous = { borderCurve: "continuous" } as const;

// ---- an artifact's page ------------------------------------------------------

export function ArtifactPage(props: { id: string }) {
	const artifact = () => appState()?.artifacts.find((a) => a.id === props.id);
	const showCard = signal(false);
	/** The HTML page fills the window under the header; the card is native, in a column as any page's. */
	const web = () => artifact()?.htmlRev !== undefined && !showCard();
	const remove = async () => {
		const a = artifact();
		if (!a) return;
		const { action } = await AlertDialog.show({
			title: t("common.deleteTitle", { name: a.title }),
			description: t("artifact.deleteDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "delete", label: t("common.delete"), role: "destructive" },
			],
		});
		if (action !== "delete") return;
		back();
		await request("artifact", { id: props.id, op: "delete" });
	};
	const askAbout = () => {
		const a = artifact();
		if (!a) return;
		composerSeed.set({ text: `[${a.title}](artifact:${a.id}) `, at: Date.now() });
		openPlace("thread");
	};
	const change = (op: string) => () => void request("artifact", { id: props.id, op }).catch((e) => toastError(t("artifact.actionFailed"), errorText(e)));
	const actions = (): Action[] => [
		{ id: "ask", label: t("artifact.ask"), icon: "message-circle", symbol: "bubble.left", onSelect: askAbout },
		...(artifact()?.htmlRev !== undefined
			? [{ id: "card", label: showCard() ? t("artifact.showPage") : t("artifact.showCard"), icon: showCard() ? "globe" : "layout-grid", symbol: showCard() ? "safari" : "rectangle.on.rectangle", onSelect: () => showCard.update((v) => !v) } as const]
			: []),
		...(artifact()?.tainted ? [{ id: "trust", label: t("artifact.trust"), icon: "shield-check", symbol: "checkmark.shield", onSelect: change("trust") } as const] : []),
		artifact()?.status === "archived"
			? { id: "archive", label: t("artifact.restore"), icon: "archive-restore", symbol: "arrow.uturn.backward", onSelect: change("restore") }
			: { id: "archive", label: t("artifact.archive"), icon: "archive", symbol: "archivebox", onSelect: change("archive") },
		{ id: "delete", label: t("common.deleteAsk"), icon: "trash-2", symbol: "trash", destructive: true, separated: true, onSelect: () => void remove() },
	];
	/** In the header beside More, one press away. An archived page isn't on the Board. */
	const pin = (): Action | null => {
		const a = artifact();
		if (!a || a.status === "archived") return null;
		return a.pin
			? { id: "pin", label: t("artifact.unpin"), icon: "pin-off", symbol: "pin.slash", onSelect: change("unpin") }
			: { id: "pin", label: t("artifact.pin"), icon: "pin", symbol: "pin", onSelect: change("pin") };
	};
	const trailing = () => (
		<View class="flex-row items-center gap-1">
			<If when={pin()}>{(p) => <IconButton icon={p().icon!} label={p().label} onPress={() => p().onSelect()} testID="artifact-pin" />}</If>
			<ActionMenu label={t("artifact.more")} actions={actions()} size="md" testID="artifact-more" />
		</View>
	);
	const iosItems = (): import("nsh/types").HeaderItem[] | undefined => {
		const p = pin();
		if (!artifact()) return undefined;
		return [headerMenu(t("artifact.more"), actions()), ...(p ? [{ key: "pin", symbol: p.symbol!, label: p.label, onPress: () => p.onSelect() }] : [])];
	};
	return (
		<Page title={artifact()?.title ?? t("artifact.fallback")} trailing={trailing()} iosItems={iosItems()} scroll={false} reads={web() ? "artifact-page" : ""} underHeader={!web()} testID="artifact-page">
			<If when={!web()} else={<If when={artifact()}>{(a) => <HtmlPage artifact={a()} />}</If>}>
				<PageScroll>
					<If when={artifact()} else={<Empty icon="layout-grid" title={t("artifact.gone")} />}>
						{(a) => (
							<>
								<View class="gap-1">
									<Text class="text-sm text-muted-foreground">{a().summary}</Text>
									<If when={a().status === "archived"}>
										<Badge label={t("artifact.archived")} />
									</If>
								</View>
								<View class={`gap-3 rounded-(--radius-lg) p-4 ${pointer ? "bg-muted" : "bg-card"}`} style={continuous}>
									<ArtifactBody artifact={a()} view={a().htmlRev === undefined ? "page" : "card"} />
								</View>
							</>
						)}
					</If>
				</PageScroll>
			</If>
		</Page>
	);
}

// ---- Tasks ----------------------------------------------------------------

const ROLES = ["orchestrator", "worker", "routine", "researcher", "reader", "operator", "coder"] as const;

/** A worker's role in words. */
function roleName(role: string): string {
	const known = ROLES.find((r) => r === role);
	return known ? t(`role.${known}`) : role;
}

/** The model tier a task runs on, in words. */
function tierName(tier: string): string {
	const known = TIERS.find((x) => x === tier);
	return known ? t(`tier.word.${known}`) : tier;
}

function taskIcon(status: Task["status"]): IconName {
	return status === "done" ? "circle-check" : status === "failed" ? "circle-alert" : status === "stopped" ? "circle-stop" : status === "needs_decision" ? "circle-help" : status === "blocked" ? "octagon-x" : "loader";
}

const TASK_ICON = { neutral: "muted", primary: "primary", success: "success", warning: "warning", danger: "destructive" } as const;

export function Tasks() {
	const tasks = () => appState()?.tasks ?? [];
	/** `mixed`: tasks that ended in different ways, so each says how; the other titles say it for all of theirs. */
	const groups = (): { title: string; list: Task[]; mixed?: boolean }[] => [
		{ title: t("tasks.waiting"), list: tasks().filter((t) => t.status === "needs_decision") },
		{ title: t("tasks.blocked"), list: tasks().filter((t) => t.status === "blocked") },
		{ title: t("tasks.running"), list: tasks().filter((t) => t.status === "running" || t.status === "queued") },
		{ title: t("tasks.done"), mixed: true, list: tasks().filter((t) => ["done", "failed", "stopped"].includes(t.status)) },
	];
	return (
		<Page title={t("place.tasks")} heading={() => <BotTitle place={t("place.tasks")} />} grouped testID="tasks">
			<If when={tasks().length > 0} else={<Empty icon="send" title={t("tasks.empty")} description={t("tasks.emptyDetail", { bot: currentBotRecord()?.name ?? "Jarvis" })} />}>
				<Each of={groups().filter((g) => g.list.length > 0)} key={(g) => g.title}>
					{(group) => (
						<Group title={group().title}>
							<Each of={group().list} key={(task) => task.id}>
								{(task, i) => (
									<Row
										first={i() === 0}
										title={task().title}
										titleLines={2}
										detail={task().reports.length ? task().reports[task().reports.length - 1]!.summary : sentence(`${roleName(task().role)} · ${ago(task().createdAt)}`)}
										detailLines={2}
										icon={taskIcon(task().status)}
										iconTone={TASK_ICON[TASK_TONE[task().status]]}
										busy={task().status === "running"}
										action={group().mixed || task().status === "queued" ? <Badge label={t(`task.status.${task().status}`)} tone={TASK_TONE[task().status]} /> : undefined}
										chevron
										onPress={() => push({ name: "task", id: task().id })}
									/>
								)}
							</Each>
						</Group>
					)}
				</Each>
			</If>
		</Page>
	);
}

/** A worker's typed result: plain fields as names and values, anything deeper as it came. */
function TaskResult(props: { result: unknown }) {
	const fields = () => (props.result !== null && typeof props.result === "object" && !Array.isArray(props.result) ? Object.entries(props.result) : null);
	const plain = (value: unknown) => (Array.isArray(value) && value.every((v) => typeof v !== "object") ? value.map(String).join(t("list.separator")) : typeof value === "object" && value !== null ? null : String(value));
	return (
		<If when={fields()?.every(([, v]) => plain(v) !== null)} else={<Text class="select-text rounded-(--radius) bg-fill p-2.5 font-mono text-xs text-foreground" style={continuous}>{JSON.stringify(props.result, null, 2)}</Text>}>
			<View class="gap-1 border-t border-hairline pt-2">
				<Each of={fields() ?? []} key={([name]) => name}>
					{(field) => <KeyValue label={sentence(field()[0].replace(/_/g, " "))} value={plain(field()[1]) ?? ""} />}
				</Each>
			</View>
		</If>
	);
}

export function TaskDetail(props: { id: string }) {
	const task = () => appState()?.tasks.find((t) => t.id === props.id);
	const transcript = resource(
		() => props.id,
		(id) => request<unknown[]>("task-transcript", { id }),
	);
	return (
		<Page title={task()?.title ?? t("task.fallback")} testID="task-detail">
			<If when={task()} else={<Empty icon="send" title={t("task.gone")} />}>
				{(task) => (
					<>
						<View class="flex-row flex-wrap items-center gap-2">
							<Badge label={t(`task.status.${task().status}`)} tone={TASK_TONE[task().status]} />
							<Text class="text-xs text-muted-foreground">{sentence(t("task.detail", { role: roleName(task().role), tier: tierName(task().tier), ago: ago(task().createdAt).toLowerCase(), elapsed: elapsed(task().updatedAt - task().createdAt) }))}</Text>
						</View>
						<If when={task().reports.length > 0}>
							<Group title={t("task.result")}>
								<View class="gap-2 p-3">
									<Markdown text={task().reports[task().reports.length - 1]!.summary} />
									<If when={task().reports[task().reports.length - 1]!.result !== undefined}>
										<TaskResult result={task().reports[task().reports.length - 1]!.result} />
									</If>
								</View>
							</Group>
						</If>
						<Group title={t("task.brief")}>
							<View class="p-3">
								<Markdown text={task().brief} />
							</View>
						</Group>
						<If when={["running", "queued", "needs_decision", "blocked"].includes(task().status)}>
							<Button label={t("task.review")} icon="message-square" onPress={() => openPlace("thread")} class="self-start" />
						</If>
						<Group title={t("task.transcript")} note={t("task.transcriptNote")}>
							<View class="gap-3 p-3">
								<If when={transcript()} else={<Spinner size={16} />}>
									{(items) => (
										<Each of={items() as { kind: string; id: string; text?: string; steps?: { label: Said }[] }[]} key={(i) => i.id}>
											{(item) => (
												<View class="gap-1">
													<Text class="text-xs font-medium text-muted-foreground">{item().kind === "user" ? t("task.brief") : item().kind === "answer" ? t("task.worker") : t("task.card")}</Text>
													<If when={item().steps && item().steps!.length > 0}>
														<Text class="text-xs text-muted-foreground">{item().steps!.map((s) => say(s.label)).join(" · ")}</Text>
													</If>
													<If when={item().text}>
														<AnswerText text={item().text!.slice(0, 8192)} />
													</If>
												</View>
											)}
										</Each>
									)}
								</If>
							</View>
						</Group>
					</>
				)}
			</If>
		</Page>
	);
}

// ---- Routines ---------------------------------------------------------------

function RoutineRow(props: { routine: Routine; first: boolean }) {
	const editing = signal(false);
	const name = signal(props.routine.name);
	const body = signal(props.routine.action.kind === "notify" ? props.routine.action.text : props.routine.action.instruction);
	const saving = signal(false);
	const r = () => props.routine;
	/** When it runs next, and how it went last. */
	const when = () => [r().nextAt && r().status === "enabled" && r().trigger.kind !== "at" ? t("routine.next", { time: dayAndTime(r().nextAt!) }) : null, r().lastOutcome ? t("routine.last", { outcome: say(r().lastOutcome) }) : null].filter(Boolean).join(" · ");
	const busy = signal(false);
	const change = async (op: string) => {
		busy.set(true);
		try {
			await request("routine", { id: r().id, op });
			if (op === "test") toast({ title: t("routine.testing") });
		} catch (error) {
			toastError(t("routine.changeFailed"), errorText(error));
		} finally {
			busy.set(false);
		}
	};
	const actions = (): Action[] => [
		{ id: "test", label: t("routine.test"), icon: "play", symbol: "play", onSelect: () => void change("test") },
		{ id: "edit", label: t("routine.edit"), icon: "pencil", symbol: "pencil", onSelect: () => gliding(() => editing.set(true)) },
		{ id: "delete", label: t("common.deleteAsk"), icon: "trash-2", symbol: "trash", destructive: true, separated: true, onSelect: () => void remove() },
	];
	const save = async () => {
		saving.set(true);
		try {
			await request("routine", { id: r().id, op: "edit", name: name(), ...(r().action.kind === "notify" ? { text: body() } : { instruction: body() }) });
			gliding(() => editing.set(false));
		} catch (error) {
			toastError(t("routine.saveFailed"), errorText(error));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: t("common.deleteTitle", { name: r().name }),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "delete", label: t("common.delete"), role: "destructive" },
			],
		});
		if (action === "delete") await requestMove("routine", { id: r().id, op: "delete" });
	};
	return (
		<View class={`gap-2 ${pointer ? "px-3 py-2.5" : "px-4 py-3"} ${props.first ? "" : "border-t border-hairline"}`} testID={`routine-${r().id}`}>
			<View class="flex-row items-start gap-3">
				<View class={`items-center pt-0.5 ${pointer ? "w-5" : "w-7"}`}>
					<Icon name={r().action.kind === "notify" ? "bell-ring" : "repeat"} size={pointer ? 16 : 20} tone={r().status === "enabled" ? "primary" : "muted"} />
				</View>
				<View class="min-w-0 flex-1 gap-0.5">
					<Text class={`${pointer ? "text-[13px]" : "text-base"} font-medium text-foreground`}>{r().name}</Text>
					<Text class={`${pointer ? "text-xs" : "text-[13px]"} text-muted-foreground`}>{[say(r().schedule), r().status === "draft" ? t("routine.draft") : r().status === "paused" ? t("routine.paused") : null].filter(Boolean).join(" · ")}</Text>
					<If when={when()}>
						<Text class={`${pointer ? "text-xs" : "text-[13px]"} text-muted-foreground`}>{when()}</Text>
					</If>
				</View>
				<View class="flex-row items-center gap-1">
					<If when={r().status === "draft"} else={<Switch hideLabel label={r().name} checked={r().status === "enabled"} disabled={busy()} onChange={(on) => void change(on ? "resume" : "pause")} testID={`routine-on-${r().id}`} />}>
						<Button label={t("routine.enable")} variant="primary" size="sm" loading={busy()} onPress={() => void change("enable")} />
					</If>
					<ActionMenu label={t("artifact.options", { title: r().name })} actions={actions()} class={pointer ? "" : "-mr-2"} testID={`routine-more-${r().id}`} />
				</View>
			</View>
			<If when={editing()}>
				<View class={`gap-3 pt-1 ${pointer ? "pl-8" : ""}`}>
					<Field label={t("common.name")} value={name()} onChange={name.set} />
					<TextArea variant="field" label={r().action.kind === "notify" ? t("routine.reminderText") : t("routine.instructions")} value={body()} onChange={body.set} maxHeight={240} class="min-h-20" />
					<View class="flex-row gap-2">
						<Button label={t("common.cancel")} size="sm" onPress={() => gliding(() => editing.set(false))} />
						<Button label={t("common.save")} variant="primary" size="sm" loading={saving()} disabled={!name().trim() || !body().trim()} onPress={() => void save()} />
					</View>
				</View>
			</If>
		</View>
	);
}

export function Routines() {
	const routines = () => (appState()?.routines ?? []).filter((r) => r.status !== "done");
	return (
		<Page title={t("place.routines")} heading={() => <BotTitle place={t("place.routines")} />} grouped testID="routines">
			<If when={routines().length > 0} else={<Empty icon="alarm-clock" title={t("routine.empty")} description={t("routine.emptyDetail")} />}>
				<Group note={t("routine.note")}>
					<Each of={routines()} key={(r) => r.id}>
						{(r, i) => <RoutineRow routine={r()} first={i() === 0} />}
					</Each>
				</Group>
			</If>
		</Page>
	);
}

// ---- Notes ----------------------------------------------------------------

export type NoteSummary = { id: string; title: string; tags: string[]; mtime: number; excerpt: string; version: string };

export const notesVersion = signal(0);

/** What didn't load, why, and another try. */
function LoadFailed(props: { title: string; why: string; onRetry: () => void }) {
	return <Empty icon="circle-alert" title={props.title} description={props.why} action={<Button label={t("thread.tryAgain")} onPress={props.onRetry} testID="notes-retry" />} />;
}

export function Notes() {
	const query = signal("");
	const attempt = signal(0);
	const loaded = resource(
		() => `${notesVersion()}/${attempt()}/${timesReached()}/${notesSaved()}`,
		() => request<NoteSummary[]>("notes").then((notes) => ({ notes, failed: null }), (error) => ({ notes: null, failed: errorText(error) })),
	);
	/** The edits that wait stand in for the notes they change, first. */
	const notes = (): (Omit<NoteSummary, "version"> & { waiting?: string })[] => {
		const waiting = waitingNotes(currentBot());
		const edited = new Set(waiting.map((w) => w.note));
		return [
			...waiting.map((w) => ({ id: w.note, title: w.title || t("notes.untitled"), excerpt: w.body.slice(0, 640), tags: w.tags, mtime: w.at, waiting: w.error ? t("notes.notSaved", { why: w.error }) : t("notes.waiting") })),
			...(loaded()?.notes ?? []).filter((n) => !edited.has(n.id)),
		];
	};
	const filtered = () => {
		const q = query().toLowerCase();
		return notes().filter((n) => !q || n.title.toLowerCase().includes(q) || n.excerpt.toLowerCase().includes(q) || n.tags.some((t) => t.toLowerCase().includes(q)));
	};
	const create = () => push({ name: "note" });
	return (
		<Page title={t("place.notes")} heading={() => <BotTitle place={t("place.notes")} />} grouped trailing={<IconButton icon="square-pen" label={t("notes.new")} onPress={create} testID="new-note" />} iosItems={[{ key: "new-note", symbol: "square.and.pencil", label: t("notes.new"), onPress: create }]} reads="notes" testID="notes">
			<If when={notes().length > 0}>
				<SearchField value={query()} onChange={query.set} placeholder={t("notes.search")} label={t("notes.search")} />
			</If>
			<If when={loaded()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
				<If when={loaded()?.failed == null || notes().length > 0} else={<LoadFailed title={t("notes.loadFailed")} why={loaded()?.failed ?? ""} onRetry={() => attempt.update((n) => n + 1)} />}>
					<If when={filtered().length > 0} else={<Empty icon="notebook" title={query() ? t("notes.noMatch") : t("notes.empty")} description={query() ? undefined : t("notes.emptyDetail", { bot: currentBotRecord()?.name ?? "Jarvis" })} action={<Button label={t("notes.new")} variant="primary" icon="square-pen" onPress={create} />} />}>
						<Group>
							<Each of={filtered()} key={(n) => n.id}>
								{(n, i) => <Row first={i() === 0} title={n().title} titleLines={1} detail={[n().waiting ?? ago(n().mtime), plainStart(withoutTitle(n().excerpt, n().title), 160)].filter(Boolean).join(" · ")} detailLines={pointer ? 1 : 2} action={n().tags[0] ? <Badge label={`#${n().tags[0]}`} /> : undefined} icon="file-text" chevron onPress={() => push({ name: "note", id: n().id })} />}
							</Each>
						</Group>
					</If>
				</If>
			</If>
		</Page>
	);
}

/** Unsaved note edits, each under its bot, kept in memory until the app quits. */
const drafts = new Map<string, { title: string; body: string; tags: string }>();

/** A note's text without a first heading that only says its title again, which the page shows by itself. */
const withoutTitle = (body: string, title: string) => {
	const heading = /^#[ \t]+(.+?)[ \t]*(?:\n+|$)/.exec(body);
	return heading?.[1] === title.trim() ? body.slice(heading[0].length) : body;
};

const splitTags = (tags: string) => tags.split(",").map((tag) => tag.trim()).filter(Boolean);

/** A note, read as Markdown or edited as its source. A new one, and one with unsaved edits, opens in the editor. */
export function NotePage(props: { id?: string }) {
	const key = untracked(() => `${currentBot()}/${props.id ?? "new"}`);
	const draftId = `n${Date.now().toString(36)}`;
	const title = signal(drafts.get(key)?.title ?? "");
	const body = signal(drafts.get(key)?.body ?? "");
	const tags = signal(drafts.get(key)?.tags ?? "");
	const version = signal<string | undefined>(undefined);
	const saving = signal(false);
	const loaded = signal(props.id === undefined);
	const failed = signal<string | null>(null);
	const editing = signal(props.id === undefined || drafts.has(key));
	/** The note as it was last saved: nothing to save until something differs from it. */
	const original = signal<string | null>(props.id ? null : JSON.stringify(["", "", ""]));
	const bot = untracked(currentBot);
	/** This note's edit, while it waits for the space. */
	const waiting = () => waitingNotes(bot).find((w) => w.note === props.id);
	const load = async () => {
		try {
			const note = untracked(waiting) ?? (await request<{ title: string; body: string; tags: string[]; version: string }>("note", { id: props.id }));
			const saved = { title: note.title, body: withoutTitle(note.body, note.title), tags: note.tags.join(", ") };
			batch(() => {
				original.set(JSON.stringify([saved.title, saved.body, saved.tags]));
				if (!drafts.has(key)) {
					title.set(saved.title);
					body.set(saved.body);
					tags.set(saved.tags);
				}
				version.set(note.version);
				loaded.set(true);
			});
		} catch (error) {
			failed.set(errorText(error));
		}
	};
	const again = () => {
		failed.set(null);
		void load();
	};
	if (props.id) void load();
	// A Mac's note that didn't load does once the Mac is back.
	effect(() => {
		if (timesReached() > 0) untracked(() => failed() && again());
	});
	const writing = noteFormat(body, body.set, editing);
	// The text scrolls at the page's full width, its lines in the column the title is in.
	const width = signal(0);
	const gutter = () => (pointer ? Math.max(28, (width() - 768) / 2 + 28) : 20);
	const changed = () => loaded() && original() !== null && JSON.stringify([title(), body(), tags()]) !== original();
	effect(() => {
		if (!loaded()) return;
		// Only what differs is a draft: opening a note and leaving it keeps nothing.
		if (changed()) drafts.set(key, { title: title(), body: body(), tags: tags() });
		else drafts.delete(key);
	});
	if (platform.desktop) keymap.bind("mod+s", () => void save());
	const save = async () => {
		if (!changed() || saving()) return;
		saving.set(true);
		try {
			const there = await saveOrWait({ bot, note: props.id ?? draftId, fresh: props.id === undefined, title: title(), body: body(), tags: splitTags(tags()), version: version() });
			drafts.delete(key);
			notesVersion.update((v) => v + 1);
			toast(there ? { title: t("common.saved") } : { title: t("notes.kept"), description: t("notes.keptDetail") });
			back();
		} catch (error) {
			toastError(t("notes.saveFailed"), errorText(error));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: t("notes.deleteTitle"),
			description: t("notes.deleteDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "delete", label: t("common.delete"), role: "destructive" },
			],
		});
		if (action !== "delete") return;
		try {
			const edit = untracked(waiting);
			// One the space never had is only here.
			if (!edit?.fresh) await request("note-delete", { id: props.id });
			if (edit) await takeOut(edit);
		} catch (error) {
			return void toastError(t("notes.deleteFailed"), errorText(error));
		}
		drafts.delete(key);
		notesVersion.update((v) => v + 1);
		back();
	};
	const changeable = () => loaded();
	return (
		<Page
			title={props.id ? t("notes.fallback") : t("notes.new")}
			scroll={false}
			reads={props.id && "note"}
			underHeader={!editing()}
			trailing={
				<If when={changeable()}>
					<View class="flex-row items-center gap-1">
						<If when={props.id}>
							<IconButton icon="trash-2" label={t("notes.delete")} onPress={() => void remove()} />
						</If>
						<IconButton icon={editing() ? "book-open" : "pencil"} label={editing() ? t("notes.read") : t("notes.edit")} onPress={() => editing.update((on) => !on)} testID="note-mode" />
						<If when={editing() || changed()}>
							<Button label={t("notes.save")} variant="primary" size="sm" loading={saving()} disabled={!changed()} onPress={() => void save()} testID="save-note" />
						</If>
					</View>
				</If>
			}
			iosItems={!changeable() ? [] : [
				editing() ? { key: "read", symbol: "book", label: t("notes.read"), onPress: () => editing.set(false) } : { key: "edit", symbol: "pencil", label: t("notes.edit"), onPress: () => editing.set(true) },
				...(editing() || changed() ? [{ key: "save", symbol: "checkmark", label: t("notes.save"), disabled: !changed() || saving(), onPress: () => void save() }] : []),
				...(props.id && !editing() ? [{ key: "delete", symbol: "trash", label: t("notes.delete"), onPress: () => void remove() }] : []),
			]}
			testID="note-page"
		>
			<If when={loaded()} else={
				<If when={failed()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
					<LoadFailed title={t("notes.openFailed")} why={failed() ?? ""} onRetry={again} />
				</If>
			}>
				<If when={editing()} else={<NoteReader title={title()} tags={splitTags(tags())} body={body()} />}>
					<View class="flex-1" style={pointer ? undefined : { paddingBottom: Math.max(safeArea().bottom, keyboardFrame().height), paddingLeft: safeArea().left, paddingRight: safeArea().right }} onLayout={({ bounds }) => width.set(bounds.size.width)} testID="note-editor">
						<View class={`w-full gap-3 self-center ${pointer ? "max-w-[768px] px-6 pt-2" : "px-4 pt-3"}`}>
							<TextArea label={t("notes.titleField")} textSize="title" value={title()} onChange={(v) => title.set(v.replace(/\n/g, " "))} placeholder={t("notes.untitled")} submitBehavior="submit" onSubmit={writing.focus} autoFocus={!props.id} testID="note-title" />
							<View class="flex-row items-center gap-1.5 px-1">
								<Icon name="tag" size={pointer ? 13 : 16} tone="muted" />
								<TextArea label={t("notes.tags")} value={tags()} onChange={(v) => tags.set(v.replace(/\n/g, " "))} placeholder={t("notes.tagsPlaceholder")} submitBehavior="submit" onSubmit={writing.focus} class="flex-1" />
							</View>
							<If when={pointer}>
								<FormatTools format={writing} />
							</If>
							<Separator quiet />
						</View>
						<TextArea {...writing.input} label={t("notes.text")} textSize="reading" value={body()} placeholder={t("notes.textPlaceholder")} scrolls={{ gutter: gutter() }} class="flex-1 pt-3" testID="note-body" />
						<If when={!pointer}>
							<FormatBar format={writing} />
						</If>
					</View>
				</If>
			</If>
		</Page>
	);
}

/** A note as it reads: its title, its tags and its text as Markdown. */
function NoteReader(props: { title: string; tags: string[]; body: string }) {
	return (
		<PageScroll>
			<View class="gap-3 px-1" testID="note-reader">
				<Text role="header" class={`font-semibold tracking-tight text-foreground ${pointer ? "text-xl" : "text-2xl"}`}>{props.title || t("notes.untitled")}</Text>
				<If when={props.tags.length > 0}>
					<View class="flex-row flex-wrap gap-1.5">
						<Each of={props.tags} key={(tag) => tag}>{(tag) => <Badge label={`#${tag()}`} />}</Each>
					</View>
				</If>
				<Separator quiet />
				<Markdown text={props.body} selectable />
			</View>
		</PageScroll>
	);
}

// ---- Search ---------------------------------------------------------------

/** The words of `text` a query matched, in the case they were written in. */
function foundIn(text: string, query: string): string {
	const at = text.toLowerCase().indexOf(query.trim().toLowerCase());
	return at < 0 ? query.trim() : text.slice(at, at + query.trim().length);
}

export function SearchPage() {
	const query = signal("");
	const debounced = signal("");
	let timer: ReturnType<typeof setTimeout> | undefined;
	const results = resource(debounced, (q) => (q.trim() ? searchThread(untracked(currentBot), q) : Promise.resolve([])));
	return (
		<Page title={t("place.search")} heading={() => <BotTitle place={t("place.search")} />} grouped testID="search">
			<SearchField
				value={query()}
				onChange={(v) => {
					query.set(v);
					clearTimeout(timer);
					timer = setTimeout(() => debounced.set(v), 300);
				}}
				placeholder={t("search.thread")}
				label={t("search.thread")}
				size="lg"
				autoFocus
			/>
			<If when={debounced().trim()} else={<Empty still icon="search" title={t("search.start")} description={t("search.emptyDetail")} />}>
				<If when={results()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
					{(list) => (
						<If when={list().length > 0} else={<Empty icon="search" title={t("search.empty")} description={t("search.emptyDetail")} />}>
							<Group>
								<Each of={list()} key={(r) => String(r.entryId)}>
									{(r, i) => (
										<Row
											first={i() === 0}
											// What you wrote is shown as you wrote it.
											title={r().role === "user" ? r().text : plainExcerpt(r().text)}
											titleLines={3}
											highlight={debounced()}
											detail={r().role === "user" ? t("search.you") : (currentBotRecord()?.name ?? "Jarvis")}
											icon={r().role === "user" ? "user-round" : "sparkles"}
											iconTone={r().role === "user" ? "muted" : "primary"}
											chevron
											onPress={() => push({ name: "message", citation: { entry: r().entryId, text: foundIn(r().text, debounced()) }, match: true })}
											testID={`result-${r().entryId}`}
										/>
									)}
								</Each>
							</Group>
						</If>
					)}
				</If>
				<If when={!spaceThere()}>
					<Text class="px-4 text-[13px] text-muted-foreground" testID="search-copy">{t("search.copy")}</Text>
				</If>
			</If>
		</Page>
	);
}

type Searched = { bot: Bot; found: Found[] };
/** A bot's Thread shows this many matches until all are asked for. */
const SHOWN = 3;

/** Search over every bot at once, from the phone's list: the bots by name, then what was said in each one's Thread. */
export function SearchAllPage() {
	const query = signal("");
	const debounced = signal("");
	let timer: ReturnType<typeof setTimeout> | undefined;
	const named = () => {
		const q = debounced().trim().toLowerCase();
		return q ? inOrder(spaceView()).filter((bot) => bot.name.toLowerCase().includes(q)) : [];
	};
	const results = resource(debounced, async (q) => {
		if (!q.trim()) return { q, threads: [] as Searched[], missed: [] as string[] };
		const missed: string[] = [];
		const threads = await Promise.all(
			untracked(() => inOrder(spaceView())).map(async (bot): Promise<Searched> => {
				const found = await searchThread(bot.id, q).catch(() => (missed.push(bot.name), []));
				return { bot, found };
			}),
		);
		return { q, threads: threads.filter((s) => s.found.length > 0), missed };
	});
	/** The results of the words typed: those of earlier ones never stand under them. */
	const current = () => (results()?.q === debounced() ? results() : undefined);
	const open = (s: Searched, r: Found) => {
		selectBot(s.bot.id);
		push({ name: "message", citation: { entry: r.entryId, text: foundIn(r.text, debounced()) }, match: true });
	};
	return (
		<Page title={t("place.search")} grouped testID="search-all-page">
			<SearchField
				value={query()}
				onChange={(v) => {
					query.set(v);
					clearTimeout(timer);
					timer = setTimeout(() => debounced.set(v), 300);
				}}
				placeholder={t("search.all")}
				label={t("search.all")}
				size="lg"
				autoFocus
			/>
			<If when={debounced().trim()} else={<Empty still icon="search" title={t("search.start")} description={t("search.allDetail")} />}>
				<If when={named().length > 0}>
					<Group title={t("bots.title")}>
						<Each of={named()} key={(b) => b.id}>
							{(b, i) => <Row first={i() === 0} title={b().name} detail={b().description || undefined} detailLines={1} avatar={avatarOf(b())} chevron onPress={() => showBot(b().id)} testID={`found-bot-${b().id}`} />}
						</Each>
					</Group>
				</If>
				<If when={current()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
					{(all) => (
						<>
							<Each of={all().threads} key={(s) => s.bot.id}>
								{(s) => {
									const every = signal(false);
									return (
										<Group title={s().bot.name}>
											<Each of={every() ? s().found : s().found.slice(0, SHOWN)} key={(r) => String(r.entryId)}>
												{(r, i) => (
													<Row
														first={i() === 0}
														title={r().role === "user" ? r().text : plainExcerpt(r().text)}
														titleLines={2}
														highlight={debounced()}
														detail={r().role === "user" ? t("search.you") : s().bot.name}
														avatar={avatarOf(s().bot)}
														chevron
														onPress={() => open(s(), r())}
														testID={`result-${s().bot.id}-${r().entryId}`}
													/>
												)}
											</Each>
											<If when={!every() && s().found.length > SHOWN}>
												<Row title={t("search.more", { count: s().found.length - SHOWN })} icon="chevron-down" lane="avatar" onPress={() => every.set(true)} testID={`more-${s().bot.id}`} />
											</If>
										</Group>
									);
								}}
							</Each>
							<If when={all().threads.length === 0 && named().length === 0}>
								<Empty icon="search" title={t("search.empty")} description={t("search.allDetail")} />
							</If>
							<If when={all().missed.length > 0}>
								<Text class="px-4 text-[13px] text-muted-foreground" testID="search-missed">{t("search.missed", { names: all().missed.join(t("list.separator")) })}</Text>
							</If>
						</>
					)}
				</If>
				<If when={!spaceThere()}>
					<Text class="px-4 text-[13px] text-muted-foreground" testID="search-copy">{t("search.copy")}</Text>
				</If>
			</If>
		</Page>
	);
}

export { Segmented };
