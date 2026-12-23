// The places beside the Thread (docs/architecture/app.md "Surfaces"): the Board, Tasks, Routines, Notes and Search,
// and the pages pushed from them.

import { AlertDialog } from "nsh/base";
import { effect, type InputRef, keymap, platform, resource, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { appState, type Artifact, currentBotRecord, request, requestMove, type Routine, type Task } from "../agent";
import { errorText } from "../errors";
import { ArtifactBody } from "../components/ArtifactView";
import { AnswerText, TASK_TONE } from "../components/thread";
import { headerMenu, Page } from "../components/Page";
import { ago, dayAndTime, elapsed, sentence } from "../format";
import { back, composerSeed, openArtifact, openPlace, push } from "../nav";
import { type Said, say } from "../said";
import { type Action, ActionMenu, Badge, Button, Empty, Field, gliding, Group, Icon, type IconName, IconButton, KeyValue, Markdown, pointer, Pressable, Row, SearchField, Segmented, Separator, Spinner, Switch, TextArea, toast, toastError } from "../ui";
import { icons } from "../ui/icons";
import { TIERS } from "./ModelTier";

const continuous = { borderCurve: "continuous" } as const;

export function artifactIcon(icon: string): IconName {
	const alias: Record<string, IconName> = { list: "list-checks", grid: "layout-grid", chart: "chart-line", calendar: "calendar", flame: "flame" };
	return (alias[icon] ?? (icon in icons ? icon : "layout-grid")) as IconName;
}

// ---- Board ----------------------------------------------------------------

function Tile(props: { artifact: Artifact }) {
	const size = () => props.artifact.pin?.size ?? "medium";
	const change = (op: string, more: Record<string, unknown> = {}) => () => void requestMove("artifact", { id: props.artifact.id, op, ...more }).catch((e) => toastError(t("artifact.actionFailed"), errorText(e)));
	const actions = (): Action[] => [
		...(["small", "medium", "large"] as const).map((s) => ({ id: s, label: t(`board.${s}`), checked: size() === s, onSelect: change("resize", { size: s }) })),
		{ id: "up", label: t("board.moveUp"), icon: "arrow-up", symbol: "arrow.up", separated: true, onSelect: change("move", { delta: -1 }) },
		{ id: "down", label: t("board.moveDown"), icon: "arrow-down", symbol: "arrow.down", onSelect: change("move", { delta: 1 }) },
		{ id: "unpin", label: t("artifact.unpin"), icon: "pin-off", symbol: "pin.slash", separated: true, onSelect: change("unpin") },
		{ id: "archive", label: t("artifact.archive"), icon: "archive", symbol: "archivebox", onSelect: change("archive") },
	];
	return (
		<View
			class={`gap-2.5 overflow-hidden rounded-(--radius-lg) p-3.5 ${pointer ? "bg-muted" : "bg-card"} ${size() === "small" ? "min-w-[45%] flex-1" : "w-full"}`}
			style={continuous}
			testID={`tile-${props.artifact.id}`}
		>
			<View class="flex-row items-center gap-2">
				<Pressable label={t("artifact.open", { title: props.artifact.title })} onPress={() => openArtifact(props.artifact.id)} class="min-h-7 flex-1 flex-row items-center gap-2">
					<Icon name={artifactIcon(props.artifact.icon)} size={16} tone="primary" />
					<Text role="header" class="flex-1 truncate text-[15px] font-semibold text-foreground">{props.artifact.title}</Text>
				</Pressable>
				<ActionMenu label={t("artifact.options", { title: props.artifact.title })} actions={actions()} class={pointer ? "" : "-my-2 -mr-2"} />
			</View>
			<Text class="text-xs text-muted-foreground">{props.artifact.summary}</Text>
			<ArtifactBody artifact={props.artifact} view={size() === "large" ? "page" : "card"} compact />
		</View>
	);
}

export function Board() {
	const query = signal("");
	const artifacts = () => appState()?.artifacts ?? [];
	const pinned = () => artifacts().filter((a) => a.pin && a.status === "active").sort((a, b) => a.pin!.order - b.pin!.order);
	const all = () => {
		const q = query().toLowerCase();
		return artifacts()
			.filter((a) => !q || a.title.toLowerCase().includes(q) || a.summary.toLowerCase().includes(q))
			.sort((a, b) => (a.status === b.status ? b.updatedAt - a.updatedAt : a.status === "archived" ? 1 : -1));
	};
	return (
		<Page title={t("place.board")} grouped testID="board">
			<If when={appState()} else={<View class="items-center py-12"><Spinner size={20} /></View>}>
				<If
					when={artifacts().length > 0}
					else={<Empty icon="layout-grid" title={t("board.empty")} description={t("board.emptyDetail", { bot: currentBotRecord()?.name ?? "Jarvis" })} />}
				>
					<If when={pinned().length > 0}>
						<View class="flex-row flex-wrap gap-3">
							<Each of={pinned()} key={(a) => a.id}>
								{(a) => <Tile artifact={a()} />}
							</Each>
						</View>
					</If>
					<Group title={t("board.all")}>
						<View class={pointer ? "p-2" : "p-3"}>
							<SearchField value={query()} onChange={query.set} placeholder={t("board.search")} label={t("board.search")} />
						</View>
						<Each of={all()} key={(a) => a.id}>
							{(a) => (
								<Row
									title={a().title}
									detail={a().status === "archived" ? t("board.archivedDetail", { summary: a().summary }) : a().summary}
									icon={artifactIcon(a().icon)}
									value={a().pin ? t("board.pinned") : undefined}
									chevron
									onPress={() => openArtifact(a().id)}
								/>
							)}
						</Each>
					</Group>
				</If>
			</If>
		</Page>
	);
}

export function ArtifactPage(props: { id: string }) {
	const artifact = () => appState()?.artifacts.find((a) => a.id === props.id);
	const showHistory = signal(false);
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
		artifact()?.pin
			? { id: "pin", label: t("artifact.unpin"), icon: "pin-off", symbol: "pin.slash", onSelect: change("unpin") }
			: { id: "pin", label: t("artifact.pin"), icon: "pin", symbol: "pin", onSelect: change("pin") },
		{ id: "history", label: showHistory() ? t("artifact.hideHistory") : t("artifact.history"), icon: "history", symbol: "clock.arrow.circlepath", onSelect: () => gliding(() => showHistory.update((v) => !v)) },
		...(artifact()?.tainted ? [{ id: "trust", label: t("artifact.trust"), icon: "shield-check", symbol: "checkmark.shield", onSelect: change("trust") } as const] : []),
		artifact()?.status === "archived"
			? { id: "archive", label: t("artifact.restore"), icon: "archive-restore", symbol: "arrow.uturn.backward", onSelect: change("restore") }
			: { id: "archive", label: t("artifact.archive"), icon: "archive", symbol: "archivebox", onSelect: change("archive") },
		{ id: "delete", label: t("common.deleteAsk"), icon: "trash-2", symbol: "trash", destructive: true, separated: true, onSelect: () => void remove() },
	];
	const more = () => <ActionMenu label={t("artifact.more")} actions={actions()} size="md" testID="artifact-more" />;
	return (
		<Page title={artifact()?.title ?? t("artifact.fallback")} trailing={more()} iosItems={artifact() ? [headerMenu(t("artifact.more"), actions())] : undefined} testID="artifact-page">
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
							<ArtifactBody artifact={a()} view="page" />
						</View>
						<If when={showHistory()}>
							<Group title={t("artifact.history")}>
								<Each of={[...a().history].reverse()} key={(h) => String(h.rev)}>
									{(h, i) => (
										<Row
											first={i() === 0}
											title={say(h().what)}
											detail={`${say(h().by)} · ${dayAndTime(h().at)}`}
											action={h().rev !== a().rev ? <Button label={t("common.undo")} size="sm" onPress={() => void requestMove("artifact", { id: props.id, op: "undo", rev: h().rev })} /> : undefined}
										/>
									)}
								</Each>
							</Group>
						</If>
					</>
				)}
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
		<Page title={t("place.tasks")} grouped testID="tasks">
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
		<Page title={t("place.routines")} grouped testID="routines">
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

type NoteSummary = { id: string; title: string; tags: string[]; mtime: number; excerpt: string; version: string };

export const notesVersion = signal(0);

export function Notes() {
	const query = signal("");
	const notes = resource(
		() => notesVersion() + 1,
		() => request<NoteSummary[]>("notes"),
	);
	const filtered = () => {
		const q = query().toLowerCase();
		return (notes() ?? []).filter((n) => !q || n.title.toLowerCase().includes(q) || n.excerpt.toLowerCase().includes(q) || n.tags.some((t) => t.toLowerCase().includes(q)));
	};
	return (
		<Page title={t("place.notes")} grouped trailing={<IconButton icon="square-pen" label={t("notes.new")} onPress={() => push({ name: "note" })} testID="new-note" />} iosItems={[{ key: "new-note", symbol: "square.and.pencil", label: t("notes.new"), onPress: () => push({ name: "note" }) }]} testID="notes">
			<If when={(notes()?.length ?? 0) > 0}>
				<SearchField value={query()} onChange={query.set} placeholder={t("notes.search")} label={t("notes.search")} />
			</If>
			<If when={notes()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
				<If when={filtered().length > 0} else={<Empty icon="notebook" title={query() ? t("notes.noMatch") : t("notes.empty")} description={query() ? undefined : t("notes.emptyDetail")} action={<Button label={t("notes.new")} variant="primary" icon="square-pen" onPress={() => push({ name: "note" })} />} />}>
					<Group>
						<Each of={filtered()} key={(n) => n.id}>
							{(n, i) => <Row first={i() === 0} title={n().title} titleLines={1} detail={[ago(n().mtime), n().excerpt].filter(Boolean).join(" · ")} detailLines={pointer ? 1 : 2} action={n().tags[0] ? <Badge label={`#${n().tags[0]}`} /> : undefined} icon="file-text" chevron onPress={() => push({ name: "note", id: n().id })} />}
						</Each>
					</Group>
				</If>
			</If>
		</Page>
	);
}

/** Unsaved note edits, kept in memory until the app quits. */
const drafts = new Map<string, { title: string; body: string; tags: string }>();

export function NoteEditor(props: { id?: string }) {
	const key = props.id ?? "new";
	const draftId = `n${Date.now().toString(36)}`;
	const title = signal(drafts.get(key)?.title ?? "");
	const body = signal(drafts.get(key)?.body ?? "");
	const tags = signal(drafts.get(key)?.tags ?? "");
	const version = signal<string | undefined>(undefined);
	const saving = signal(false);
	const loaded = signal(props.id === undefined);
	if (props.id) {
		void request<{ title: string; body: string; tags: string[]; version: string }>("note", { id: props.id }).then((note) => {
			const saved = { title: note.title, body: note.body.replace(/^#\s+.*\n+/, ""), tags: note.tags.join(", ") };
			original.set(JSON.stringify([saved.title, saved.body, saved.tags]));
			if (!drafts.has(key)) {
				title.set(saved.title);
				body.set(saved.body);
				tags.set(saved.tags);
			}
			version.set(note.version);
			loaded.set(true);
		}, (e) => toastError(t("notes.openFailed"), errorText(e)));
	}
	let text: InputRef | undefined;
	/** The note as it was last saved: nothing to save until something differs from it. */
	const original = signal<string | null>(props.id ? null : JSON.stringify(["", "", ""]));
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
			await request("note-save", { id: props.id, draftId, title: title(), body: body(), tags: tags().split(",").map((t) => t.trim()).filter(Boolean), version: version() });
			drafts.delete(key);
			notesVersion.update((v) => v + 1);
			toast({ title: t("common.saved") });
			back();
		} catch (error) {
			toastError(t("notes.saveFailed"), errorText(error));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		if (!props.id) return back();
		const { action } = await AlertDialog.show({
			title: t("notes.deleteTitle"),
			description: t("notes.deleteDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "delete", label: t("common.delete"), role: "destructive" },
			],
		});
		if (action !== "delete") return;
		await request("note-delete", { id: props.id });
		drafts.delete(key);
		notesVersion.update((v) => v + 1);
		back();
	};
	return (
		<Page
			title={props.id ? t("notes.fallback") : t("notes.new")}
			trailing={
				<View class="flex-row items-center gap-1">
					<If when={props.id}>
						<IconButton icon="trash-2" label={t("notes.delete")} onPress={() => void remove()} />
					</If>
					<Button label={t("notes.save")} variant="primary" size="sm" loading={saving()} disabled={!changed()} onPress={() => void save()} testID="save-note" />
				</View>
			}
			iosItems={[
				{ key: "save", symbol: "checkmark", label: t("notes.save"), disabled: !changed() || saving(), onPress: () => void save() },
				...(props.id ? [{ key: "delete", symbol: "trash", label: t("notes.delete"), onPress: () => void remove() }] : []),
			]}
			testID="note-editor"
		>
			<View class="gap-3">
				<TextArea label={t("notes.titleField")} textSize="title" value={title()} onChange={(v) => title.set(v.replace(/\n/g, " "))} placeholder={t("notes.untitled")} submitBehavior="submit" onSubmit={() => text?.focus()} autoFocus={!props.id} testID="note-title" />
				<View class="flex-row items-center gap-1.5 px-1">
					<Icon name="tag" size={pointer ? 13 : 16} tone="muted" />
					<TextArea label={t("notes.tags")} value={tags()} onChange={(v) => tags.set(v.replace(/\n/g, " "))} placeholder={t("notes.tagsPlaceholder")} submitBehavior="submit" onSubmit={() => text?.focus()} class="flex-1" />
				</View>
				<Separator quiet />
				<TextArea ref={(input) => (text = input)} label={t("notes.text")} textSize="reading" value={body()} onChange={body.set} placeholder={t("notes.textPlaceholder")} class="min-h-96" testID="note-body" />
			</View>
		</Page>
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
	const results = resource(debounced, (q) => (q.trim() ? request<{ entryId: number; text: string; role: string }[]>("search", { query: q }) : Promise.resolve([])));
	return (
		<Page title={t("place.search")} grouped testID="search">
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
			<If when={debounced().trim()} else={<Empty icon="search" title={t("search.start")} description={t("search.emptyDetail")} />}>
				<If when={results()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
					{(list) => (
						<If when={list().length > 0} else={<Empty icon="search" title={t("search.empty")} description={t("search.emptyDetail")} />}>
							<Group>
								<Each of={list()} key={(r) => String(r.entryId)}>
									{(r, i) => (
										<Row
											first={i() === 0}
											title={r().text}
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
			</If>
		</Page>
	);
}

export { Segmented };
