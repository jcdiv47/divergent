// The places beside the Thread (docs/architecture/app.md "Surfaces"): the Board, Tasks, Routines, Notes and Search,
// and the pages pushed from them.

import { AlertDialog } from "nsh/base";
import { effect, resource, signal, Text, View } from "nsh";
import { appState, type Artifact, currentBotRecord, request, type Routine, type Task } from "../agent";
import { ArtifactBody } from "../components/ArtifactView";
import { AnswerText } from "../components/thread";
import { Page } from "../components/Page";
import { ago, dayAndTime, elapsed } from "../format";
import { back, composerSeed, openArtifact, openPlace, push } from "../nav";
import { Badge, Button, Empty, Field, Group, Icon, type IconName, IconButton, Markdown, Menu, MenuItem, MenuSeparator, pointer, Row, SearchField, Segmented, Spinner, TextArea, toast, toastError } from "../ui";
import { icons } from "../ui/icons";

const continuous = { borderCurve: "continuous" } as const;

export function artifactIcon(icon: string): IconName {
	const alias: Record<string, IconName> = { list: "list-checks", grid: "layout-grid", chart: "chart-line", calendar: "calendar", flame: "flame" };
	return (alias[icon] ?? (icon in icons ? icon : "layout-grid")) as IconName;
}

// ---- Board ----------------------------------------------------------------

function Tile(props: { artifact: Artifact }) {
	const size = () => props.artifact.pin?.size ?? "medium";
	return (
		<View
			class={`gap-2.5 rounded-(--radius-lg) p-3.5 ${pointer ? "bg-muted" : "bg-card"} ${size() === "small" ? "min-w-[45%] flex-1" : "w-full"}`}
			style={continuous}
			testID={`tile-${props.artifact.id}`}
		>
			<View class="flex-row items-center gap-2">
				<View role="button" accessibilityLabel={`Open ${props.artifact.title}`} onPress={() => openArtifact(props.artifact.id)} class="flex-1 flex-row items-center gap-2">
					<Icon name={artifactIcon(props.artifact.icon)} size={16} tone="primary" />
					<Text class="flex-1 truncate text-[15px] font-semibold text-foreground">{props.artifact.title}</Text>
				</View>
				<Menu trigger={<IconButton icon="ellipsis" label={`${props.artifact.title} options`} size="sm" tone="muted" hasPopup />}>
					<MenuItem label="Small" checked={size() === "small"} onSelect={() => void request("artifact", { id: props.artifact.id, op: "resize", size: "small" })} />
					<MenuItem label="Medium" checked={size() === "medium"} onSelect={() => void request("artifact", { id: props.artifact.id, op: "resize", size: "medium" })} />
					<MenuItem label="Large" checked={size() === "large"} onSelect={() => void request("artifact", { id: props.artifact.id, op: "resize", size: "large" })} />
					<MenuSeparator />
					<MenuItem label="Move Up" onSelect={() => void request("artifact", { id: props.artifact.id, op: "move", delta: -1 })} />
					<MenuItem label="Move Down" onSelect={() => void request("artifact", { id: props.artifact.id, op: "move", delta: 1 })} />
					<MenuItem label="Unpin" onSelect={() => void request("artifact", { id: props.artifact.id, op: "unpin" })} />
					<MenuItem label="Archive" onSelect={() => void request("artifact", { id: props.artifact.id, op: "archive" })} />
				</Menu>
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
		<Page title="Board" grouped testID="board">
			<If when={appState()} else={<View class="items-center py-12"><Spinner size={20} /></View>}>
				<If
					when={artifacts().length > 0}
					else={<Empty icon="layout-grid" title="Nothing on the Board yet" description={`Ask ${currentBotRecord()?.name ?? "Jarvis"} to track, list or plan something: “Make a packing list for Tokyo”.`} />}
				>
					<If when={pinned().length > 0}>
						<View class="flex-row flex-wrap gap-3">
							<Each of={pinned()} key={(a) => a.id}>
								{(a) => <Tile artifact={a()} />}
							</Each>
						</View>
					</If>
					<Group title="All Artifacts">
						<View class={pointer ? "p-2" : "p-3"}>
							<SearchField value={query()} onChange={query.set} placeholder="Search artifacts" label="Search artifacts" />
						</View>
						<Each of={all()} key={(a) => a.id}>
							{(a) => (
								<Row
									title={a().title}
									detail={a().status === "archived" ? `Archived · ${a().summary}` : a().summary}
									icon={artifactIcon(a().icon)}
									value={a().pin ? "Pinned" : undefined}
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
			title: `Delete “${a.title}”?`,
			description: "This deletes it and its history for good.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "delete", label: "Delete", role: "destructive" },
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
	const more = () => (
		<Menu trigger={<IconButton icon="ellipsis" label="More" hasPopup testID="artifact-more" />}>
			<MenuItem label="Ask About This" onSelect={askAbout} />
			<MenuItem label={artifact()?.pin ? "Unpin" : "Pin"} onSelect={() => void request("artifact", { id: props.id, op: artifact()?.pin ? "unpin" : "pin" })} />
			<MenuItem label="History" onSelect={() => showHistory.update((v) => !v)} />
			<If when={artifact()?.tainted}>
				<MenuItem label="Trust Content" onSelect={() => void request("artifact", { id: props.id, op: "trust" })} />
			</If>
			<MenuItem label={artifact()?.status === "archived" ? "Restore" : "Archive"} onSelect={() => void request("artifact", { id: props.id, op: artifact()?.status === "archived" ? "restore" : "archive" })} />
			<MenuSeparator />
			<MenuItem label="Delete…" destructive onSelect={() => void remove()} />
		</Menu>
	);
	return (
		<Page title={artifact()?.title ?? "Artifact"} trailing={more()} testID="artifact-page">
			<If when={artifact()} else={<Empty icon="layout-grid" title="This artifact is gone" />}>
				{(a) => (
					<>
						<View class="gap-1">
							<Text class="text-sm text-muted-foreground">{a().summary}</Text>
							<If when={a().status === "archived"}>
								<Badge label="Archived" />
							</If>
						</View>
						<View class={`gap-3 rounded-(--radius-lg) p-4 ${pointer ? "bg-muted" : "bg-card"}`} style={continuous}>
							<ArtifactBody artifact={a()} view="page" />
						</View>
						<If when={showHistory()}>
							<Group title="History">
								<Each of={[...a().history].reverse()} key={(h) => String(h.rev)}>
									{(h) => (
										<Row
											title={h().what}
											detail={`${h().by} · ${dayAndTime(h().at)}`}
											action={h().rev !== a().rev ? <Button label="Undo" size="sm" onPress={() => void request("artifact", { id: props.id, op: "undo", rev: h().rev })} /> : undefined}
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

const STATUS_LABEL: Record<Task["status"], string> = {
	queued: "Queued",
	running: "Running",
	needs_decision: "Needs you",
	blocked: "Blocked",
	done: "Done",
	failed: "Failed",
	stopped: "Stopped",
};

function taskIcon(status: Task["status"]): IconName {
	return status === "done" ? "circle-check" : status === "failed" ? "circle-alert" : status === "stopped" ? "circle-stop" : status === "needs_decision" ? "circle-help" : status === "blocked" ? "octagon-x" : "loader";
}

export function Tasks() {
	const tasks = () => appState()?.tasks ?? [];
	const groups = (): { title: string; list: Task[] }[] => [
		{ title: "Waiting on You", list: tasks().filter((t) => t.status === "needs_decision") },
		{ title: "Blocked", list: tasks().filter((t) => t.status === "blocked") },
		{ title: "Running", list: tasks().filter((t) => t.status === "running" || t.status === "queued") },
		{ title: "Done", list: tasks().filter((t) => ["done", "failed", "stopped"].includes(t.status)) },
	];
	return (
		<Page title="Tasks" grouped testID="tasks">
			<If when={tasks().length > 0} else={<Empty icon="send" title="No tasks yet" description={`When ${currentBotRecord()?.name ?? "Jarvis"} hands work to a worker, it shows here.`} />}>
				<Each of={groups().filter((g) => g.list.length > 0)} key={(g) => g.title}>
					{(group) => (
						<Group title={group().title}>
							<Each of={group().list} key={(t) => t.id}>
								{(t, i) => (
									<Row
										first={i() === 0}
										title={t().title}
										detail={t().reports.length ? t().reports[t().reports.length - 1]!.summary : `${t().role} · ${ago(t().createdAt)}`}
										icon={taskIcon(t().status)}
										value={STATUS_LABEL[t().status]}
										chevron
										onPress={() => push({ name: "task", id: t().id })}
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

export function TaskDetail(props: { id: string }) {
	const task = () => appState()?.tasks.find((t) => t.id === props.id);
	const transcript = resource(
		() => props.id,
		(id) => request<unknown[]>("task-transcript", { id }),
	);
	return (
		<Page title={task()?.title ?? "Task"} testID="task-detail">
			<If when={task()} else={<Empty icon="send" title="This task is gone" />}>
				{(t) => (
					<>
						<View class="flex-row flex-wrap items-center gap-2">
							<Badge label={STATUS_LABEL[t().status]} tone={t().status === "done" ? "primary" : "neutral"} />
							<Text class="text-xs text-muted-foreground">{`${t().role} · ${t().tier} tier · started ${ago(t().createdAt)} · ${elapsed(t().updatedAt - t().createdAt)}`}</Text>
						</View>
						<If when={t().reports.length > 0}>
							<Group title="Result">
								<View class="gap-2 p-3">
									<Markdown text={t().reports[t().reports.length - 1]!.summary} />
									<If when={t().reports[t().reports.length - 1]!.result !== undefined}>
										<Text class="rounded-(--radius-sm) bg-fill p-2.5 font-mono text-xs text-foreground" style={continuous}>
											{JSON.stringify(t().reports[t().reports.length - 1]!.result, null, 2)}
										</Text>
									</If>
								</View>
							</Group>
						</If>
						<Group title="Brief">
							<View class="p-3">
								<Markdown text={t().brief} />
							</View>
						</Group>
						<If when={["running", "queued", "needs_decision", "blocked"].includes(t().status)}>
							<Button label="Review in Thread" icon="message-square" onPress={() => openPlace("thread")} class="self-start" />
						</If>
						<Group title="Worker transcript" note="Read-only. System messages are left out.">
							<View class="gap-3 p-3">
								<If when={transcript()} else={<Spinner size={16} />}>
									{(items) => (
										<Each of={items() as { kind: string; id: string; text?: string; steps?: { label: string }[] }[]} key={(i) => i.id}>
											{(item) => (
												<View class="gap-1">
													<Text class="text-xs font-medium text-muted-foreground">{item().kind === "user" ? "Brief" : item().kind === "answer" ? "Worker" : "Card"}</Text>
													<If when={item().steps && item().steps!.length > 0}>
														<Text class="text-xs text-muted-foreground">{item().steps!.map((s) => s.label).join(" · ")}</Text>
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
	const save = async () => {
		saving.set(true);
		try {
			await request("routine", { id: r().id, op: "edit", name: name(), ...(r().action.kind === "notify" ? { text: body() } : { instruction: body() }) });
			editing.set(false);
		} catch (error) {
			toastError("Couldn't save the routine", error instanceof Error ? error.message : String(error));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: `Delete “${r().name}”?`,
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "delete", label: "Delete", role: "destructive" },
			],
		});
		if (action === "delete") await request("routine", { id: r().id, op: "delete" });
	};
	return (
		<View class={`gap-2 ${pointer ? "px-3 py-2.5" : "px-4 py-3"} ${props.first ? "" : "border-t border-hairline"}`} testID={`routine-${r().id}`}>
			<View class="flex-row items-start gap-3">
				<Icon name={r().action.kind === "notify" ? "bell-ring" : "repeat"} size={pointer ? 16 : 20} tone="muted" />
				<View class="flex-1 gap-0.5">
					<Text class={`${pointer ? "text-[13px]" : "text-base"} font-medium text-foreground`}>{r().name}</Text>
					<Text class="text-xs text-muted-foreground">
						{`${r().schedule}${r().nextAt && r().status === "enabled" && r().trigger.kind !== "at" ? ` · Next ${dayAndTime(r().nextAt!)}` : ""}${r().lastOutcome ? ` · Last: ${r().lastOutcome}` : ""}`}
					</Text>
				</View>
				<Badge label={r().status === "enabled" ? "On" : r().status === "paused" ? "Paused" : "Draft"} tone={r().status === "enabled" ? "primary" : "neutral"} />
			</View>
			<If
				when={editing()}
				else={
					<View class="flex-row flex-wrap gap-2 pl-7">
						<If when={r().status === "draft"}>
							<Button label="Enable" variant="primary" size="sm" onPress={() => void request("routine", { id: r().id, op: "enable" })} />
						</If>
						<Button label={r().status === "paused" ? "Resume" : "Pause"} size="sm" onPress={() => void request("routine", { id: r().id, op: r().status === "paused" ? "resume" : "pause" })} />
						<Button label="Test Now" size="sm" onPress={() => void request("routine", { id: r().id, op: "test" }).then(() => toast({ title: "Running it now" }))} />
						<Button label="Edit" size="sm" onPress={() => editing.set(true)} />
						<Button label="Delete…" size="sm" variant="danger" onPress={() => void remove()} />
					</View>
				}
			>
				<View class="gap-2 pl-7">
					<Field label="Name" value={name()} onChange={name.set} />
					<TextArea label={r().action.kind === "notify" ? "Reminder text" : "Instructions"} value={body()} onChange={body.set} />
					<View class="flex-row gap-2">
						<Button label="Cancel" size="sm" onPress={() => editing.set(false)} />
						<Button label="Save" variant="primary" size="sm" loading={saving()} onPress={() => void save()} />
					</View>
				</View>
			</If>
		</View>
	);
}

export function Routines() {
	const routines = () => (appState()?.routines ?? []).filter((r) => r.status !== "done");
	return (
		<Page title="Routines" grouped testID="routines">
			<If when={routines().length > 0} else={<Empty icon="alarm-clock" title="No routines yet" description={"Ask for a reminder or a daily brief: “Every weekday at 8, tell me the weather.”"} />}>
				<Group title="Routines" note="Reminders fire on time. Other routines run while the app runs; a Mac with Keep Running runs them on time.">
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
		<Page title="Notes" grouped trailing={<IconButton icon="square-pen" label="New Note" onPress={() => push({ name: "note" })} testID="new-note" />} iosItems={[{ key: "new-note", symbol: "square.and.pencil", label: "New Note", onPress: () => push({ name: "note" }) }]} testID="notes">
			<SearchField value={query()} onChange={query.set} placeholder="Search notes" label="Search notes" />
			<If when={notes()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
				<If when={filtered().length > 0} else={<Empty icon="notebook" title={query() ? "No matching notes" : "No notes yet"} description="Notes are Markdown files in your vault. Jarvis saves research here too." action={<Button label="New Note" variant="primary" onPress={() => push({ name: "note" })} />} />}>
					<Group>
						<Each of={filtered()} key={(n) => n.id}>
							{(n, i) => <Row first={i() === 0} title={n().title} detail={n().excerpt || ago(n().mtime)} value={n().tags[0] ? `#${n().tags[0]}` : undefined} icon="file-text" chevron onPress={() => push({ name: "note", id: n().id })} />}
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
			if (!drafts.has(key)) {
				title.set(note.title);
				body.set(note.body.replace(/^#\s+.*\n+/, ""));
				tags.set(note.tags.join(", "));
			}
			version.set(note.version);
			loaded.set(true);
		}, (e) => toastError("Couldn't open the note", String(e?.message ?? e)));
	}
	effect(() => {
		if (loaded()) drafts.set(key, { title: title(), body: body(), tags: tags() });
	});
	const save = async () => {
		saving.set(true);
		try {
			await request("note-save", { id: props.id, draftId, title: title(), body: body(), tags: tags().split(",").map((t) => t.trim()).filter(Boolean), version: version() });
			drafts.delete(key);
			notesVersion.update((v) => v + 1);
			toast({ title: "Saved" });
			back();
		} catch (error) {
			toastError("Couldn't save", error instanceof Error ? error.message : String(error));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		if (!props.id) return back();
		const { action } = await AlertDialog.show({
			title: "Delete this note?",
			description: "The file is removed from your vault.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "delete", label: "Delete", role: "destructive" },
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
			title={props.id ? "Note" : "New Note"}
			trailing={
				<View class="flex-row items-center gap-1">
					<If when={props.id}>
						<IconButton icon="trash-2" label="Delete Note" onPress={() => void remove()} />
					</If>
					<Button label="Save Note" variant="primary" size="sm" loading={saving()} onPress={() => void save()} testID="save-note" />
				</View>
			}
			testID="note-editor"
		>
			<Field label="Title" value={title()} onChange={title.set} placeholder="Untitled" testID="note-title" />
			<Field label="Tags" value={tags()} onChange={tags.set} placeholder="travel, ideas" autoCapitalize="none" />
			<TextArea label="Text" value={body()} onChange={body.set} placeholder="Write in Markdown…" testID="note-body" />
		</Page>
	);
}

// ---- Search ---------------------------------------------------------------

export function SearchPage() {
	const query = signal("");
	const debounced = signal("");
	let timer: ReturnType<typeof setTimeout> | undefined;
	const results = resource(debounced, (q) => (q.trim() ? request<{ entryId: number; text: string; role: string }[]>("search", { query: q }) : Promise.resolve([])));
	return (
		<Page title="Search" testID="search">
			<SearchField
				value={query()}
				onChange={(v) => {
					query.set(v);
					clearTimeout(timer);
					timer = setTimeout(() => debounced.set(v), 300);
				}}
				placeholder="Search this Thread"
				label="Search this Thread"
				size="lg"
				autoFocus
			/>
			<If when={debounced().trim()}>
				<If when={results()} else={<Spinner size={16} />}>
					{(list) => (
						<If when={list().length > 0} else={<Empty icon="search" title="No matches" description="Search looks at messages and answers in this Thread." />}>
							<Group>
								<Each of={list()} key={(r) => String(r.entryId)}>
									{(r, i) => <Row first={i() === 0} title={r().text} detail={r().role === "user" ? "You" : (currentBotRecord()?.name ?? "Jarvis")} icon={r().role === "user" ? "user-round" : "sparkles"} />}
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
