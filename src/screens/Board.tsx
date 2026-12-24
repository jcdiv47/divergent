// The Board (docs/DESIGN.md "The Board"): the pages you keep, as tiles you read and tick; under them the pages that
// aren't pinned. Edit turns the grid into a list to arrange, and + begins a new page in the Thread.

import { signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { appState, type Artifact, currentBotRecord, request, requestMove } from "../agent";
import { ArtifactBody, saysSummary } from "../components/ArtifactView";
import { BotTitle } from "../components/BotTitle";
import { headerMenu, Page } from "../components/Page";
import { errorText } from "../errors";
import { composerSeed, openArtifact, openPlace } from "../nav";
import { type Action, ActionMenu, Arrive, Button, Disclosure, Empty, Group, Icon, type IconName, IconButton, largeText, ObjectMenu, pointer, Pressable, Row, SearchField, Segmented, Spinner, toastError, transition } from "../ui";
import { artifactIcon } from "../components/look";

const continuous = { borderCurve: "continuous" } as const;

type Size = "small" | "medium" | "large";
const SIZES: Size[] = ["small", "medium", "large"];

/** Between tiles, and the least a column takes where there is room for more than two. */
const GAP = 12;
const COLUMN = 250;

/** With this many pages, finding one takes a search. */
const SEARCH_FROM = 8;

/** The kinds of page the bot has a blueprint for, by what each is for. */
const KINDS = [
	{ key: "checklist", icon: "list-checks", symbol: "checklist" },
	{ key: "habits", icon: "flame", symbol: "flame" },
	{ key: "log", icon: "chart-line", symbol: "chart.xyaxis.line" },
	{ key: "plan", icon: "calendar", symbol: "calendar" },
	{ key: "project", icon: "layout-grid", symbol: "rectangle.split.3x1" },
	{ key: "dashboard", icon: "gauge", symbol: "gauge.with.dots.needle.67percent" },
] as const satisfies readonly { key: string; icon: IconName; symbol: string }[];

const failed = (e: unknown) => toastError(t("artifact.actionFailed"), errorText(e));
/** A change of where pages stand, which the grid glides to. */
const place = (id: string, op: string, more: Record<string, unknown> = {}) => void requestMove("artifact", { id, op, ...more }).catch(failed);

/** Begins a request for a page in the composer: the bot makes it. */
function begin(kind: (typeof KINDS)[number]["key"]) {
	composerSeed.set({ text: t(`board.ask.${kind}`), at: Date.now() });
	openPlace("thread");
}

// ---- arranging ------------------------------------------------------------------

/** Dragging a page to another's place: where the pointer is over, and the move it makes when let go. */
function arranging(ids: () => string[], across: boolean) {
	const over = signal<{ id: string; after: boolean } | null>(null);
	const carried = (value: unknown) => (value as { page?: string } | null)?.page;
	return {
		over,
		/** What makes a page a place to drop another. */
		target: (id: string) => ({
			canDrop: (value: unknown) => carried(value) !== undefined && carried(value) !== id,
			onDragOver: (e: { x: number; y: number; width: number; height: number }) => over.set({ id, after: across ? e.x > e.width / 2 : e.y > e.height / 2 }),
			onDragLeave: () => over.set(null),
			onDrop: (e: { value: unknown; x: number; y: number; width: number; height: number }) => {
				const moved = carried(e.value)!;
				const from = ids().indexOf(moved);
				const slot = ids().indexOf(id) + ((across ? e.x > e.width / 2 : e.y > e.height / 2) ? 1 : 0);
				over.set(null);
				const to = slot > from ? slot - 1 : slot;
				if (from >= 0 && to !== from) place(moved, "move", { delta: to - from });
			},
		}),
	};
}

/** What follows the pointer while a page is dragged. */
function Carried(props: { artifact: Artifact }) {
	return (
		<View class="flex-row items-center gap-2 rounded-full border border-popover-border bg-popover px-3 py-1.5 shadow-lg shadow-shadow">
			<Icon name={artifactIcon(props.artifact.icon)} size={14} tone="primary" />
			<Text class="text-[13px] font-semibold text-popover-foreground">{props.artifact.title}</Text>
		</View>
	);
}

// ---- the grid -------------------------------------------------------------------

/** One pinned page. All of it opens the page but its controls, which work where they are. */
function Tile(props: { artifact: Artifact; first: boolean; last: boolean }) {
	const a = () => props.artifact;
	const size = () => a().pin?.size ?? "medium";
	const view = () => (size() === "large" ? "page" : "card");
	const summary = () => (a().error || saysSummary(view() === "page" ? (a().views.page ?? a().views.card) : a().views.card) ? "" : a().summary);
	const open = () => openArtifact(a().id);
	const actions = (): Action[] => [
		{
			id: "ask",
			label: t("artifact.ask"),
			icon: "message-circle",
			symbol: "bubble.left",
			onSelect: () => {
				composerSeed.set({ text: `[${a().title}](artifact:${a().id}) `, at: Date.now() });
				openPlace("thread");
			},
		},
		...SIZES.map((s, i) => ({ id: s, label: t(`board.${s}`), checked: size() === s, separated: i === 0, onSelect: () => place(a().id, "resize", { size: s }) })),
		{ id: "up", label: t("board.moveUp"), icon: "arrow-up", symbol: "arrow.up", separated: true, disabled: props.first, onSelect: () => place(a().id, "move", { delta: -1 }) },
		{ id: "down", label: t("board.moveDown"), icon: "arrow-down", symbol: "arrow.down", disabled: props.last, onSelect: () => place(a().id, "move", { delta: 1 }) },
		{ id: "unpin", label: t("artifact.unpin"), icon: "pin-off", symbol: "pin.slash", separated: true, onSelect: () => place(a().id, "unpin") },
		{ id: "archive", label: t("artifact.archive"), icon: "archive", symbol: "archivebox", onSelect: () => place(a().id, "archive") },
	];
	return (
		<ObjectMenu actions={actions()} class="flex-1">
			<View
				// Its head is the button for the keyboard and screen readers, which reach the controls under it too.
				accessible={false}
				focusable={false}
				onPress={open}
				dragValue={pointer ? { page: a().id } : undefined}
				dragPreview={pointer ? <Carried artifact={a()} /> : undefined}
				class={`flex-1 gap-2.5 overflow-hidden p-4 ${pointer ? "rounded-(--radius-md) bg-muted" : "rounded-(--radius-xl) bg-card"} ${transition.press} active:scale-98 motion-reduce:active:scale-100 data-dragging:opacity-40`}
				style={continuous}
				testID={`tile-${a().id}`}
			>
				<Pressable label={t("artifact.open", { title: a().title })} hint={a().summary} onPress={open} class="gap-0.5">
					<View class="flex-row items-center gap-1.5">
						<Icon name={artifactIcon(a().icon)} size={pointer ? 14 : 16} tone="primary" />
						<Text role="header" class={`flex-1 truncate font-semibold text-foreground ${pointer ? "text-[13px]" : "text-[15px]"}`}>{a().title}</Text>
					</View>
					<If when={summary()}>
						<Text class={`line-clamp-2 text-muted-foreground ${pointer ? "text-xs" : "text-[13px]"}`}>{summary()}</Text>
					</If>
				</Pressable>
				<ArtifactBody artifact={a()} view={view()} compact fill={view() === "card"} />
			</View>
		</ObjectMenu>
	);
}

function Grid(props: { pinned: Artifact[] }) {
	const width = signal(0);
	const columns = () => (largeText() && width() < 600 ? 1 : Math.max(2, Math.min(4, Math.floor((width() + GAP) / (COLUMN + GAP)))));
	const across = (size: Size) => (size === "large" ? "1 / -1" : `span ${Math.min(columns(), size === "small" ? 1 : 2)}`);
	const drag = arranging(() => props.pinned.map((a) => a.id), true);
	return (
		<View onLayout={({ bounds }) => width.set(bounds.size.width)} class="grid grid-flow-row-dense" style={{ gap: GAP, gridTemplateColumns: `repeat(${columns()}, minmax(0, 1fr))` }} testID="board-grid">
			<Each of={props.pinned} key={(a) => a.id}>
				{(a, i) => {
					const mark = () => (drag.over()?.id === a().id ? drag.over() : null);
					return (
						<View {...drag.target(a().id)} style={{ gridColumn: across(a().pin?.size ?? "medium") }}>
							<Tile artifact={a()} first={i() === 0} last={i() === props.pinned.length - 1} />
							<If when={mark()}>
								{(m) => <View class="absolute inset-y-1 w-0.5 rounded-full bg-primary" style={m().after ? { right: -GAP / 2 - 1 } : { left: -GAP / 2 - 1 }} />}
							</If>
						</View>
					);
				}}
			</Each>
		</View>
	);
}

// ---- the pages that aren't pinned -------------------------------------------------

/** A page in a list: it opens, and `action` is a button beside it, not in it, so each is a stop of its own. */
function PageRow(props: { artifact: Artifact; first: boolean; action?: "pin"; value?: string }) {
	const a = () => props.artifact;
	return (
		<View class={`flex-row items-center ${props.first ? "" : "border-t border-hairline"}`}>
			<View class="min-w-0 flex-1">
				<Row
					first
					title={a().title}
					detail={a().status === "archived" ? t("board.archivedDetail", { summary: a().summary }) : a().summary}
					detailLines={1}
					icon={artifactIcon(a().icon)}
					value={props.value}
					chevron={props.action === undefined}
					onPress={() => openArtifact(a().id)}
					testID={`page-${a().id}`}
				/>
			</View>
			<If when={props.action === "pin"}>
				<IconButton icon="pin" label={t("board.pinPage", { title: a().title })} tone="muted" size={pointer ? "sm" : "md"} class={pointer ? "mr-2" : "mr-1.5"} onPress={() => place(a().id, "pin")} testID={`pin-${a().id}`} />
			</If>
		</View>
	);
}

function Others(props: { pages: Artifact[]; archived: Artifact[]; hint: boolean }) {
	return (
		<View class={pointer ? "gap-3" : "gap-4"}>
			<If when={props.pages.length > 0}>
				<Group title={t("board.more")} note={props.hint ? t("board.pinHint") : undefined}>
					<Each of={props.pages} key={(a) => a.id}>{(a, i) => <PageRow artifact={a()} first={i() === 0} action="pin" />}</Each>
				</Group>
			</If>
			<If when={props.archived.length > 0}>
				<View class={pointer ? "px-1" : "px-4"}>
					<Disclosure title={t("board.archived")} detail={String(props.archived.length)} testID="board-archived">
						<View class={pointer ? "-mx-1" : "-mx-4"}>
							<Group>
								<Each of={props.archived} key={(a) => a.id}>{(a, i) => <PageRow artifact={a()} first={i() === 0} />}</Each>
							</Group>
						</View>
					</Disclosure>
				</View>
			</If>
		</View>
	);
}

// ---- editing ----------------------------------------------------------------------

/** The Board as a list to arrange: what is on it, in order, then what could be. */
function Arrange(props: { pinned: Artifact[]; pages: Artifact[] }) {
	const drag = arranging(() => props.pinned.map((a) => a.id), false);
	const row = `flex-row items-center gap-3 ${pointer ? "min-h-11 px-3" : "min-h-15 px-4 py-2"}`;
	const name = `min-w-0 flex-1 line-clamp-2 font-medium text-foreground ${pointer ? "text-[13px]" : "text-base"}`;
	return (
		<View class="gap-6">
			<Group title={t("board.onBoard")} note={props.pinned.length > 1 ? t("board.arrangeHint") : undefined} testID="board-edit">
				<If when={props.pinned.length > 0} else={<Row first title={t("board.nothingPinned")} />}>
					<Each of={props.pinned} key={(a) => a.id}>
						{(a, i) => {
							const mark = () => (drag.over()?.id === a().id ? drag.over() : null);
							return (
								<View {...drag.target(a().id)} class={`${row} ${i() === 0 ? "" : "border-t border-hairline"}`} testID={`edit-${a().id}`}>
									<IconButton icon="minus" label={t("board.unpinPage", { title: a().title })} variant="secondary" shape="round" size="sm" tone="destructive" tooltip={false} onPress={() => place(a().id, "unpin")} testID={`unpin-${a().id}`} />
									<View class={largeText() ? "min-w-0 flex-1 gap-2" : "min-w-0 flex-1 flex-row items-center gap-3"}>
										<Text class={largeText() ? name.replace("flex-1 ", "") : name}>{a().title}</Text>
										<Segmented
											label={t("board.sizeOf", { title: a().title })}
											options={SIZES.map((s) => ({ value: s, label: t(`board.short.${s}`), spoken: t(`board.${s}`) }))}
											value={a().pin?.size ?? "medium"}
											onChange={(s) => place(a().id, "resize", { size: s })}
											class={pointer ? "w-24" : largeText() ? "self-stretch" : "w-29"}
										/>
									</View>
									<View
										// A finger that rests here a moment takes the page; the menu of its tile moves it for the keyboard and screen readers.
										dragValue={{ page: a().id }}
										dragPreview={<Carried artifact={a()} />}
										delayLongPress={120}
										accessibilityElementsHidden
										class={`items-center justify-center data-dragging:opacity-40 ${pointer ? "size-7" : "-mr-2 size-11"}`}
										testID={`grip-${a().id}`}
									>
										<Icon name="grip-vertical" size={pointer ? 14 : 20} tone="faint" />
									</View>
									<If when={mark()}>
										{(m) => <View class="absolute right-3 left-3 h-0.5 rounded-full bg-primary" style={m().after ? { bottom: -1 } : { top: -1 }} />}
									</If>
								</View>
							);
						}}
					</Each>
				</If>
			</Group>
			<If when={props.pages.length > 0}>
				<Group title={t("board.more")}>
					<Each of={props.pages} key={(a) => a.id}>
						{(a, i) => (
							<View class={`${row} ${i() === 0 ? "" : "border-t border-hairline"}`}>
								<IconButton icon="plus" label={t("board.pinPage", { title: a().title })} variant="secondary" shape="round" size="sm" tone="primary" tooltip={false} onPress={() => place(a().id, "pin")} testID={`add-${a().id}`} />
								<Text class={name}>{a().title}</Text>
							</View>
						)}
					</Each>
				</Group>
			</If>
		</View>
	);
}

// ---- the page -----------------------------------------------------------------------

/** Nothing made yet: what there is to make. */
function FirstPage() {
	return (
		<View class="gap-2">
			<Empty icon="layout-grid" title={t("board.empty")} description={t("board.emptyDetail", { bot: currentBotRecord()?.name ?? "Jarvis" })} />
			<Group>
				<Each of={KINDS}>
					{(kind, i) => <Row first={i() === 0} icon={kind().icon} iconTone="primary" title={t(`board.kind.${kind().key}`)} detail={t(`board.for.${kind().key}`)} chevron onPress={() => begin(kind().key)} testID={`begin-${kind().key}`} />}
				</Each>
			</Group>
		</View>
	);
}

export function Board() {
	const query = signal("");
	const editing = signal(false);
	const artifacts = () => appState()?.artifacts ?? [];
	const latest = (list: Artifact[]) => [...list].sort((a, b) => b.updatedAt - a.updatedAt);
	const pinned = () => artifacts().filter((a) => a.pin && a.status === "active").sort((a, b) => a.pin!.order - b.pin!.order);
	const pages = () => latest(artifacts().filter((a) => !a.pin && a.status === "active"));
	const archived = () => latest(artifacts().filter((a) => a.status === "archived"));
	const words = () => query().trim().toLowerCase();
	const found = () => [...pinned(), ...pages(), ...archived()].filter((a) => a.title.toLowerCase().includes(words()) || a.summary.toLowerCase().includes(words()));
	const edit = (on: boolean) => {
		query.set("");
		editing.set(on);
	};
	const kinds = (): Action[] => KINDS.map((k) => ({ id: k.key, label: t(`board.kind.${k.key}`), icon: k.icon, symbol: k.symbol, onSelect: () => begin(k.key) }));
	const arrangeable = () => artifacts().some((a) => a.status === "active");
	const trailing = () => (
		<View class="flex-row items-center gap-1">
			<If when={arrangeable()}>
				<Button label={editing() ? t("common.done") : t("board.edit")} size="sm" variant={editing() ? "primary" : "ghost"} onPress={() => edit(!editing())} testID="board-edit-toggle" />
			</If>
			<If when={!editing()}>
				<ActionMenu label={t("board.new")} icon="plus" size="md" actions={kinds()} testID="board-new" />
			</If>
		</View>
	);
	const iosItems = (): import("nsh/types").HeaderItem[] =>
		editing()
			? [{ key: "done", systemItem: "done", label: t("common.done"), onPress: () => edit(false) }]
			: [{ ...headerMenu(t("board.new"), kinds()), key: "new", symbol: "plus" } as import("nsh/types").HeaderItem, ...(arrangeable() ? [{ key: "edit", label: t("board.edit"), onPress: () => edit(true) }] : [])];
	return (
		<Page title={t("place.board")} heading={() => <BotTitle place={t("place.board")} />} grouped wide trailing={trailing()} iosItems={iosItems()} testID="board">
			<If when={appState()} else={<View class="items-center py-12"><Spinner size={20} /></View>}>
				<If when={artifacts().length > 0} else={<FirstPage />}>
					<If when={!editing()} else={<Arrive from={0}><Arrange pinned={pinned()} pages={pages()} /></Arrive>}>
						<Arrive from={0} class="gap-6">
							<If when={artifacts().length >= SEARCH_FROM}>
								<SearchField value={query()} onChange={query.set} placeholder={t("board.search")} label={t("board.search")} />
							</If>
							<If
								when={words() === ""}
								else={
									<If when={found().length > 0} else={<Empty icon="search" title={t("board.noMatch")} />}>
										<Group>
											<Each of={found()} key={(a) => a.id}>{(a, i) => <PageRow artifact={a()} first={i() === 0} value={a().pin ? t("board.pinned") : undefined} />}</Each>
										</Group>
									</If>
								}
							>
								<If when={pinned().length > 0}>
									<Grid pinned={pinned()} />
								</If>
								<Others pages={pages()} archived={archived()} hint={pinned().length === 0} />
							</If>
						</Arrive>
					</If>
				</If>
			</If>
		</Page>
	);
}
