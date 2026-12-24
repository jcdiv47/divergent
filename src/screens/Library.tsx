// A bot's Library (docs/DESIGN.md "The Library"): what came out of its Thread in one list, the latest first. Its pages, its
// notes and the links said there, each openable, with a star for what you want at hand.

import { Clipboard, computed, openUrl, resource, signal, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { appState, currentBotRecord, currentHub, hubReached, request } from "../agent";
import { BotTitle } from "../components/BotTitle";
import { artifactIcon } from "../components/look";
import { Page } from "../components/Page";
import { errorText } from "../errors";
import { ago } from "../format";
import { openArtifact, push } from "../nav";
import { type Action, Button, Empty, Filters, Group, type IconName, IconButton, ObjectMenu, pointer, Row, SearchField, Spinner, toast, toastError } from "../ui";
import { type NoteSummary, notesVersion } from "./places";

type Link = { url: string; title?: string; at: number; entry: number; mine: boolean };
type Kind = "page" | "note" | "link";
/** `id` is what a star names (host.md "Client protocol"). */
type Item = { id: string; kind: Kind; title: string; detail: string; words: string; at: number; icon?: IconName; letter?: string; open: () => void; link?: Link };

const KINDS = ["all", "page", "note", "link", "starred"] as const;
type Shown = (typeof KINDS)[number];

/** As many rows at a time: a long Thread has hundreds of links. */
const PAGE = 60;
const DAY = 86_400_000;

/** A website's name, and an address without what every address has. */
const hostOf = (url: string) => /^https?:\/\/(?:www\.)?([^/?#:]+)/i.exec(url)?.[1]?.toLowerCase() ?? url;
const bare = (url: string) => url.replace(/^https?:\/\/(?:www\.)?/i, "").replace(/\/$/, "");

async function visit(url: string) {
	const { opened } = await openUrl(url).catch(() => ({ opened: false }));
	if (!opened) toastError(t("library.openFailed"), url);
}

/** What a request gave, or why it gave nothing: notes that don't load leave the pages and the links in the list. */
const settled = <T,>(asked: Promise<T>) => asked.then((value) => ({ value, failed: null }), (error) => ({ value: null, failed: errorText(error) }));

export function Library() {
	const query = signal("");
	const shown = signal<Shown>("all");
	const limit = signal(PAGE);
	const attempt = signal(0);
	const loaded = resource(
		// Again after a change to a note, when a Mac is back, and whenever the Thread moved: something may have been said or
		// made in it.
		() => `${notesVersion()}/${attempt()}/${currentHub() ? hubReached() : 0}/${currentBotRecord()?.at ?? 0}`,
		async () => {
			const [notes, said] = await Promise.all([settled(request<NoteSummary[]>("notes")), settled(request<{ links: Link[]; starred: string[] }>("library"))]);
			if (said.value) starred.set(said.value.starred);
			return { notes, said };
		},
	);
	const starred = signal<string[]>([]);
	const isStarred = (id: string) => starred().includes(id);
	const star = async (id: string) => {
		const on = !untracked(() => isStarred(id));
		const mark = (to: boolean) => starred.update((all) => (to ? [id, ...all.filter((other) => other !== id)] : all.filter((other) => other !== id)));
		mark(on);
		try {
			await request("library-star", { item: id, on });
		} catch (error) {
			mark(!on);
			toastError(t("library.starFailed"), errorText(error));
		}
	};
	const items = computed((): Item[] => {
		const pages = (appState()?.artifacts ?? []).filter((a) => a.status === "active").map((a): Item => ({ id: `page:${a.id}`, kind: "page", title: a.title, detail: t("library.of.page"), words: a.summary, at: a.updatedAt, icon: artifactIcon(a.icon), open: () => openArtifact(a.id) }));
		const notes = (loaded()?.notes.value ?? []).map((n): Item => ({ id: `note:${n.id}`, kind: "note", title: n.title, detail: t("library.of.note"), words: `${n.excerpt} ${n.tags.join(" ")}`, at: n.mtime, icon: "file-text", open: () => push({ name: "note", id: n.id }) }));
		const links = (loaded()?.said.value?.links ?? []).map((link): Item => {
			const host = hostOf(link.url);
			return { id: `link:${link.url}`, kind: "link", title: link.title ?? bare(link.url), detail: host, words: link.url, at: link.at, letter: host.slice(0, 1).toUpperCase(), open: () => void visit(link.url), link };
		});
		return [...pages, ...notes, ...links].sort((a, b) => b.at - a.at);
	});
	const found = computed(() => {
		const kind = shown();
		const words = query().trim().toLowerCase();
		return items().filter((i) => (kind === "all" || (kind === "starred" ? isStarred(i.id) : i.kind === kind)) && (!words || `${i.title}\n${i.words}`.toLowerCase().includes(words)));
	});
	const groups = () => {
		const now = Date.now();
		const listed = found().slice(0, limit());
		return [
			{ title: t("library.week"), list: listed.filter((i) => now - i.at < 7 * DAY) },
			{ title: t("library.month"), list: listed.filter((i) => now - i.at >= 7 * DAY && now - i.at < 30 * DAY) },
			{ title: t("library.earlier"), list: listed.filter((i) => now - i.at >= 30 * DAY) },
		].filter((g) => g.list.length > 0);
	};
	/** What of this kind didn't load. */
	const missing = () => {
		const { notes, said } = loaded() ?? {};
		return [...(notes?.failed && ["all", "note", "starred"].includes(shown()) ? [{ title: t("notes.loadFailed"), why: notes.failed }] : []), ...(said?.failed && ["all", "link", "starred"].includes(shown()) ? [{ title: t("library.linksFailed"), why: said.failed }] : [])];
	};
	const choose = (kind: Shown) => {
		shown.set(kind);
		limit.set(PAGE);
	};
	const nothing = () => (query().trim() ? "noMatch" : shown() === "starred" ? "noStars" : "empty");
	return (
		<Page title={t("place.library")} heading={() => <BotTitle place={t("place.library")} />} grouped testID="library">
			<View class="gap-3">
				<SearchField value={query()} onChange={query.set} placeholder={t("library.search")} label={t("library.search")} testID="library-search" />
				<Filters label={t("library.show")} options={KINDS.map((kind) => ({ value: kind, label: t(`library.kind.${kind}`) }))} value={shown()} onChange={choose} testID="library-kind" />
			</View>
			<If when={loaded() && appState()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
				<If when={missing().length > 0}>
					<Group testID="library-missing">
						<Each of={missing()}>{(m, i) => <Row first={i() === 0} icon="circle-alert" title={m().title} detail={m().why} action={i() === 0 ? <Button label={t("thread.tryAgain")} size="sm" onPress={() => attempt.update((n) => n + 1)} testID="library-retry" /> : undefined} />}</Each>
					</Group>
				</If>
				<If when={found().length > 0} else={<If when={missing().length === 0}><Empty still icon={nothing() === "noStars" ? "star" : nothing() === "noMatch" ? "search" : "library"} title={t(`library.${nothing()}`)} description={nothing() === "noMatch" ? undefined : t(`library.${nothing()}Detail` as "library.emptyDetail")} /></If>}>
					<Each of={groups()} key={(g) => g.title}>
						{(group) => (
							<Group title={group().title}>
								<Each of={group().list} key={(i) => i.id}>{(item, i) => <ItemRow item={item()} first={i() === 0} starred={isStarred(item().id)} onStar={() => void star(item().id)} />}</Each>
							</Group>
						)}
					</Each>
					<If when={found().length > limit()}>
						<Button label={t("library.more")} variant="ghost" size="sm" onPress={() => limit.update((n) => n + PAGE)} class="self-center" testID="library-more" />
					</If>
				</If>
			</If>
		</Page>
	);
}

/** One thing: it opens, and its star is a button beside it, not in it, so each is a stop of its own. */
function ItemRow(props: { item: Item; first: boolean; starred: boolean; onStar: () => void }) {
	const item = () => props.item;
	const starLabel = () => t(props.starred ? "library.unstar" : "library.star", { title: item().title });
	const actions = (): Action[] => {
		const link = item().link;
		return [
			{ id: "star", label: t(props.starred ? "library.removeStar" : "library.addStar"), icon: props.starred ? "star-filled" : "star", symbol: props.starred ? "star.slash" : "star", onSelect: props.onStar },
			...(link
				? ([
						{ id: "thread", label: t("library.inThread"), icon: "message-circle", symbol: "bubble.left", onSelect: () => push({ name: "message", citation: { entry: link.entry, text: link.url }, match: true }) },
						{ id: "copy", label: t("library.copy"), icon: "copy", symbol: "doc.on.doc", onSelect: () => void Clipboard.writeText(link.url).then(() => toast({ title: t("thread.copied") })) },
					] as Action[])
				: []),
		];
	};
	return (
		<ObjectMenu actions={actions()}>
			<View class={`flex-row items-center ${pointer ? "" : "bg-card"} ${props.first ? "" : "border-t border-hairline"}`}>
				<View class="min-w-0 flex-1">
					<Row first icon={item().icon} letter={item().letter} title={item().title} titleLines={1} detail={`${item().detail} · ${ago(item().at)}`} detailLines={1} onPress={item().open} testID={`library-${item().id}`} />
				</View>
				<IconButton icon={props.starred ? "star-filled" : "star"} label={starLabel()} tone={props.starred ? "primary" : "muted"} size={pointer ? "sm" : "md"} class={pointer ? "mr-2" : "mr-1.5"} onPress={props.onStar} testID={`star-${item().id}`} />
			</View>
		</ObjectMenu>
	);
}
