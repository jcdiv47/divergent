// Search (docs/DESIGN.md "Search"): everything of every bot in one list, the newest first. On a phone it opens from the
// header of the list of bots, with its field over the results on glass, and the bots of
// late under it until something is typed; on the Mac and a wide iPad it is the sidebar's first row.

import { cleanup, createMotion, effect, keyboardFrame, List, platform, reduceMotion, safeArea, signal, Text, untracked, View } from "nsh";
import { NavPage } from "nsh/base";
import { t } from "nsh/i18n";
import { spaceThere, spaceView } from "../agent";
import { artifactIcon, avatarOf } from "../components/look";
import { Page } from "../components/Page";
import { errorText } from "../errors";
import { around, listTime } from "../format";
import { back, openFound, searchAsked, wide } from "../nav";
import { say } from "../said";
import { aroundMatch, createSearch, type Hit, recentBots } from "../search";
import { duration, ease } from "../ui/motion";
import { Button, type InputRef, Spinner } from "nsh-ui";
import { EmptyState, GlassBar, IconButton, pointer, ResultRow, ScrollEdge, SearchField, StandingContext, toastError } from "../ui";

/** The phone's field and the space above and under it. On iOS it is centered where the header's buttons were (44 points,
 * right under the status bar), so the magnifying glass stays in its place as the page fades in. */
const BAR = { above: platform.os === "ios" ? -2 : 8, height: 48, gap: 8 } as const;
const COLUMN = "w-full max-w-[720px] self-center";

/** The words of `text` a query matched, in the case they were written in. */
function foundIn(text: string, query: string): string {
	const at = text.toLowerCase().indexOf(query.trim().toLowerCase());
	return at < 0 ? query.trim() : text.slice(at, at + query.trim().length);
}

/** The icons of what isn't a bot nor said by one; a page has its own. */
const ICONS = { room: "users", routine: "alarm-clock", task: "send", note: "file-text" } as const;

/** What a row says. Where the name matched, the line says what the thing is and whose; else it has the words around the
 * match, after whose it is. */
function wordsOf(hit: Hit, query: string): { title: string; line: string } {
	const line = (bot: string, about: string) => (hit.text === undefined ? [about, bot] : [bot, aroundMatch(hit.text, query)]).join(" · ");
	switch (hit.kind) {
		case "bot":
			return { title: hit.bot.name, line: hit.bot.description || t("search.kind.bot") };
		case "room":
			return { title: hit.room.name, line: hit.room.members.map((m) => say(m.name)).join(t("list.separator")) };
		case "routine":
			return { title: hit.routine.name, line: line(hit.bot.name, say(hit.routine.schedule)) };
		case "task":
			return { title: hit.task.title, line: line(hit.bot.name, t(`task.status.${hit.task.status}`)) };
		case "note":
			return { title: hit.note.title || t("notes.untitled"), line: line(hit.bot.name, t("search.kind.note")) };
		case "page":
			return { title: hit.page.title, line: line(hit.bot.name, t("search.kind.page")) };
		case "message":
			// What you wrote is shown as you wrote it.
			return hit.found.role === "user"
				? { title: t("search.toBot", { bot: hit.bot.name }), line: around(hit.found.text, query) }
				: { title: t("search.toYou", { bot: hit.bot.name }), line: aroundMatch(hit.found.text, query) };
	}
}

/** Opens it where it lives, above the results. */
function open(hit: Hit, query: string) {
	switch (hit.kind) {
		case "bot":
			return openFound(hit.bot.id, "thread");
		case "room":
			return openFound(undefined, { name: "room", id: hit.room.id });
		case "routine":
			return openFound(hit.bot.id, { name: "routines", id: hit.routine.id });
		case "task":
			return openFound(hit.bot.id, { name: "task", id: hit.task.id });
		case "note":
			return openFound(hit.bot.id, { name: "note", id: hit.note.id });
		case "page":
			return openFound(hit.bot.id, { name: "artifact", id: hit.page.id });
		case "message":
			return openFound(hit.bot.id, { name: "message", citation: { entry: hit.found.entryId, text: foundIn(hit.found.text, query) }, match: true });
	}
}

function Result(props: { hit: Hit; query: string }) {
	const hit = () => props.hit;
	const words = () => wordsOf(hit(), props.query);
	/** Offered before anything is typed: its name says enough. */
	const recent = () => !props.query.trim();
	const icon = () => {
		const h = hit();
		return h.kind === "bot" || h.kind === "message" ? undefined : h.kind === "page" ? artifactIcon(h.page.icon) : ICONS[h.kind];
	};
	const avatar = () => {
		const h = hit();
		return h.kind === "room" ? undefined : avatarOf(h.bot);
	};
	const time = () => (hit().at === undefined ? undefined : listTime(hit().at!));
	/** A message says by itself what it is. */
	const kind = () => {
		const h = hit();
		return h.kind === "message" ? undefined : t(`search.kind.${h.kind}`);
	};
	return (
		<ResultRow
			title={words().title}
			line={recent() ? undefined : words().line}
			mark={props.query}
			marks={hit().text === undefined ? "title" : "line"}
			time={recent() ? undefined : time()}
			icon={icon()}
			avatar={avatar()}
			label={(recent() ? [words().title] : [...new Set([kind(), words().title, words().line, time()])]).filter(Boolean).join(t("list.separator"))}
			onPress={() => open(hit(), props.query)}
			testID={`result-${hit().key}`}
		/>
	);
}

export function SearchPage() {
	const query = signal("");
	const phone = !untracked(wide);
	const { results, showLate, showOlder } = createSearch(query);
	const looking = signal(false);
	let field: InputRef | undefined;

	/** The sidebar has every bot beside the page; a phone offers them here. */
	const recent = () => (phone && !query().trim() ? recentBots(spaceView()) : []);
	// Asked for again while it shows (⌘F): the words are there to be typed over.
	let asked = untracked(searchAsked);
	effect(() => {
		const now = searchAsked();
		if (now === asked) return;
		asked = now;
		untracked(() => {
			field?.focus();
			field?.setSelection(0, query().length);
		});
	});
	const older = async () => {
		looking.set(true);
		try {
			await showOlder();
		} catch (error) {
			toastError(t("search.olderFailed"), errorText(error));
		} finally {
			looking.set(false);
		}
	};

	const input = (bare: boolean) => (
		<SearchField ref={(node) => (field = node)} value={query()} onChange={(words) => query.set(words)} placeholder={t("search.field")} label={t("search.field")} size={bare ? "md" : "lg"} bare={bare} autoFocus class={bare ? "min-w-0 flex-1" : ""} testID="search-field" />
	);
	/** Over the results: they are what this device has. */
	const Copy = () => (
		<If when={query().trim() && !spaceThere()}>
			<Text class={`${COLUMN} px-2.5 pb-2 text-[13px] text-muted-foreground`} testID="search-copy">{t("search.copy")}</Text>
		</If>
	);
	const Foot = () => (
		<View class={`${COLUMN} items-center gap-3 pt-2`}>
			<If when={query().trim()} else={<If when={recent().length === 0}><EmptyState still icon="search" title={t("search.start")} description={t("search.startDetail")} /></If>}>
				<If when={results().ready} else={<View class="py-6"><Spinner class="size-4.5 text-muted-foreground" accessibilityLabel={t("search.searching")} /></View>}>
					<If when={results().hits.length === 0 && !results().late && results().waiting.length === 0}>
						<EmptyState icon="search" title={t("search.empty")} description={t("search.startDetail")} />
					</If>
					<If when={results().late}>
						<Button variant="secondary" size="sm" onPress={showLate} testID="search-late">{t("search.late")}</Button>
					</If>
					<If when={results().waiting.length > 0}>
						<View class="flex-row items-center gap-2 px-2.5 py-2">
							<Spinner class="size-3.5 text-muted-foreground" />
							<Text class="shrink text-[13px] text-muted-foreground" testID="search-waiting">{t("search.waiting", { names: results().waiting.join(t("list.separator")) })}</Text>
						</View>
					</If>
					<If when={results().older}>
						<Button variant="secondary" size="sm" loading={looking()} onPress={() => void older()} testID="search-older">{t("search.older")}</Button>
					</If>
				</If>
				<If when={results().missed.length > 0}>
					<Text class="px-2.5 text-center text-[13px] text-muted-foreground" testID="search-missed">{t("search.missed", { names: results().missed.join(t("list.separator")) })}</Text>
				</If>
			</If>
		</View>
	);
	const list = (top: () => number) => (
		<List
			each={query().trim() ? results().hits : recent()}
			keyExtractor={(hit) => hit.key}
			estimatedItemSize={pointer ? 52 : 68}
			header={() => (
				<>
					<Copy />
					<If when={recent().length > 0}>
						<Text role="header" class={`${COLUMN} px-2.5 pt-2 pb-1 text-[13px] font-semibold text-muted-foreground`}>{t("search.recent")}</Text>
					</If>
				</>
			)}
			footer={() => <Foot />}
			keyboardDismissMode={platform.os === "ios" ? "interactive" : "on-drag"}
			// A press on a row opens it while the keyboard is up.
			keyboardShouldPersistTaps="handled"
			class="flex-1"
			contentStyle={{
				paddingTop: top(),
				paddingBottom: Math.max(safeArea().bottom, 24, keyboardFrame().height + 12),
				paddingLeft: pointer ? 14 : Math.max(safeArea().left, 6),
				paddingRight: pointer ? 14 : Math.max(safeArea().right, 6),
			}}
			testID="search-results"
		>
			{(hit) => <View class={COLUMN}><Result hit={hit()} query={results().query} /></View>}
		</List>
	);

	if (!phone)
		return (
			<Page title={t("place.search")} scroll={false} testID="search">
				{/* In line with the avatars and the times under it. */}
				<View class="px-3.5 pt-2 pb-3"><View class={`${COLUMN} px-2.5`}>{input(false)}</View></View>
				{list(() => 0)}
			</Page>
		);
	return <PhonePage bar={() => input(true)}>{list}</PhonePage>;
}

/** The phone's: no title, for the field says what the page is, with the button that closes it beside. The results scroll
 * under both. */
function PhonePage(props: { bar: () => import("nsh").JSX.Element; children: (top: () => number) => import("nsh").JSX.Element }) {
	// It covers the list at once: the same bots stand a little lower here, and a fade between the two shows each of them
	// twice. The field takes the keys a moment after (`StandingContext`): iOS draws nothing while it brings the keyboard, so
	// asked for at once it would leave the page empty that long, and Android puts the keyboard away as pages change.
	const stands = signal(false);
	const late = setTimeout(() => stands.set(true), 50);
	const enter = untracked(reduceMotion) ? undefined : createMotion({ enter: { keyframes: { opacity: [0, 1] }, duration: duration.instant, easing: ease.enter } });
	cleanup(() => clearTimeout(late));
	const top = () => safeArea().top + BAR.above;
	const under = () => top() + BAR.height + BAR.gap;
	return (
		<NavPage title={t("place.search")} headerVisible={false} animation="none" testID="search">
			<View class="flex-1 bg-background">
				<StandingContext.Provider value={{ stands }}>
					<View class="flex-1" style={enter?.style}>{props.children(under)}</View>
					<ScrollEdge height={under() - BAR.gap} fade={20} visible />
					<View class="absolute right-0 left-0 flex-row items-center gap-2" style={{ top: top(), paddingLeft: Math.max(safeArea().left, 16), paddingRight: Math.max(safeArea().right, 16), pointerEvents: "box-none" }}>
						<GlassBar shape="pill" class="min-w-0 flex-1">{props.bar()}</GlassBar>
						<IconButton icon="x" label={t("search.close")} variant="glass" size="lg" onPress={back} testID="close-search" />
					</View>
				</StandingContext.Provider>
			</View>
		</NavPage>
	);
}
