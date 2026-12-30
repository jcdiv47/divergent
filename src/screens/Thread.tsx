// The Thread: one long conversation with the bot (docs/architecture/app.md "Surfaces"). Rows are keyed and recycled;
// the live run sits at the end; the composer floats on glass over the end of the list and follows the keyboard.

import { type AnimatedNode, type AnimatedValue, cleanup, computed, createAnimatedValue, effect, fontScale, keyboardFrame, linkedSignal, List, type ListRef, platform, reduceMotion, safeArea, signal, Text, untracked, View, type ViewRef } from "nsh";
import { t } from "nsh/i18n";
import { appState, type Bot, currentBot, currentBotFace, currentBotRecord, liveState, loadEarlier, request, spaceAway, spaceThere, spaceView, threadHasEarlier, threadItems, threadKnown } from "../agent";
import { canReply, CITATION_LIMIT, citing, holdsEntry, joinMessages, replyIn, replying, replyTo, setReply, shortMessage, splitReply, spotlight, withReply } from "../citations";
import { draftsOf, dropFiles, pasteFiles, setDrafts } from "../attachments";
import { AttachButton, DraftFiles } from "../components/Attachments";
import { CitationSheet } from "../components/Citation";
import { ComposerField, type ComposerFieldRef } from "../components/ComposerField";
import { followDays } from "../components/MessageTime";
import { QueuedMessage } from "../components/QueuedMessage";
import { ReplyStrip } from "../components/ReplyStrip";
import { errorText } from "../errors";
import { Answer, ApprovalBody, CardRow, FailureRow, HandoffRow, LiveProgress, UserMessage } from "../components/thread";
import { clock, plainStart } from "../format";
import { composerSeed, goToSettings, messageStep, openPlace, showBot } from "../nav";
import { queuedFor, sendOrWait } from "../queue";
import { say } from "../said";
import { heldFor, type RowData, threadBusy, threadRows, timeOf } from "../thread-rows";
import { avatarOf } from "../components/look";
import { SpaceAway } from "../components/SpaceAway";
import { SpaceLine } from "../components/SpaceLine";
import { Appear, Arrive, BotAvatar, Button, distance, glass, glassFill, haptics, Icon, IconButton, type IconName, liquidGlass, pointer, Pressable, scale, ScrollEdge, Spinner, spring, TickRail, tickRailWidth, toast, toastError } from "../ui";

/** The Thread reads in a centred column of at most 768pt on the desktops. */
const COLUMN_WIDTH = 768;
const COLUMN = "w-full max-w-[768px] self-center";

/** Within this many points of its end the Thread follows it; further up, Jump to Latest shows. */
const NEAR_END = 80;

/** The message rail shows from this many of your messages. */
const RAIL_FROM = 3;

/** For the first second what a Thread opens with is still being measured (its last card, an approval above the
 * composer): its end is followed at once. After that a large step at the end is news, and is scrolled to. */
const OPENING = 1000;

/** The wait for a Thread the agent has yet to send that starts to show. */
const LATE = 1500;

/** How far a swipe to the left moves the rows on a phone: the room a time takes. */
const timesWidth = () => Math.round(76 * Math.max(1, fontScale()));

/** A swipe to the right on a message of yours replies once it has gone this far, where its icon has come in whole, and
 * the message goes a little further with the finger. */
const REPLY_AT = 56;
const REPLY_MOST = 72;
const REPLY_ICON = 28;

/** Rows a finger moved aside go back to their place, from no further than they went. */
function goBack(drag: AnimatedValue, at: number | undefined, most: number) {
	if (reduceMotion()) return drag.set(0);
	if (at !== undefined && Math.abs(at) > Math.abs(most)) drag.set(most);
	void drag.spring(0, spring.snappy);
}

/** A message of yours, which a swipe to the right replies to (phones and tablets; DESIGN.md "Replying to a message").
 * The system's swipe back waits for this one to fail, but not at the screen's edge, which the row's margin leaves to it. A row that
 * has nothing to reply to takes no swipe, so there the system's goes on. */
function SwipeToReply(props: { id: string; onReply?: () => void; children: import("nsh").JSX.Element }) {
	const drag = createAnimatedValue(0);
	const shift = drag.interpolate({ inputRange: [0, REPLY_MOST], outputRange: [0, REPLY_MOST] });
	const shown = drag.interpolate({ inputRange: [REPLY_AT / 4, REPLY_AT], outputRange: [0, 1] });
	const grown = drag.interpolate({ inputRange: [REPLY_AT / 4, REPLY_AT], outputRange: [scale.glyph, 1] });
	let row: ViewRef | undefined;
	/** The icon comes in beside the finger: a long message's middle may be off the screen. */
	const beside = signal(0);
	let swipes = 0;
	// A cell drawn for another row starts in its place; the same row drawn anew keeps its swipe.
	const id = computed(() => props.id);
	effect(() => {
		id();
		untracked(() => {
			swipes++;
			drag.set(0);
		});
	});
	cleanup(() => swipes++);
	/** One tap of the haptics as the swipe gets far enough. */
	const feel = async (swipe: number) => {
		while (swipe === swipes) {
			const at = await drag.getValue();
			if (swipe !== swipes) return;
			if (at >= REPLY_AT) return haptics.impact("light");
			await new Promise((r) => setTimeout(r, 16));
		}
	};
	const start = async (y: number) => {
		void feel(++swipes);
		const at = await row?.measure();
		if (at) beside.set(Math.max(0, Math.min(at.bounds.size.height - REPLY_ICON, y - at.pagePosition.y - REPLY_ICON / 2)));
	};
	const on = () => props.onReply !== undefined;
	return (
		<View
			ref={(r) => (row = r)}
			pan={on() ? { x: drag } : undefined}
			panActivation={on() ? { direction: "right", activeOffsetX: 12, failOffsetY: 10 } : undefined}
			onPanStart={on() ? (e) => void start(e.origin.y) : undefined}
			onPanEnd={
				on()
					? (e) => {
							swipes++;
							const at = e.value?.x;
							goBack(drag, at, REPLY_MOST);
							if (!e.cancelled && at !== undefined && at >= REPLY_AT) props.onReply?.();
						}
					: undefined
			}
			testID={`swipe-${props.id}`}
		>
			<If when={on()}>
				<View accessibilityElementsHidden class="absolute left-0 items-center justify-center rounded-full bg-fill" style={{ top: beside(), width: REPLY_ICON, height: REPLY_ICON, opacity: shown, transform: [{ scale: grown }], pointerEvents: "none" }} testID="reply-icon">
					<Icon name="reply" size={16} tone="muted" />
				</View>
			</If>
			<View style={{ transform: [{ translateX: shift }] }}>{props.children}</View>
		</View>
	);
}

/** An answer's small buttons are this tall on a phone (`dimensions("sm")`). */
const ANSWER_BUTTON = 36;

/** The height of what is under a message on a phone: its day and time, and an answer's buttons beside it. The time a swipe
 * brings in is centered on the message without it. */
function underMessage(row: RowData): number {
	const line = 16 * fontScale();
	if (row.kind === "user") return 6 + line;
	if (row.kind === "queued") return 4 + line;
	if (row.kind !== "answer") return 0;
	return row.text ? 8 + Math.max(ANSWER_BUTTON, line) : row.preamble ? 8 + line : 0;
}

function ThreadRow(props: { row: RowData; /** Where the swipe that shows the times has the rows. */ shift: AnimatedNode; /** Whether a row came while the Thread was open and is drawn for the first time. */ arrives: (id: string) => boolean }) {
	/** Replies to the row, when it is a message. */
	const replies = computed(() => canReply(props.row));
	const reply = () => (replies() ? () => replying.set(replyTo(untracked(() => props.row)) ?? null) : undefined);
	const content = () => {
		const row = props.row;
		switch (row.kind) {
			case "user":
				return <UserMessage item={row} onReply={reply()} />;
			case "answer":
				return <Answer item={row} hold={heldFor(row.id)} onReply={reply()} />;
			case "card": {
				const still = !props.arrives(row.id);
				return <CardRow item={row} still={still} />;
			}
			case "queued":
				return <QueuedMessage item={row} />;
			case "handoff":
				return <HandoffRow item={row} />;
			case "earlier":
				return <LoadEarlier />;
			case "live":
				return <LiveRun />;
			case "failure":
				return liveState().failure ? <FailureRow failure={liveState().failure!} onRetry={() => void request("retry").catch((e) => toastError(t("thread.retryFailed"), errorText(e)))} /> : null;
			default:
				return null;
		}
	};
	return (
		<View class={`px-4 ${pointer ? "py-2.5" : "py-2"}`}>
			<View class={COLUMN} style={pointer ? undefined : { transform: [{ translateX: props.shift }] }}>
				{pointer ? content() : <SwipeToReply id={props.row.id} onReply={props.row.kind === "user" ? reply() : undefined}>{content()}</SwipeToReply>}
				{/* Past the screen's edge until a swipe brings it in, halfway down the message. */}
				<If when={pointer ? undefined : timeOf(props.row)}>
					{(at) => (
						<View class="absolute top-0 items-end justify-center" style={{ right: -timesWidth(), bottom: underMessage(props.row), width: timesWidth(), pointerEvents: "none" }}>
							<Text class="text-xs tabular-nums text-muted-foreground line-clamp-1" testID={`time-${props.row.id}`}>{clock(at())}</Text>
						</View>
					)}
				</If>
			</View>
		</View>
	);
}

/** The run that is going, updated in place as it streams: another run starts afresh, even one that follows at once. */
function LiveRun() {
	const runs = () => {
		const live = liveState().live;
		return live ? [live] : [];
	};
	return (
		<Each of={runs()} key={(live) => live.startedAt}>
			{(live) => <LiveProgress live={live()} />}
		</Each>
	);
}

/** The top of a long Thread: the messages before those the agent keeps at hand. */
function LoadEarlier() {
	const loading = signal(false);
	const load = async () => {
		loading.set(true);
		try {
			await loadEarlier();
		} catch (e) {
			toastError(t("thread.earlierFailed"), errorText(e));
		} finally {
			loading.set(false);
		}
	};
	return <Button label={t("thread.earlier")} icon="history" size="sm" variant="ghost" loading={loading()} onPress={() => void load()} class="self-center" testID="load-earlier" />;
}

const SUGGESTIONS: { key: "weather" | "packing" | "reminder" | "water"; icon: IconName }[] = [
	{ key: "weather", icon: "cloud-sun" },
	{ key: "packing", icon: "list-checks" },
	{ key: "reminder", icon: "bell-ring" },
	{ key: "water", icon: "droplets" },
];

/** A Thread the agent has yet to send: its ground alone, and a spinner once that takes long. A Mac that can't be reached
 * sends nothing, and the page says so. */
function OpeningThread() {
	const late = signal(false);
	const timer = setTimeout(() => late.set(true), LATE);
	cleanup(() => clearTimeout(timer));
	return (
		<View class="flex-1 items-center justify-center" testID="thread-opening">
			<If when={!spaceAway()} else={<SpaceAway />}>
				<If when={late()}>
					<Spinner size={22} label={t("agent.starting")} />
				</If>
			</If>
		</View>
	);
}

/** Which rows make an entrance: those after the ones the Thread opened with, the first time each is drawn. A cell
 * drawn again, a card that changes and Load Earlier's rows are no news. */
function arrivals() {
	const opened = new Set(untracked(threadItems).map((item) => item.id));
	const drawn = new Set<string>();
	return (id: string) =>
		untracked(() => {
			if (opened.has(id) || drawn.has(id)) return false;
			drawn.add(id);
			const items = threadItems();
			return items.findIndex((item) => item.id === id) > items.findLastIndex((item) => opened.has(item.id));
		});
}

/** A bot's Thread before its first message: who it is and what it's for. The only bot on a device, with someone new to it,
 * also offers a few things to ask. */
function EmptyThread(props: { bot: Bot }) {
	const only = () => spaceView()?.bots.length === 1;
	/** Nothing answers yet. */
	const needsService = () => spaceView()?.keyed.length === 0;
	return (
		<View class="flex-1 items-center justify-center gap-5 px-6 py-16" testID="empty-thread">
			<BotAvatar {...avatarOf(props.bot)} size="xl" />
			<View class="items-center gap-1.5">
				<Text class={`${pointer ? "text-xl" : "text-2xl"} text-center font-semibold text-foreground`}>{props.bot.name}</Text>
				<Text class="max-w-[420px] text-center text-sm text-muted-foreground">{only() ? t("thread.emptyDetail") : props.bot.description || t("thread.emptyBot", { bot: props.bot.name })}</Text>
			</View>
			<If when={!needsService()} else={<Button label={t("ai.connectOne")} variant="primary" onPress={() => goToSettings("ai")} testID="connect-ai-service" />}>
				<If when={only()}>
					<View class="w-full max-w-[460px] gap-2">
						<Each of={SUGGESTIONS}>
							{(s) => {
								const words = () => t(`thread.suggestions.${s().key}`);
								return (
									<Pressable label={words()} onPress={() => void sendOrWait(props.bot.id, words()).catch((e) => toastError(t("common.sendFailed"), errorText(e)))} class={`flex-row items-center gap-3 rounded-(--radius-md) bg-muted ${pointer ? "min-h-10 px-3" : "min-h-13 px-4"}`}>
										<Icon name={s().icon} size={pointer ? 16 : 20} tone="primary" />
										<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-base"} text-foreground`}>{words()}</Text>
										<Icon name="arrow-up" size={pointer ? 13 : 16} tone="faint" />
									</Pressable>
								);
							}}
						</Each>
					</View>
				</If>
			</If>
		</View>
	);
}

/** Another bot waits on your approval or answer: one line above the composer names it with Review, which switches to that
 * bot's Thread and never answers anything itself (DESIGN.md "The list of bots"). */
function OtherBotWaiting() {
	const waiting = () => {
		const s = spaceView();
		return s?.bots.find((b) => b.id !== currentBot() && (s.approvals.some((a) => a.botId === b.id) || s.decisions.some((d) => d.botId === b.id)));
	};
	return (
		<If when={waiting()}>
			{(other) => (
				<View class="px-3 pb-2">
					<View class={COLUMN}>
						<Arrive>
							<View class={`flex-row items-center gap-2 rounded-(--radius-card) bg-muted ${pointer ? "px-3 py-1.5" : "px-4 py-2"}`} style={{ borderCurve: "continuous" }} testID="other-bot-waiting">
								<BotAvatar {...avatarOf(other())} size="xs" />
								<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-sm"} text-foreground`}>{t("thread.otherWaiting", { bot: other().name })}</Text>
								<Button label={t("thread.review")} size="sm" variant="tinted" onPress={() => showBot(other().id)} testID="review-other-bot" />
							</View>
						</Arrive>
					</View>
				</View>
			)}
		</If>
	);
}

/** This Thread's own pending approval, above the composer. */
function PendingApproval() {
	const first = () => appState()?.approvals.slice(0, 1) ?? [];
	return (
		// Each has a card of its own: the next one isn't being answered because the one before was.
		<Each of={first()} key={(a) => a.id}>
			{(a) => (
				<View class="px-3 pb-2">
					<View class={COLUMN}>
						<ApprovalBody approval={a()} />
					</View>
				</View>
			)}
		</Each>
	);
}

/** The buttons beside a one-line field sit on its middle; beside a taller one they stay at its foot. */
const composerButton = pointer ? "mb-0.5" : "";

/** Whose composer it is: the bot's ID. */
const threadKeyOf = () => currentBot();

export function Composer(props: { onSent?: () => void }) {
	const thread = threadKeyOf;
	const hasWords = signal(false);
	const files = () => draftsOf(thread());
	const hasDraft = () => hasWords() || files().length > 0;
	const sending = signal(false);
	let field: ComposerFieldRef | undefined;
	effect(() => {
		const seed = composerSeed();
		if (!seed) return;
		untracked(() => {
			const written = seed.before ? field?.message() : undefined;
			const seeded = { text: seed.text, citations: seed.citations ?? [] };
			// A message taken back to change it replies to what it did, unless the draft here replies to something already.
			// Any other seed takes the draft's place, with what it replied to.
			const { reply, message } = seed.before && replyIn(thread()) ? { message: seeded } : splitReply(seeded);
			if (reply || !seed.before) setReply(thread(), reply);
			const joined = written?.text ? joinMessages(message, written) : message;
			field?.setText(joined.text, joined.citations);
			composerSeed.set(null);
		});
	});
	effect(() => {
		const citation = citing();
		if (!citation) return;
		untracked(() => {
			field?.insertCitation(citation);
			citing.set(null);
		});
	});
	effect(() => {
		const reply = replying();
		if (!reply) return;
		untracked(() => {
			replying.set(null);
			if ((field?.message().citations.length ?? 0) >= CITATION_LIMIT) return toastError(t("citation.full"), t("citation.fullDetail", { count: CITATION_LIMIT }));
			setReply(thread(), reply);
			field?.focus();
		});
	});
	const send = async () => {
		const written = field?.message();
		const attached = untracked(files);
		if (!field || !written || (!written.text && attached.length === 0) || sending()) return;
		haptics.impact("light");
		sending.set(true);
		const from = field;
		const previous = from.take();
		// The user may turn to another bot meanwhile.
		const to = untracked(currentBot);
		const sender = untracked(thread);
		const reply = untracked(() => replyIn(sender));
		const message = reply ? withReply(reply, written) : written;
		setReply(sender);
		try {
			await sendOrWait(to, message.text, message.citations, attached);
			setDrafts(sender, untracked(() => draftsOf(sender)).filter((f) => !attached.includes(f)));
			props.onSent?.();
		} catch (error) {
			from.restore(previous);
			if (reply && !untracked(() => replyIn(sender))) setReply(sender, reply);
			toastError(t("common.sendFailed"), errorText(error));
		} finally {
			sending.set(false);
		}
	};
	const stop = () => void request("stop").catch(() => {});
	/** The composer is on screen: what its buttons do from here on is a change. */
	let opened = false;
	setTimeout(() => (opened = true), 0);
	return (
		<View
			class={`rounded-(--radius-lg) p-1 ${glassFill}`}
			style={[{ borderCurve: "continuous" }, glass("regular")]}
			testID="composer"
		>
			<If when={replyIn(thread())}>
				{(reply) => (
					<Arrive from={distance.label} still={!opened} class="p-0.5">
						<ReplyStrip words={reply().own ? t("thread.replyingToOwn", { text: reply().text }) : t("room.replyingTo", { name: currentBotFace().name, text: reply().text })} onCancel={() => setReply(thread())} disabled={sending()} testID="reply-strip" />
					</Arrive>
				)}
			</If>
			<DraftFiles thread={thread()} disabled={sending()} />
			<View class="flex-row items-end gap-1.5">
				<AttachButton thread={thread()} disabled={sending()} class={composerButton} />
				{/* Switching bots replaces the history, the draft and the Board together: each bot
				    has a field of its own, with what was left in it, so undo never brings back another's draft. */}
				<Each of={[thread()]} key={(bot) => bot}>
					{(own) => (
						<ComposerField
							thread={own()}
							onFiles={(pasted) => void pasteFiles(untracked(thread), pasted)}
							ref={(f) => {
								field = f;
								untracked(() => hasWords.set(false));
								// With a keyboard, a Thread that opens is ready to be written to.
								if (platform.desktop) setTimeout(() => field === f && f.focus(), 0);
							}}
							onChange={(has) => hasWords.set(has)}
							onSubmit={() => void send()}
							placeholder={threadBusy() ? t("thread.redirect") : t("thread.placeholder", { bot: currentBotFace().name })}
						/>
					)}
				</Each>
				{/* Send and Stop take each other's place: the one that comes grows in. */}
				<If when={threadBusy()}>
					<Appear still={!opened} class={composerButton}>
						<IconButton icon="square-filled" label={t("thread.stop")} variant="secondary" shape="round" tone="default" disabled={!spaceThere()} onPress={stop} testID="stop" />
					</Appear>
				</If>
				<If when={!threadBusy() || hasDraft()}>
					<Appear still={!opened} class={composerButton}>
						<IconButton
							icon="arrow-up"
							label={t("common.send")}
							variant="primary"
							shape="round"
							disabled={!hasDraft()}
							loading={sending()}
							onPress={() => void send()}
							testID="send"
						/>
					</Appear>
				</If>
			</View>
		</View>
	);
}

export function ThreadView(props: { topInset?: number }) {
	let list: ListRef | undefined;
	/** Whose Thread it is: the bot's ID. */
	const thread = () => currentBot();
	/** It opens at its end, whichever bot's it is. */
	const atEnd = linkedSignal(() => {
		thread();
		return true;
	});
	const dock = signal(120);
	// ---- a swipe to the left shows when each row came (phones and tablets; DESIGN.md "Times in the Thread") ----
	const drag = createAnimatedValue(0);
	const shift = drag.interpolate({ inputRange: [-timesWidth(), 0], outputRange: [-timesWidth(), 0] });
	followDays();
	/** The height of the line about the connection, under the header while it shows. */
	const line = signal(0);
	const top = () => (props.topInset ?? 0) + line();
	let lastOffset = 0;
	let lastMost = 0;
	// Another bot's Thread has other rows: nothing measured in the last one holds.
	effect(() => {
		thread();
		lastOffset = 0;
		lastMost = 0;
		going = undefined;
		wheeled = undefined;
	});
	/** There are rows to show. Until the agent sent the Thread that isn't known, and neither they nor the greeting show. */
	const shown = () => threadKnown() && !empty();
	const empty = () => threadItems().length === 0 && queuedFor(currentBot()).length === 0 && !threadBusy();
	/** A Thread the agent had yet to send fades in as it comes; one that is at hand is just there. */
	let waited = false;
	effect(() => {
		if (!threadKnown()) waited = true;
		else setTimeout(() => (waited = false), 0);
	});

	// ---- the message rail and ⌥⌘↑ ⌥⌘↓ (the Mac; DESIGN.md "Message rail") ----
	const width = signal(0);
	const gutter = () => (width() - COLUMN_WIDTH) / 2;
	/** Your messages and the row each is in. */
	const messages = computed(() => {
		if (!platform.desktop) return [];
		const out: { key: string; label: string; row: number }[] = [];
		// Load Earlier is a row of its own above them.
		const above = threadHasEarlier() ? 1 : 0;
		threadItems().forEach((item, i) => {
			if (item.kind === "user") out.push({ key: item.id, label: (shortMessage(item) || (item.attachments ?? []).map((a) => a.name).join(", ")).slice(0, 200).replace(/\s+/g, " ").trim(), row: i + above });
		});
		return out;
	});
	const railShown = () => messages().length >= RAIL_FROM && gutter() >= tickRailWidth + 8;
	/** The row at the top of the view, by its id: rows before it come and go. */
	const topRow = signal<string | null>(null);
	const reading = computed(() => {
		const all = messages();
		if (atEnd()) return all.length - 1;
		// The live run and a failure are rows after your last message too.
		const row = threadRows().findIndex((item) => item.id === topRow());
		// Leaving the end, until the top row is read.
		if (row < 0) return all.length - 1;
		return Math.max(0, all.findLastIndex((m) => m.row <= row));
	});
	/** The start of the answer to a message: of the one being written, for the last. */
	const answerTo = (index: number) => {
		const all = messages();
		const from = all[index]?.row;
		if (from === undefined) return "";
		const answer = threadRows().slice(from + 1, all[index + 1]?.row).find((item) => item.kind === "answer");
		if (answer?.kind === "answer") return plainStart(answer.text || answer.preamble || "");
		const live = index === all.length - 1 ? liveState().live : null;
		return live ? plainStart(live.text ?? live.preamble ?? say(live.label)) : "";
	};
	const moving = signal(false);
	let settle: ReturnType<typeof setTimeout> | undefined;
	cleanup(() => clearTimeout(settle));
	const wake = () => {
		moving.set(true);
		clearTimeout(settle);
		settle = setTimeout(() => moving.set(false), 1000);
	};
	/** Reads which row is at the top, one reading at a time: a scroll meanwhile asks for one more after it. */
	let measuring = false;
	let again = false;
	const follow = async () => {
		again = true;
		if (measuring) return;
		measuring = true;
		try {
			while (again) {
				again = false;
				const at = await list?.measureScrollPosition();
				if (at) topRow.set(threadRows()[at.index]?.id ?? null);
			}
		} finally {
			measuring = false;
		}
	};
	/** Where a jump is going while it scrolls, so a quick second press starts from there. */
	let going: { row: number; until: number } | undefined;
	const jump = (row: number, animated = true) => {
		going = { row, until: Date.now() + 500 };
		// A point past the row's start, so the row at the top is the message and not the end of the one before.
		list?.scrollToIndex({ index: row, viewOffset: -1, animated: animated && !reduceMotion() });
	};
	const step = async (to: "previous" | "next") => {
		const at = going && Date.now() < going.until ? { index: going.row, offset: 1 } : await list?.measureScrollPosition();
		if (!at) return;
		const rowsOfMessages = messages().map((m) => m.row);
		if (to === "previous") {
			// Partway through an answer, the message it answers comes first.
			const row = rowsOfMessages.findLast((r) => r < at.index || (r === at.index && at.offset > 4));
			if (row !== undefined) jump(row);
			return;
		}
		const row = rowsOfMessages.find((r) => r > at.index);
		if (row !== undefined) jump(row);
		else toEnd(!reduceMotion());
	};
	const toEnd = (animated = true) => {
		going = undefined;
		wheeled = undefined;
		atEnd.set(true);
		list?.scrollToEnd({ animated });
	};
	/** Where the wheel over the rail has taken the Thread: the list may still report the turns before the last. */
	let wheeled: { offset: number; until: number } | undefined;
	const wheel = (delta: number) => {
		going = undefined;
		const from = wheeled && Date.now() < wheeled.until ? wheeled.offset : lastOffset;
		const offset = Math.max(0, Math.min(lastMost, from + delta));
		wheeled = { offset, until: Date.now() + 100 };
		list?.scrollToOffset({ offset, animated: false });
	};
	effect(() => {
		const asked = messageStep();
		if (!asked) return;
		untracked(() => {
			messageStep.set(null);
			void step(asked.to);
		});
	});
	// A cited passage: bring its row in, which then scrolls to the passage itself.
	effect(() => {
		const target = spotlight();
		if (!target) return;
		untracked(() => {
			const index = threadRows().findIndex((row) => holdsEntry(row, target.entry));
			if (index < 0) return;
			going = undefined;
			wheeled = undefined;
			atEnd.set(false);
			list?.scrollToIndex({ index, viewPosition: 0, viewOffset: -(top() + 8) });
		});
	});
	/** The row Jump to Latest adds to the dock: nothing fades behind it. */
	const jumpRow = () => (!atEnd() && shown() ? (pointer ? 40 : 52) : 0);
	const bottomInset = () => (pointer ? 14 : Math.max(safeArea().bottom, keyboardFrame().height + 8));
	return (
		<View class="flex-1" onLayout={({ bounds }) => width.set(bounds.size.width)} onFileDrop={platform.desktop ? ({ uris }) => void dropFiles(untracked(threadKeyOf), uris) : undefined} testID="thread-view">
			<If
				when={shown()}
				else={
					<View class="flex-1" style={{ paddingTop: props.topInset ?? 0, paddingBottom: 96 }}>
						<If when={threadKnown()} else={<OpeningThread />}>
							<Arrive from={0} still={!waited} class="flex-1">
								<If when={currentBotRecord()}>{(bot) => <EmptyThread bot={bot()} />}</If>
							</Arrive>
						</If>
					</View>
				}
			>
				{/* A list of its own for each bot, so its Thread opens at the end and never where the last one was. */}
				<Each of={[thread()]} key={(id) => id}>
					{() => {
						const opening = signal(true);
						const opened = setTimeout(() => opening.set(false), OPENING);
						cleanup(() => clearTimeout(opened));
						const arrives = arrivals();
						const still = !waited;
						return (
							<Arrive from={0} still={still} class="flex-1">
								<View
									class="flex-1"
									pan={pointer ? undefined : { x: drag }}
									// A swipe to the right replies to the message of yours it starts on or goes back, and up or down scrolls.
									panActivation={pointer ? undefined : { direction: "left", activeOffsetX: 12, failOffsetY: 10 }}
									onPanEnd={pointer ? undefined : (e) => goBack(drag, e.value?.x, -timesWidth())}
									testID="thread-times"
								>
								<List
									ref={list}
									each={threadRows()}
									keyExtractor={(row) => row.id}
									estimatedItemSize={80}
									initialScrollAtEnd
									// The list follows its end while the reader is there: a streamed answer, a new card, a taller dock.
									maintainVisibleContentPosition={{ autoscrollToBottomThreshold: NEAR_END, animated: !opening() }}
									keyboardDismissMode="interactive"
									// A button in a card takes its press while the keyboard is up; a press on nothing puts the keyboard away.
									keyboardShouldPersistTaps="handled"
									// The reader scrolls: the next step starts from where that leaves them.
									onWheel={() => { going = undefined; }}
									onScroll={({ offset, contentSize, size }) => {
										// Following stops only when the reader scrolls up; content growing under them never stops it.
										const near = contentSize.height - (offset.y + size.height) < NEAR_END;
										if (near) atEnd.set(true);
										else if (offset.y < lastOffset - 2) atEnd.set(false);
										if (platform.desktop) {
											lastMost = contentSize.height - size.height;
											if (!near && offset.y !== lastOffset) wake();
											// At the end it is the last message, whatever the top row.
											if (near) topRow.set(null);
											else void follow();
										}
										lastOffset = offset.y;
									}}
									contentStyle={{ paddingTop: top() + 8, paddingBottom: dock() + 16 }}
									class="flex-1"
									testID="thread"
								>
									{(row) => <ThreadRow row={row()} shift={shift} arrives={arrives} />}
								</List>
								</View>
							</Arrive>
						);
					}}
				</Each>
			</If>
			{/* What scrolls under the header and the composer dissolves into the page, so neither is read through text. */}
			<If when={shown()}>
				<ScrollEdge height={top()} fade={pointer ? 14 : 20} visible />
				<ScrollEdge edge="bottom" height={Math.max(0, dock() - jumpRow() - 12)} fade={28} visible />
			</If>
			<View class="absolute right-0 left-0" style={{ top: props.topInset ?? 0 }} onLayout={({ bounds }) => line.set(bounds.size.height)}>
				<SpaceLine class="px-4" />
			</View>
			<If when={railShown()}>
				{/* Its height is its own: the dock grows in the column, never in the margin, and ticks that moved with it would
				    slip from under the pointer. */}
				<View class="absolute top-4 bottom-20" style={{ left: gutter() - tickRailWidth - 4, width: tickRailWidth, pointerEvents: "box-none" }}>
					<TickRail
						ticks={messages()}
						current={reading()}
						awake={moving()}
						detail={answerTo}
						onSelect={(index, scrub) => {
							const message = messages()[index];
							if (message) jump(message.row, !scrub);
						}}
						onWheel={wheel}
						label={t("thread.yourMessages")}
						testID="message-rail"
					/>
				</View>
			</If>
			<View class="absolute right-0 bottom-0 left-0" style={{ paddingBottom: bottomInset(), pointerEvents: "box-none" }} onLayout={({ bounds }) => dock.set(bounds.size.height)}>
				<If when={!atEnd() && shown()}>
					<View class="items-center pb-2" style={{ pointerEvents: "box-none" }}>
						<Arrive from={distance.label}>
							<IconButton icon="arrow-down" label={t("thread.latest")} variant="glass" shape="round" onPress={() => toEnd()} testID="jump-latest" />
						</Arrive>
					</View>
				</If>
				<OtherBotWaiting />
				<PendingApproval />
				<View class="px-3">
					<View class={COLUMN}>
						<Composer onSent={() => toEnd()} />
					</View>
				</View>
			</View>
			<CitationSheet />
		</View>
	);
}

export { liquidGlass, openPlace, platform };
