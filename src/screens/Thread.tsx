// The Thread: one long conversation with the bot (docs/architecture/app.md "Surfaces"). Rows are keyed and recycled;
// the live run sits at the end; the composer floats on glass over the end of the list and follows the keyboard.

import { cleanup, computed, effect, keyboardFrame, linkedSignal, List, type ListRef, platform, reduceMotion, safeArea, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { appState, type Bot, currentBot, currentBotRecord, currentBotTitle, currentHub, currentHubReach, DEFAULT_BOT, deviceState, hasModelKey, type Item, liveState, request, selectBot, submit, threadItems } from "../agent";
import { citing, holdsEntry, plainMessage, spotlight } from "../citations";
import { CitationSheet } from "../components/Citation";
import { ComposerField, type ComposerFieldRef } from "../components/ComposerField";
import { errorText } from "../errors";
import { Answer, ApprovalBody, CardRow, FailureRow, HandoffRow, LiveProgress, UserMessage } from "../components/thread";
import { plainStart } from "../format";
import { composerSeed, messageStep, openPlace } from "../nav";
import { say } from "../said";
import { avatarOf } from "../components/look";
import { Arrive, BotAvatar, Button, glass, glassFill, Icon, IconButton, liquidGlass, pointer, TickRail, tickRailWidth, toastError } from "../ui";

/** The Thread reads in a centred column of at most 768pt on the desktops. */
const COLUMN_WIDTH = 768;
const COLUMN = "w-full max-w-[768px] self-center";

/** Within this many points of its end the Thread follows it; further up, Jump to Latest shows. */
const NEAR_END = 80;

/** The message rail shows from this many of your messages. */
const RAIL_FROM = 3;

type RowData = Item | { kind: "live"; id: "live" } | { kind: "failure"; id: "failure" } | { kind: "empty"; id: "empty" };

function ThreadRow(props: { row: RowData }) {
	return (
		<View class={`px-4 ${pointer ? "py-2.5" : "py-2"}`}>
			<View class={COLUMN}>
				{(() => {
					const row = props.row;
					switch (row.kind) {
						case "user":
							return <UserMessage item={row} />;
						case "answer":
							return <Answer item={row} />;
						case "card":
							return <CardRow item={row} />;
						case "handoff":
							return <HandoffRow item={row} />;
						case "live":
							return liveState().live ? <LiveProgress live={liveState().live!} /> : null;
						case "failure":
							return liveState().failure ? <FailureRow failure={liveState().failure!} onRetry={() => void request("retry").catch((e) => toastError(t("thread.retryFailed"), errorText(e)))} /> : null;
						default:
							return null;
					}
				})()}
			</View>
		</View>
	);
}

/** Another bot's Thread before its first message: who it is and what it's for, not Jarvis's suggestions, which it may
 * have no tools for. One with every tool off says so, with the way to them. */
function EmptyBotThread(props: { bot: Bot; onAbout?: (id: string) => void }) {
	const toolless = () => !currentHub() && !Object.values(props.bot.access).some(Boolean);
	return (
		<View class="flex-1 items-center justify-center gap-5 px-6 py-16" testID="empty-bot">
			<BotAvatar {...avatarOf(props.bot)} size="xl" />
			<View class="items-center gap-1.5">
				<Text class={`${pointer ? "text-xl" : "text-2xl"} text-center font-semibold text-foreground`}>{props.bot.name}</Text>
				<Text class="max-w-[420px] text-center text-sm text-muted-foreground">{props.bot.description || t("thread.emptyBot", { bot: props.bot.name })}</Text>
			</View>
			<If when={toolless() && props.onAbout}>
				<View class="items-center gap-2">
					<Text class="max-w-[420px] text-center text-sm text-muted-foreground">{t("thread.toolless")}</Text>
					<Button label={t("thread.chooseTools")} icon="wrench" onPress={() => props.onAbout?.(props.bot.id)} testID="choose-tools" />
				</View>
			</If>
		</View>
	);
}

function EmptyThread() {
	const suggestions = () => [t("thread.suggestions.weather"), t("thread.suggestions.packing"), t("thread.suggestions.reminder"), t("thread.suggestions.water")];
	return (
		<View class="flex-1 items-center justify-center gap-5 px-6 py-16">
			<View class="size-16 items-center justify-center rounded-full bg-primary-wash">
				<Icon name="sparkles" size={30} tone="primary" />
			</View>
			<View class="items-center gap-1.5">
				<Text class={`${pointer ? "text-xl" : "text-2xl"} font-semibold text-foreground`}>{t("thread.empty")}</Text>
				<Text class="max-w-[420px] text-center text-sm text-muted-foreground">{t("thread.emptyDetail")}</Text>
			</View>
			<View class="w-full max-w-[460px] gap-2">
				<Each of={suggestions()}>
					{(s) => <Button label={s()} variant="secondary" onPress={() => void submit(s()).catch((e) => toastError(t("common.sendFailed"), errorText(e)))} class="self-stretch" />}
				</Each>
			</View>
		</View>
	);
}

/** Another bot waits on your approval or answer: one line above the composer names it with Review, which switches to
 * that bot's Thread and never answers anything itself (DESIGN.md "Switching bots and reading handoffs"). */
function OtherBotWaiting() {
	const waiting = () => {
		const s = deviceState();
		const id = currentBot();
		return s?.bots.find((b) => b.id !== id && (s.approvals.some((a) => a.botId === b.id) || s.decisions.some((d) => d.botId === b.id)));
	};
	return (
		<If when={waiting()}>
			{(bot) => (
				<View class="px-3 pb-2">
					<View class={COLUMN}>
						<Arrive>
							<View class={`flex-row items-center gap-2 rounded-(--radius-card) bg-muted ${pointer ? "px-3 py-1.5" : "px-4 py-2"}`} style={{ borderCurve: "continuous" }} testID="other-bot-waiting">
								<Icon name="bot" size={14} tone="muted" />
								<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-sm"} text-foreground`}>{t("thread.otherWaiting", { bot: bot().name })}</Text>
								<Button label={t("thread.review")} size="sm" variant="tinted" onPress={() => selectBot(bot().id)} testID="review-other-bot" />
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
	const pending = () => appState()?.approvals[0];
	return (
		<If when={pending()}>
			{(a) => (
				<View class="px-3 pb-2">
					<View class={COLUMN}>
						<ApprovalBody approval={a()} />
					</View>
				</View>
			)}
		</If>
	);
}

export function Composer(props: { onSent?: () => void }) {
	const hasDraft = signal(false);
	const sending = signal(false);
	let field: ComposerFieldRef | undefined;
	effect(() => {
		const seed = composerSeed();
		if (!seed) return;
		untracked(() => {
			field?.setText(seed.text);
			composerSeed.set(null);
		});
	});
	effect(() => {
		const citation = citing();
		if (!citation) return;
		untracked(() => {
			if (!away()) field?.insertCitation(citation);
			citing.set(null);
		});
	});
	const busy = () => liveState().busy;
	// A hub bot's composer is off while the Mac can't be reached (devices.md "Using a hub's bots").
	const away = () => currentHub() !== null && currentHubReach()?.reach !== "connected";
	const send = async () => {
		const message = field?.message();
		if (!field || !message?.text || sending() || away()) return;
		if (!currentHub() && !hasModelKey()) {
			toastError(t("thread.needsKey"), t("thread.needsKeyDetail"));
			return;
		}
		sending.set(true);
		const from = field;
		const previous = from.take();
		try {
			await submit(message.text, "typed", message.citations);
			props.onSent?.();
		} catch (error) {
			from.restore(previous);
			toastError(t("common.sendFailed"), errorText(error));
		} finally {
			sending.set(false);
		}
	};
	const stop = () => void request("stop").catch(() => {});
	return (
		<View
			class={`flex-row items-end gap-1.5 rounded-(--radius-lg) p-1 ${glassFill}`}
			style={[{ borderCurve: "continuous" }, glass("regular")]}
			testID="composer"
		>
			{/* Switching bots, this device's or a hub's, replaces the history, the draft and the Board together: each bot
			    gets a field of its own, so undo never brings back another's draft. */}
			<Each of={[`${currentHub() ?? ""}:${currentBot()}`]} key={(bot) => bot}>
				{() => (
					<ComposerField
						ref={(f) => {
							field = f;
							untracked(() => hasDraft.set(false));
						}}
						onChange={(has) => hasDraft.set(has)}
						onSubmit={() => void send()}
						placeholder={away() ? t("thread.unreachable", { mac: currentHubReach()?.hubName ?? t("thread.theMac") }) : busy() ? t("thread.redirect") : t("thread.placeholder", { bot: currentBotTitle() })}
						disabled={away()}
					/>
				)}
			</Each>
			<If when={busy()}>
				<IconButton icon="square" label={t("thread.stop")} variant="secondary" shape="round" onPress={stop} testID="stop" />
			</If>
			<If when={!busy() || hasDraft()}>
				<IconButton
					icon="arrow-up"
					label={t("common.send")}
					variant="primary"
					shape="round"
					disabled={!hasDraft() || away()}
					loading={sending()}
					onPress={() => void send()}
					testID="send"
				/>
			</If>
		</View>
	);
}

/** `onAbout` opens a bot's page. */
export function ThreadView(props: { topInset?: number; onAbout?: (id: string) => void }) {
	let list: ListRef | undefined;
	/** Whose Thread it is: a bot of this device's, or of a hub's. */
	const thread = () => `${currentHub() ?? ""}/${currentBot()}`;
	/** It opens at its end, whichever bot's it is. */
	const atEnd = linkedSignal(() => {
		thread();
		return true;
	});
	const dock = signal(120);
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
	const rows = (): RowData[] => {
		const items = threadItems() as RowData[];
		const out: RowData[] = items.length === 0 && !liveState().busy ? [{ kind: "empty", id: "empty" }] : [...items];
		if (liveState().live) out.push({ kind: "live", id: "live" });
		if (liveState().failure && !liveState().busy) out.push({ kind: "failure", id: "failure" });
		return out;
	};
	const empty = () => threadItems().length === 0 && !liveState().busy;

	// ---- the message rail and ⌥⌘↑ ⌥⌘↓ (the Mac; DESIGN.md "Message rail") ----
	const width = signal(0);
	const gutter = () => (width() - COLUMN_WIDTH) / 2;
	/** Your messages and the row each is in. */
	const messages = computed(() => {
		if (!platform.desktop) return [];
		const out: { key: string; label: string; row: number }[] = [];
		threadItems().forEach((item, row) => {
			if (item.kind === "user") out.push({ key: item.id, label: plainMessage(item.text, item.citations).slice(0, 200).replace(/\s+/g, " ").trim(), row });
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
		const row = rows().findIndex((item) => item.id === topRow());
		// Leaving the end, until the top row is read.
		if (row < 0) return all.length - 1;
		return Math.max(0, all.findLastIndex((m) => m.row <= row));
	});
	/** The start of the answer to a message: of the one being written, for the last. */
	const answerTo = (index: number) => {
		const all = messages();
		const from = all[index]?.row;
		if (from === undefined) return "";
		const answer = threadItems().slice(from + 1, all[index + 1]?.row).find((item) => item.kind === "answer");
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
				if (at) topRow.set(rows()[at.index]?.id ?? null);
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
			const index = rows().findIndex((row) => holdsEntry(row, target.entry));
			if (index < 0) return;
			going = undefined;
			wheeled = undefined;
			atEnd.set(false);
			list?.scrollToIndex({ index, viewPosition: 0, viewOffset: -((props.topInset ?? 0) + 8) });
		});
	});
	const bottomInset = () => (pointer ? 12 : Math.max(safeArea().bottom, keyboardFrame().height) + 8);
	return (
		<View class="flex-1" onLayout={({ bounds }) => width.set(bounds.size.width)}>
			<If
				when={!empty()}
				else={
					<View class="flex-1" style={{ paddingTop: props.topInset ?? 0, paddingBottom: 96 }}>
						<If when={currentBotRecord() && currentBot() !== DEFAULT_BOT} else={<EmptyThread />}>
							<EmptyBotThread bot={currentBotRecord()!} onAbout={props.onAbout} />
						</If>
					</View>
				}
			>
				{/* A list of its own for each bot, so its Thread opens at the end and never where the last one was. */}
				<Each of={[thread()]} key={(id) => id}>
					{() => (
						<List
							ref={list}
							each={rows()}
							keyExtractor={(row) => row.id}
							estimatedItemSize={80}
							initialScrollAtEnd
							// The list follows its end while the reader is there: a streamed answer, a new card, a taller dock.
							maintainVisibleContentPosition={{ autoscrollToBottomThreshold: NEAR_END, animated: true }}
							keyboardDismissMode="interactive"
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
							contentStyle={{ paddingTop: (props.topInset ?? 0) + 8, paddingBottom: dock() + 16 }}
							class="flex-1"
							testID="thread"
						>
							{(row) => <ThreadRow row={row()} />}
						</List>
					)}
				</Each>
			</If>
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
				<If when={!atEnd() && !empty()}>
					<View class="items-center pb-2" style={{ pointerEvents: "box-none" }}>
						<IconButton icon="arrow-down" label={t("thread.latest")} variant="glass" shape="round" onPress={() => toEnd()} testID="jump-latest" />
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
