// The Thread: one long conversation with the bot (docs/architecture/app.md "Surfaces"). Rows are keyed and recycled;
// the live run sits at the end; the composer floats on glass over the end of the list and follows the keyboard.

import { cleanup, effect, type InputRef, keyboardFrame, List, type ListRef, platform, safeArea, signal, Text, untracked, View } from "nsh";
import { Input } from "nsh/base";
import { appState, currentBot, currentBotRecord, currentBotTitle, currentHub, currentHubReach, deviceState, hasModelKey, type Item, liveState, request, selectBot, submit, threadItems } from "../agent";
import { Answer, ApprovalBody, CardRow, FailureRow, HandoffRow, LiveProgress, UserMessage } from "../components/thread";
import { composerSeed, openPlace } from "../nav";
import { Arrive, Button, glass, glassFill, Icon, IconButton, liquidGlass, pointer, toastError } from "../ui";

/** The Thread reads in a centred column of at most 768pt on the desktops. */
const COLUMN = "w-full max-w-[768px] self-center";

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
							return liveState().failure ? <FailureRow failure={liveState().failure!} onRetry={() => void request("retry").catch((e) => toastError("Couldn't try again", String(e?.message ?? e)))} /> : null;
						default:
							return null;
					}
				})()}
			</View>
		</View>
	);
}

function EmptyThread() {
	const suggestions = ["What's the weather this weekend?", "Make me a packing checklist for a trip", "Remind me at 6 pm to call Mum", "Track my daily water intake"];
	return (
		<View class="flex-1 items-center justify-center gap-5 px-6 py-16">
			<View class="size-16 items-center justify-center rounded-full bg-primary-wash">
				<Icon name="sparkles" size={30} tone="primary" />
			</View>
			<View class="items-center gap-1.5">
				<Text class={`${pointer ? "text-xl" : "text-2xl"} font-semibold text-foreground`}>How can I help?</Text>
				<Text class="max-w-[420px] text-center text-sm text-muted-foreground">Ask anything. Bigger jobs go to workers, and I'll check in when they're done.</Text>
			</View>
			<View class="w-full max-w-[460px] gap-2">
				<Each of={suggestions}>
					{(s) => <Button label={s()} variant="secondary" onPress={() => void submit(s()).catch((e) => toastError("Couldn't send", String(e?.message ?? e)))} class="self-stretch" />}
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
								<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-sm"} text-foreground`}>{`${bot().name} is waiting on you`}</Text>
								<Button label="Review" size="sm" variant="tinted" onPress={() => selectBot(bot().id)} testID="review-other-bot" />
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
	const draft = signal("");
	const sending = signal(false);
	let input: InputRef | undefined;
	// Switching bots replaces the history, the draft and the Board together.
	effect(() => {
		currentBot();
		untracked(() => draft.set(""));
	});
	effect(() => {
		const seed = composerSeed();
		if (!seed) return;
		untracked(() => {
			draft.set(seed.text);
			composerSeed.set(null);
			input?.focus();
		});
	});
	const busy = () => liveState().busy;
	// A hub bot's composer is off while the Mac can't be reached (devices.md "Using a hub's bots").
	const away = () => currentHub() !== null && currentHubReach()?.reach !== "connected";
	const send = async () => {
		const text = draft().trim();
		if (!text || sending() || away()) return;
		if (!currentHub() && !hasModelKey()) {
			toastError("Add a model key first", "Open Settings → Running and Keys.");
			return;
		}
		sending.set(true);
		const previous = draft();
		draft.set("");
		try {
			await submit(text);
			props.onSent?.();
		} catch (error) {
			draft.set(previous);
			toastError("Couldn't send", error instanceof Error ? error.message : String(error));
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
			<Input
				ref={input}
				value={draft()}
				onChange={({ value }) => draft.set(value)}
				onSubmit={() => void send()}
				multiline
				submitBehavior={pointer ? "submit" : "newline"}
				placeholder={away() ? `${currentHubReach()?.hubName ?? "The Mac"} can't be reached` : busy() ? "Add or redirect…" : `Message ${currentBotTitle()}`}
				disabled={away()}
				accessibilityLabel="Message"
				testID="composer-input"
				class={`flex-1 bg-transparent px-3 text-foreground ${pointer ? "min-h-9 py-2 text-[14px]" : "min-h-10 py-2.5 text-base"} max-h-40`}
			/>
			<If when={busy()}>
				<IconButton icon="square" label="Stop" variant="secondary" shape="round" onPress={stop} testID="stop" />
			</If>
			<If when={!busy() || draft().trim().length > 0}>
				<IconButton
					icon="arrow-up"
					label="Send"
					variant="primary"
					shape="round"
					disabled={!draft().trim() || away()}
					loading={sending()}
					onPress={() => void send()}
					testID="send"
				/>
			</If>
		</View>
	);
}

export function ThreadView(props: { topInset?: number }) {
	let list: ListRef | undefined;
	const atEnd = signal(true);
	const dock = signal(120);
	let lastOffset = 0;
	const rows = (): RowData[] => {
		const items = threadItems() as RowData[];
		const out: RowData[] = items.length === 0 && !liveState().busy ? [{ kind: "empty", id: "empty" }] : [...items];
		if (liveState().live) out.push({ kind: "live", id: "live" });
		if (liveState().failure && !liveState().busy) out.push({ kind: "failure", id: "failure" });
		return out;
	};
	const empty = () => threadItems().length === 0 && !liveState().busy;
	// Follow the end while the reader is there.
	effect(() => {
		rows();
		liveState().live?.text;
		if (!untracked(atEnd)) return;
		const t = setTimeout(() => list?.scrollToEnd({ animated: true }), 30);
		// Rows measure after they arrive: follow once more when they have.
		const late = setTimeout(() => untracked(atEnd) && list?.scrollToEnd({ animated: true }), 300);
		cleanup(() => {
			clearTimeout(t);
			clearTimeout(late);
		});
	});
	const bottomInset = () => (pointer ? 12 : Math.max(safeArea().bottom, keyboardFrame().height) + 8);
	return (
		<View class="flex-1">
			<If
				when={!empty()}
				else={
					<View class="flex-1" style={{ paddingTop: props.topInset ?? 0, paddingBottom: 96 }}>
						<EmptyThread />
					</View>
				}
			>
				<List
					ref={list}
					each={rows()}
					keyExtractor={(row) => row.id}
					estimatedItemSize={80}
					initialScrollAtEnd
					keyboardDismissMode="interactive"
					onScroll={({ offset, contentSize, size }) => {
						// Following stops only when the reader scrolls up; content growing under them never stops it.
						const near = contentSize.height - (offset.y + size.height) < 80;
						if (near) atEnd.set(true);
						else if (offset.y < lastOffset - 2) atEnd.set(false);
						lastOffset = offset.y;
					}}
					contentStyle={{ paddingTop: (props.topInset ?? 0) + 8, paddingBottom: dock() + 16 }}
					class="flex-1"
					testID="thread"
				>
					{(row) => <ThreadRow row={row()} />}
				</List>
			</If>
			<View class="absolute right-0 bottom-0 left-0" style={{ paddingBottom: bottomInset(), pointerEvents: "box-none" }} onLayout={({ bounds }) => dock.set(bounds.size.height)}>
				<If when={!atEnd() && !empty()}>
					<View class="items-center pb-2" style={{ pointerEvents: "box-none" }}>
						<IconButton icon="arrow-down" label="Jump to Latest" variant="glass" shape="round" onPress={() => { atEnd.set(true); list?.scrollToEnd({ animated: true }); }} testID="jump-latest" />
					</View>
				</If>
				<OtherBotWaiting />
				<PendingApproval />
				<View class="px-3">
					<View class={COLUMN}>
						<Composer onSent={() => { atEnd.set(true); list?.scrollToEnd({ animated: true }); }} />
					</View>
				</View>
			</View>
		</View>
	);
}

export { liquidGlass, openPlace, platform };
