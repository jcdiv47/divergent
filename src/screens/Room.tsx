// A room (docs/DESIGN.md "Bot rooms"): the members above the messages, each bot's reply with its name and a Reply
// button, your own posts on the right, and a composer that stays reachable with the selected reply and a way to cancel
// it above the field. Mentions choose who speaks first.

import { effect, type InputRef, keyboardFrame, resource, safeArea, Scroll, type ScrollRef, signal, Text, untracked, View } from "nsh";
import { Input } from "nsh/base";
import { t } from "nsh/i18n";
import { DEFAULT_BOT, deviceState, requestFor, requestId, type RoomMessage } from "../agent";
import { say } from "../said";
import { Page } from "../components/Page";
import { Arrive, Badge, Button, glass, glassFill, Icon, IconButton, pointer, Spinner, toastError } from "../ui";

const continuous = { borderCurve: "continuous" } as const;
const POST_LIMIT = 4000;

export function RoomPage(props: { id: string }) {
	const room = () => deviceState()?.rooms.find((r) => r.id === props.id);
	const page = resource(
		() => [props.id, room()?.rev ?? -1] as const,
		([id]) => requestFor<{ messages: RoomMessage[]; hasEarlier: boolean }>(DEFAULT_BOT, "room", { op: "read", roomId: id }),
	);
	/** What Show Earlier Messages loaded, and whether there is more before it. */
	const older = signal<{ messages: RoomMessage[]; hasEarlier: boolean } | null>(null);
	const hasEarlier = () => older()?.hasEarlier ?? page()?.hasEarlier ?? false;
	const loadingEarlier = signal(false);
	const messages = () => {
		const latest = page()?.messages ?? [];
		const seen = new Set(latest.map((m) => m.id));
		return [...(older()?.messages ?? []).filter((m) => !seen.has(m.id)), ...latest];
	};
	const loadEarlier = async () => {
		const first = messages()[0];
		if (!first) return;
		loadingEarlier.set(true);
		try {
			const before = await requestFor<{ messages: RoomMessage[]; hasEarlier: boolean }>(DEFAULT_BOT, "room", { op: "read", roomId: props.id, before: first.id });
			older.update((o) => ({ messages: [...before.messages, ...(o?.messages ?? [])], hasEarlier: before.hasEarlier }));
		} finally {
			loadingEarlier.set(false);
		}
	};
	const replyTo = signal<RoomMessage | null>(null);
	let scroll: ScrollRef | undefined;
	let nearEnd = true;
	// Follow the end of the list when already near it.
	effect(() => {
		messages().length;
		if (nearEnd) setTimeout(() => scroll?.scrollToEnd({ animated: true }), 60);
	});
	const discussion = () => room()?.discussion ?? null;
	const status = () => {
		const d = discussion();
		if (!d) return t("room.status.start");
		if (d.status === "running") return d.currentName ? t("room.status.answering", { round: d.round, bot: d.currentName }) : t("room.status.round", { round: d.round });
		return typeof d.endedReason === "object" && d.endedReason ? say(d.endedReason) : d.endedReason === "Stopped" ? t("room.status.stopped") : d.endedReason ? t("room.status.endedReason", { reason: d.endedReason.toLowerCase() }) : t("room.status.ended");
	};
	return (
		<Page title={room()?.name ?? t("room.title")} scroll={false} testID="room">
			<View class="flex-1">
				<View class={`border-b border-hairline ${pointer ? "px-6 py-3" : "px-4 py-3"}`}>
					<View class="w-full max-w-[768px] self-center gap-2">
					<View class="flex-row flex-wrap items-center gap-1.5" accessibilityLabel={t("room.members", { names: (room()?.members ?? []).map((m) => say(m.name)).join(t("list.separator")) })}>
						<Icon name="users" size={14} tone="muted" />
						<Each of={room()?.members ?? []} key={(m) => m.id}>
							{(m) => <Badge label={say(m().name)} />}
						</Each>
					</View>
					<View class="flex-row items-center gap-2">
						<If when={discussion()?.status === "running"}>
							<Spinner size={12} tone="muted" />
						</If>
						<Text role="status" class="flex-1 text-xs text-muted-foreground" testID="room-status">
							{status()}
						</Text>
						<If when={discussion()?.status === "running"}>
							<Button label={t("room.stop")} size="sm" variant="outline" onPress={() => void requestFor(DEFAULT_BOT, "room", { op: "stop", roomId: props.id }).catch((e) => toastError(t("room.stopFailed"), String(e?.message ?? e)))} testID="stop-discussion" />
						</If>
					</View>
					</View>
				</View>
				<Scroll
					ref={(r) => (scroll = r)}
					class="flex-1"
					contentClass={`gap-3 ${pointer ? "px-6 py-4" : "px-4 py-4"}`}
					onScroll={(e) => {
						nearEnd = e.offset.y + e.size.height >= e.contentSize.height - 80;
					}}
					keyboardShouldPersistTaps="handled"
				>
					<View class="w-full max-w-[768px] self-center gap-3">
						<If when={hasEarlier()}>
							<Button label={t("room.earlier")} size="sm" variant="ghost" loading={loadingEarlier()} onPress={() => void loadEarlier()} class="self-center" />
						</If>
						<If when={page() === undefined && messages().length === 0}>
							<View class="items-center">
								<Spinner size={16} tone="muted" />
							</View>
						</If>
						<Each of={messages()} key={(m) => m.id}>
							{(m) => <RoomLine message={m()} onReply={() => replyTo.set(m())} />}
						</Each>
					</View>
				</Scroll>
				<RoomComposer roomId={props.id} replyTo={replyTo()} onCancelReply={() => replyTo.set(null)} onSent={() => (nearEnd = true)} />
			</View>
		</Page>
	);
}

function RoomLine(props: { message: RoomMessage; onReply: () => void }) {
	const m = () => props.message;
	const quote = () =>
		m().replyToText ? (
			<Text class="text-xs text-muted-foreground line-clamp-2">{`↳ ${say(m().replyToText)}`}</Text>
		) : null;
	if (m().author === "system") {
		return (
			<Arrive>
				<Text class="self-center text-center text-xs text-muted-foreground">{say(m().text)}</Text>
			</Arrive>
		);
	}
	if (m().author === "user") {
		return (
			<Arrive>
				<View class="items-end gap-1 pl-12">
					{quote()}
					<View class="max-w-full rounded-(--radius-lg) bg-bubble px-3.5 py-2" style={continuous}>
						<Text class={`${pointer ? "text-[14px] leading-[1.45]" : "text-base leading-[1.4]"} text-bubble-foreground`}>{say(m().text)}</Text>
					</View>
				</View>
			</Arrive>
		);
	}
	return (
		<Arrive>
			<View class="gap-1 pr-6" testID={`room-line-${m().id}`}>
				<View class="flex-row items-center gap-2">
					<View class="size-5 items-center justify-center rounded-full bg-primary">
						<Text class="text-[10px] font-semibold text-primary-foreground">{say(m().authorName).slice(0, 1)}</Text>
					</View>
					<Text class="text-[13px] font-semibold text-foreground">{say(m().authorName)}</Text>
					<View class="flex-1" />
					<Button label={t("room.reply")} size="sm" variant="ghost" onPress={props.onReply} testID={`reply-${m().id}`} />
				</View>
				{quote()}
				<Text class={`${pointer ? "text-[14px] leading-[1.5]" : "text-base leading-[1.45]"} text-foreground`}>{say(m().text)}</Text>
			</View>
		</Arrive>
	);
}

function RoomComposer(props: { roomId: string; replyTo: RoomMessage | null; onCancelReply: () => void; onSent: () => void }) {
	const draft = signal("");
	const sending = signal(false);
	const error = signal<string | null>(null);
	let input: InputRef | undefined;
	// Replying to a line focuses the message field.
	effect(() => {
		if (props.replyTo) untracked(() => input?.focus());
	});
	const send = async () => {
		const text = draft().trim();
		if (!text || sending()) return;
		if (text.length > POST_LIMIT) {
			error.set(t("room.tooLong", { count: POST_LIMIT }));
			return;
		}
		sending.set(true);
		error.set(null);
		try {
			await requestFor(DEFAULT_BOT, "room", { op: "post", roomId: props.roomId, text, replyTo: props.replyTo?.id, requestId: requestId("room-post") });
			// Errors and unsent text stay together: the draft clears only once the room took the post.
			draft.set("");
			props.onCancelReply();
			props.onSent();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			sending.set(false);
		}
	};
	const bottom = () => (pointer ? 12 : Math.max(safeArea().bottom, 8) + keyboardFrame().height);
	return (
		<View class={pointer ? "px-6 pt-2" : "px-3 pt-2"} style={{ paddingBottom: bottom() }}>
			<View class="w-full max-w-[768px] self-center gap-1.5">
				<If when={props.replyTo}>
					{(r) => (
						<View class="flex-row items-center gap-2 rounded-(--radius) bg-muted px-3 py-1.5" style={continuous} testID="room-reply-quote">
							<Icon name="corner-down-right" size={13} tone="muted" />
							<Text class="flex-1 text-xs text-muted-foreground line-clamp-1">{t("room.replyingTo", { name: say(r().authorName) || t("room.aMessage"), text: say(r().text) })}</Text>
							<IconButton icon="x" label={t("room.cancelReply")} size="sm" onPress={props.onCancelReply} />
						</View>
					)}
				</If>
				<If when={error()}>
					<Text class="text-xs text-destructive">{error()!}</Text>
				</If>
				<View class={`flex-row items-end gap-1.5 rounded-(--radius-lg) p-1 ${glassFill}`} style={[continuous, glass("regular")]}>
					<Input
						ref={(r) => (input = r)}
						value={draft()}
						onChange={({ value }) => {
							draft.set(value);
							error.set(null);
						}}
						onSubmit={() => void send()}
						multiline
						submitBehavior={pointer ? "submit" : "newline"}
						placeholder={t("room.placeholder")}
						accessibilityLabel={t("room.message")}
						testID="room-input"
						class={`flex-1 bg-transparent px-3 text-foreground ${pointer ? "min-h-9 py-2 text-[14px]" : "min-h-10 py-2.5 text-base"} max-h-40`}
					/>
					<IconButton icon="arrow-up" label={t("common.send")} variant="primary" shape="round" disabled={!draft().trim()} loading={sending()} onPress={() => void send()} testID="room-send" />
				</View>
			</View>
		</View>
	);
}
