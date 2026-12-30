// A room (docs/DESIGN.md "Bot rooms"): the members above the messages, each bot's reply with its name and a Reply
// button, your own posts on the right, and a composer that stays reachable with the selected reply and a way to cancel
// it above the field. Mentions choose who speaks first.

import { effect, keyboardFrame, resource, safeArea, Scroll, type ScrollRef, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { requestId, requestOf, type RoomMessage, SPACE, spaceView } from "../agent";
import { errorText } from "../errors";
import { lookOf } from "../components/look";
import { say } from "../said";
import { followDays, MessageTime } from "../components/MessageTime";
import { Page } from "../components/Page";
import { ReplyStrip } from "../components/ReplyStrip";
import { Badge, Button, Spinner, type TextareaRef } from "nsh-ui";
import { Arrive, BotAvatar, distance, glass, glassFill, Icon, IconButton, panelRadius, pointer, ScrollEdge, TextArea, toastError } from "../ui";

const continuous = { borderCurve: "continuous" } as const;
const POST_LIMIT = 4000;

export function RoomPage(props: { id: string }) {
	const room = () => spaceView()?.rooms.find((r) => r.id === props.id);
	const page = resource(
		() => [props.id, room()?.rev ?? -1] as const,
		([id]) => requestOf<{ messages: RoomMessage[]; hasEarlier: boolean }>(SPACE, "room", { op: "read", roomId: id }),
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
			const before = await requestOf<{ messages: RoomMessage[]; hasEarlier: boolean }>(SPACE, "room", { op: "read", roomId: props.id, before: first.id });
			older.update((o) => ({ messages: [...before.messages, ...(o?.messages ?? [])], hasEarlier: before.hasEarlier }));
		} finally {
			loadingEarlier.set(false);
		}
	};
	const replyTo = signal<RoomMessage | null>(null);
	followDays();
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
				<View class={`border-b border-border ${pointer ? "px-6 py-3" : "px-4 py-3"}`}>
					<View class="w-full max-w-[768px] self-center gap-2">
					<View class="flex-row flex-wrap items-center gap-1.5" accessibilityLabel={t("room.members", { names: (room()?.members ?? []).map((m) => say(m.name)).join(t("list.separator")) })}>
						<Icon name="users" size={14} tone="muted" />
						<Each of={room()?.members ?? []} key={(m) => m.id}>
							{(m) => <Badge variant="secondary">{say(m().name)}</Badge>}
						</Each>
					</View>
					<View class="flex-row items-center gap-2">
						<If when={discussion()?.status === "running"}>
							<Spinner class="size-3 text-muted-foreground" />
						</If>
						<Text role="status" class="flex-1 text-xs text-muted-foreground" testID="room-status">
							{status()}
						</Text>
						<If when={discussion()?.status === "running"}>
							<Button variant="outline" size="sm" onPress={() => void requestOf(SPACE, "room", { op: "stop", roomId: props.id }).catch((e) => toastError(t("room.stopFailed"), errorText(e)))} testID="stop-discussion">{t("room.stop")}</Button>
						</If>
					</View>
					</View>
				</View>
				<View class="flex-1">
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
								<Button variant="ghost" size="sm" loading={loadingEarlier()} onPress={() => void loadEarlier()} class="self-center">{t("room.earlier")}</Button>
							</If>
							<If when={page() === undefined && messages().length === 0}>
								<View class="items-center">
									<Spinner class="size-4 text-muted-foreground" />
								</View>
							</If>
							<Each of={messages()} key={(m) => m.id}>
								{(m) => <RoomLine message={m()} onReply={() => replyTo.set(m())} />}
							</Each>
						</View>
					</Scroll>
					{/* What runs on under the composer dissolves there instead of being cut at a line. */}
					<ScrollEdge edge="bottom" height={0} fade={14} visible />
				</View>
				<RoomComposer roomId={props.id} replyTo={replyTo()} onCancelReply={() => replyTo.set(null)} onSent={() => (nearEnd = true)} />
			</View>
		</Page>
	);
}

function RoomLine(props: { message: RoomMessage; onReply: () => void }) {
	const m = () => props.message;
	const quote = () =>
		m().replyToText ? (
			<View class="max-w-full flex-row items-start gap-1.5">
				<View class="mt-px"><Icon name="corner-down-right" size={13} tone="muted" /></View>
				<Text class="min-w-0 shrink text-xs text-muted-foreground line-clamp-2">{say(m().replyToText)}</Text>
			</View>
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
					<View class="max-w-full rounded-(--panel-radius) bg-bubble px-3.5 py-2" style={continuous}>
						<Text class={`${pointer ? "text-sm leading-[1.45]" : "text-base leading-[1.4]"} text-bubble-foreground`}>{say(m().text)}</Text>
					</View>
					<MessageTime at={m().at} class="px-1" testID={`sent-${m().id}`} />
				</View>
			</Arrive>
		);
	}
	return (
		<Arrive>
			<View class="gap-1" testID={`room-line-${m().id}`}>
				<View class="flex-row items-center gap-2">
					<BotAvatar name={say(m().authorName)} look={lookOf(spaceView()?.bots.find((b) => b.id === m().author) ?? { id: m().author })} size="xs" />
					<Text class="text-[13px] font-semibold text-foreground">{say(m().authorName)}</Text>
					<View class="flex-1" />
					{/* Its word ends where the messages do, its wash a little past them. */}
					<Button variant="ghost" size="sm" class={pointer ? "-me-2.5" : "-me-3"} onPress={props.onReply} testID={`reply-${m().id}`}>{t("room.reply")}</Button>
				</View>
				{quote()}
				<Text class={`${pointer ? "text-sm leading-[1.5]" : "text-base leading-[1.45]"} text-foreground`}>{say(m().text)}</Text>
				<MessageTime at={m().at} testID={`sent-${m().id}`} />
			</View>
		</Arrive>
	);
}

function RoomComposer(props: { roomId: string; replyTo: RoomMessage | null; onCancelReply: () => void; onSent: () => void }) {
	const draft = signal("");
	const sending = signal(false);
	const error = signal<string | null>(null);
	let input: TextareaRef | undefined;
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
			await requestOf(SPACE, "room", { op: "post", roomId: props.roomId, text, replyTo: props.replyTo?.id, requestId: requestId("room-post") });
			// Errors and unsent text stay together: the draft clears only once the room took the post.
			draft.set("");
			props.onCancelReply();
			props.onSent();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			sending.set(false);
		}
	};
	const bottom = () => (pointer ? 12 : Math.max(safeArea().bottom, 8) + keyboardFrame().height);
	return (
		<View class={pointer ? "px-6 pt-2" : "px-4 pt-2"} style={{ paddingBottom: bottom() }}>
			<View class="w-full max-w-[768px] self-center gap-1.5">
				<If when={error()}>
					<Text class="text-xs text-destructive">{error()!}</Text>
				</If>
				<View class={`${panelRadius} p-1 ${glassFill}`} style={[continuous, glass()]}>
					<If when={props.replyTo}>
						{(r) => (
							<Arrive from={distance.label} class="p-0.5">
								<ReplyStrip words={t("room.replyingTo", { name: say(r().authorName) || t("room.aMessage"), text: say(r().text) })} onCancel={props.onCancelReply} testID="room-reply-quote" />
							</Arrive>
						)}
					</If>
					<View class="flex-row items-end gap-1.5">
					<TextArea
						bare
						ref={(node) => (input = node)}
						value={draft()}
						onChange={(value) => {
							draft.set(value);
							error.set(null);
						}}
						onSubmit={() => void send()}
						submitBehavior={pointer ? "submit" : "newline"}
						// A phone's line has no room for how mentions work.
						placeholder={t(pointer ? "room.placeholder" : "room.message")}
						label={t("room.message")}
						testID="room-input"
						maxHeight={160}
						class={`flex-1 px-3 ${pointer ? "py-1.5" : "py-2"}`}
					/>
					<IconButton icon="arrow-up" label={t("common.send")} variant="default" disabled={!draft().trim()} loading={sending()} onPress={() => void send()} testID="room-send" />
					</View>
				</View>
			</View>
		</View>
	);
}
