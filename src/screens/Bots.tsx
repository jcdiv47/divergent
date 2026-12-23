// Settings → Bots (bots.md, DESIGN.md "Managing bots"): the bots and rooms, a page per bot, and the sheet that makes a
// bot or edits one's name, look and purpose. Opening a bot's page never switches to it: Message does.

import { AlertDialog } from "nsh/base";
import { computed, type InputRef, keyboardFrame, platform, Scroll, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { type Bot, confirmedFor, currentBot, currentHub, currentHubReach, DEFAULT_BOT, deviceKind, deviceState, hubState, requestFor, selectBot } from "../agent";
import { botActivity } from "../components/BotMenu";
import { avatarOf, freeColor, lookOf } from "../components/look";
import { Page } from "../components/Page";
import { errorText } from "../errors";
import { back, openPlace, openRoom, push, type Route, showMainWindow } from "../nav";
import { plural } from "../language";
import { say } from "../said";
import { Directions, knowledgeOf, Memory } from "./Memory";
import { BotAvatar, Button, ContextMenu, Field, FormSheet, Group, type Look, LookPicker, MenuItem, pointer, Row, Switch, TextArea, toast, toastError } from "../ui";

/** The most bots a device keeps; the agent refuses more. */
const BOT_LIMIT = 9;

const request = <T = unknown>(type: string, body: Record<string, unknown>) => requestFor<T>(DEFAULT_BOT, type, body);
const theMac = () => currentHubReach()?.hubName ?? t("settings.hub.theMac");

// ---- where a bot's page and the sheet show -------------------------------------

/** The bot's page open in the Mac's Settings window, which has no page stack of its own. */
export const botOpen = signal<Omit<Extract<Route, { name: "bot" }>, "name"> | null>(null);

function openBot(id: string, hub?: string, page?: "directions" | "memory") {
	removed.set(null);
	if (platform.desktop) botOpen.set({ id, hub, page });
	else push({ name: "bot", id, hub, page });
}

/** Shows a bot's Thread, in the main window. */
function message(id: string, hub?: string) {
	selectBot(id, hub ?? null);
	openPlace("thread");
	if (platform.desktop) showMainWindow();
}

/** What the last removal did with the bot's folder; the list says it until you go on. */
const removed = signal<string | null>(null);

type Draft = { bot?: Bot; name: string; look: Look; description: string };
/** The sheet being filled in, in the window it was opened from. */
const sheet = signal<{ window: "main" | "settings"; draft: Draft } | null>(null);
const settingsWindow = () => (platform.desktop ? "settings" : "main");

/** Opens the New Bot sheet over the main window (the bot menu) or Settings. */
export function newBot(window: "main" | "settings" = "main") {
	const bots = untracked(deviceState)?.bots ?? [];
	if (bots.length >= BOT_LIMIT) return toastError(t("settings.bots.full"));
	removed.set(null);
	sheet.set({ window, draft: { name: "", look: { color: freeColor(bots) }, description: "" } });
}

const editBot = (bot: Bot) => sheet.set({ window: settingsWindow(), draft: { bot, name: bot.name, look: lookOf(bot), description: bot.description } });

// ---- the list --------------------------------------------------------------

/** The page: the bots and rooms, or in the Mac's Settings window the open bot in their place. */
export function BotsPage() {
	return (
		<If when={platform.desktop && botOpen()} else={<BotList />}>
			{/* A page of its own for each bot: About can go from one to another, and what is typed for one stays with it. */}
			<Each of={[`${botOpen()!.hub ?? ""}/${botOpen()!.id}`]} key={(key) => key}>
				{() => <BotPage id={botOpen()!.id} hub={botOpen()!.hub} page={botOpen()!.page} onBack={() => botOpen.set(botOpen()?.page ? { id: botOpen()!.id } : null)} />}
			</Each>
		</If>
	);
}

function BotList() {
	const bots = () => deviceState()?.bots ?? [];
	const rooms = () => deviceState()?.rooms ?? [];
	const newRoom = signal(false);
	const isShown = (b: Bot, hub: string | null) => currentHub() === hub && b.id === currentBot();
	return (
		<Page title={t("settings.category.bots")} grouped testID="bots">
			<Group note={removed() ?? t("settings.bots.note")}>
				<Each of={bots()} key={(b) => b.id}>
					{(b, i) => (
						<ContextMenu
							trigger={
								<Row
									first={i() === 0}
									title={b().name}
									detail={[b().description, botActivity(b())].filter(Boolean).join(" · ") || undefined}
									avatar={avatarOf(b())}
									value={isShown(b(), null) ? t("settings.bots.current") : b().id === DEFAULT_BOT ? t("common.default") : undefined}
									chevron
									onPress={() => openBot(b().id)}
									testID={`bots-${b().id}`}
								/>
							}
							items={[
								{ id: "message", label: t("settings.bots.message"), icon: "bubble.left" },
								{ id: "edit", label: t("settings.bots.edit"), icon: "pencil" },
							]}
							onSelect={(id) => (id === "message" ? message(b().id) : editBot(b()))}
						>
							<MenuItem label={t("settings.bots.message")} icon="message-circle" onSelect={() => message(b().id)} />
							<MenuItem label={t("settings.bots.edit")} icon="pencil" onSelect={() => editBot(b())} />
						</ContextMenu>
					)}
				</Each>
				<If when={bots().length < BOT_LIMIT} else={<Row title={t("settings.bots.full")} icon="info" lane="avatar" />}>
					<Row title={t("settings.bots.new")} icon="plus" iconTone="primary" lane="avatar" onPress={() => newBot(settingsWindow())} testID="new-bot" />
				</If>
			</Group>
			<If when={currentHubReach()?.paired && hubState()}>
				{/* A paired Mac's bots, read-only: their settings are changed on the Mac (devices.md "Using a hub's bots"). */}
				<Group title={t("bots.onHub", { mac: theMac() })} note={t("settings.bots.onHubNote", { mac: theMac() })}>
					<Each of={hubState()?.bots ?? []} key={(b) => b.id}>
						{(b, i) => (
							<Row
								first={i() === 0}
								title={b().name}
								detail={b().description || undefined}
								avatar={avatarOf(b())}
								value={isShown(b(), currentHubReach()?.hubId ?? null) ? t("settings.bots.current") : undefined}
								chevron
								onPress={() => openBot(b().id, currentHubReach()?.hubId ?? undefined)}
								testID={`hub-bots-${b().id}`}
							/>
						)}
					</Each>
				</Group>
			</If>
			<Group title={t("settings.rooms.title")} note={t("settings.rooms.note")}>
				<Each of={rooms()} key={(r) => r.id}>
					{(r, i) => (
						<Row
							first={i() === 0}
							title={r().name}
							detail={r().members.map((m) => say(m.name)).join(t("list.separator"))}
							icon="users"
							lane="avatar"
							chevron
							onPress={() => showRoom(r().id)}
							testID={`rooms-${r().id}`}
						/>
					)}
				</Each>
				<Row first={rooms().length === 0} title={t("settings.rooms.new")} icon="plus" iconTone="primary" lane="avatar" onPress={() => newRoom.update((v) => !v)} testID="new-room" />
			</Group>
			<If when={newRoom()}>
				<NewRoom
					onDone={(id) => {
						newRoom.set(false);
						if (id) showRoom(id);
					}}
				/>
			</If>
		</Page>
	);
}

/** A room shows in the main window, which the Mac's Settings window stands apart from. */
function showRoom(id: string) {
	openRoom(id);
	if (platform.desktop) showMainWindow();
}

function NewRoom(props: { onDone: (id?: string) => void }) {
	const name = signal("");
	const members = signal<string[]>([]);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const create = async () => {
		busy.set(true);
		error.set(null);
		try {
			const { id } = await request<{ id: string }>("room", { op: "create", name: name(), members: members() });
			props.onDone(id);
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<Group title={t("settings.rooms.new")} note={t("settings.rooms.newNote")}>
			<View class={pointer ? "p-3" : "p-4"}>
				<Field label={t("common.name")} value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder={t("settings.rooms.placeholder")} autoCapitalize="sentences" error={error()} testID="new-room-name" />
			</View>
			<Each of={deviceState()?.bots ?? []} key={(b) => b.id}>
				{(b) => (
					<Row
						title={b().name}
						detail={b().handoffs ? b().description || undefined : t("settings.rooms.handoffsOff")}
						avatar={avatarOf(b())}
						action={<Switch hideLabel label={b().name} disabled={!b().handoffs} checked={members().includes(b().id)} onChange={(on) => members.update((list) => (on ? [...list, b().id] : list.filter((id) => id !== b().id)))} testID={`room-member-${b().id}`} />}
					/>
				)}
			</Each>
			<View class={`flex-row gap-2 ${pointer ? "p-3" : "p-4"}`}>
				<Button label={t("settings.rooms.create")} variant="primary" size="sm" loading={busy()} disabled={!name().trim() || members().length < 2} onPress={() => void create()} testID="create-room" />
				<Button label={t("common.cancel")} size="sm" onPress={() => props.onDone()} />
			</View>
		</Group>
	);
}

/** What a bot is doing, standing on its own line rather than after its purpose. */
const sentence = (text: string) => text.slice(0, 1).toUpperCase() + text.slice(1);

// ---- a bot's page ------------------------------------------------------------

/** A bot's page, or its Directions or Memory above it. */
export function BotPage(props: { id: string; hub?: string; page?: "directions" | "memory"; onBack?: () => void }) {
	return (
		<If when={props.page} else={<BotOverview id={props.id} hub={props.hub} onBack={props.onBack} />}>
			<Page title={t("settings.bots.pageOf", { page: t(`settings.category.${props.page!}`), bot: deviceState()?.bots.find((b) => b.id === props.id)?.name ?? "" })} grouped onBack={props.onBack} testID={`bot-${props.page}`}>
				<If when={props.page === "directions"} else={<Memory bot={props.id} />}>
					<Directions bot={props.id} />
				</If>
			</Page>
		</If>
	);
}

/** One bot: who it is, Message and Edit, then what this device's bots let you change. A paired Mac's is read-only. */
function BotOverview(props: { id: string; hub?: string; onBack?: () => void }) {
	// Kept while it is being removed: its record goes before the page does.
	let last: Bot | undefined;
	const bot = () => (last = (props.hub ? hubState() : deviceState())?.bots.find((b) => b.id === props.id) ?? last);
	const leave = () => (props.onBack ? props.onBack() : back());
	return (
		// No title in the bar: the name stands under the avatar.
		<Page title="" grouped onBack={props.onBack} testID="bot-page">
			<If when={bot()}>
				<View class="items-center gap-3 pt-2">
					<BotAvatar {...avatarOf(bot()!)} size="xl" />
					<View class="items-center gap-1 px-4">
						<Text role="header" class={`${pointer ? "text-lg" : "text-2xl"} text-center font-semibold text-foreground`}>{bot()!.name}</Text>
						<If when={bot()!.description}>
							<Text class={`${pointer ? "text-[13px]" : "text-[15px]"} text-center leading-snug text-muted-foreground`}>{bot()!.description}</Text>
						</If>
						<If when={!props.hub && botActivity(bot()!)}>
							<Text class={`${pointer ? "text-xs" : "text-[13px]"} font-medium text-primary`}>{sentence(botActivity(bot()!)!)}</Text>
						</If>
					</View>
					<View class="flex-row gap-2">
						<Button label={t("settings.bots.message")} icon="message-circle" variant="primary" onPress={() => message(props.id, props.hub)} testID="bot-message" />
						<If when={!props.hub}>
							<Button label={t("settings.bots.edit")} icon="pencil" onPress={() => editBot(bot()!)} testID="bot-edit" />
						</If>
					</View>
				</View>
				<If when={props.hub} else={<BotControls bot={bot()!} onRemoved={leave} />}>
					<Group title={t("settings.hub.bot")} note={t("settings.hub.note", { bot: bot()!.name, mac: theMac() })} testID="hub-bot">
						<Row first title={t("settings.hub.runsOn")} value={theMac()} icon="monitor" />
						<If when={bot()!.persona}>
							<Row title={t("settings.persona.title")} detail={bot()!.persona} icon="user-round" />
						</If>
					</Group>
				</If>
			</If>
		</Page>
	);
}

function BotControls(props: { bot: Bot; onRemoved: () => void }) {
	const persona = signal<string | null>(null);
	const knowledge = knowledgeOf(() => props.bot.id);
	/** What is there, in a word; nothing until it is known. */
	const facts = () => {
		const k = knowledge();
		const n = k?.facts.length;
		if (!n) return k?.skills.length === 0 ? t("settings.bots.none") : undefined;
		return t(`settings.bots.facts.${plural(n)}`, { count: n });
	};
	const saving = signal(false);
	const removing = signal(false);
	const save = (body: Record<string, unknown>) => request("bot-save", { op: "edit", botId: props.bot.id, ...body });
	const change = (body: Record<string, unknown>) => void save(body).catch((e) => toastError(t("settings.bots.changeFailed"), errorText(e)));
	const savePersona = async () => {
		saving.set(true);
		try {
			await save({ persona: persona() });
			persona.set(null);
		} catch (e) {
			toastError(t("settings.bots.changeFailed"), errorText(e));
		} finally {
			saving.set(false);
		}
	};
	const remove = async () => {
		const { id, name } = props.bot;
		const { action } = await AlertDialog.show({
			title: t("settings.bots.removeTitle", { name }),
			description: t("settings.bots.removeDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "remove", label: t("settings.bots.remove"), role: "destructive" },
			],
		});
		if (action !== "remove") return;
		removing.set(true);
		try {
			const reply = await confirmedFor<{ name: string; folder: string; where: string }>(DEFAULT_BOT, "bot-save", { op: "remove", botId: id }, t("auth.remove", { name }));
			if (reply === undefined) return;
			const { folder, where } = reply.result;
			removed.set(t(`settings.bots.removed.${where !== "trash" ? "kept" : deviceKind() === "mac" ? "trash" : "files"}`, { name, folder }));
			if (!untracked(currentHub) && untracked(currentBot) === id) selectBot(DEFAULT_BOT);
			props.onRemoved();
		} catch (e) {
			toastError(t("settings.bots.removeFailed", { name }), errorText(e));
		} finally {
			removing.set(false);
		}
	};
	return (
		<>
			<Group title={t("settings.persona.title")} note={t("settings.persona.note", { bot: props.bot.name })}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<TextArea label={t("settings.persona.title")} variant="field" value={persona() ?? props.bot.persona} onChange={(v) => persona.set(v)} placeholder={t("settings.persona.placeholder")} testID="bot-persona" />
					<If when={persona() !== null && persona() !== props.bot.persona}>
						<Button label={t("common.save")} variant="primary" size="sm" loading={saving()} onPress={() => void savePersona()} class="self-start" testID="bot-persona-save" />
					</If>
				</View>
			</Group>
			<Group>
				<Row first title={t("settings.category.directions")} icon="shield-check" value={knowledge()?.directions.trim() === "" ? t("settings.bots.none") : undefined} chevron onPress={() => openBot(props.bot.id, undefined, "directions")} testID="bot-directions" />
				<Row title={t("settings.category.memory")} icon="brain" value={facts()} chevron onPress={() => openBot(props.bot.id, undefined, "memory")} testID="bot-memory" />
			</Group>
			<Group title={t("settings.bots.tools")} note={t("settings.bots.toolsNote")}>
				<Each of={deviceState()?.accessGroups ?? []} key={(g) => g.id}>
					{(g, i) => <Row first={i() === 0} title={say(g().title)} detail={say(g().detail)} action={<Switch hideLabel label={say(g().title)} checked={props.bot.access[g().id] === true} onChange={(on) => change({ access: { [g().id]: on } })} testID={`access-${g().id}`} />} />}
				</Each>
			</Group>
			<Group title={t("settings.bots.others")}>
				<Row first title={t("settings.bots.handoffs")} detail={t("settings.bots.handoffsBoth")} action={<Switch hideLabel label={t("settings.bots.handoffs")} checked={props.bot.handoffs} onChange={(on) => change({ handoffs: on })} testID="bot-handoffs" />} />
			</Group>
			<If when={props.bot.id !== DEFAULT_BOT}>
				<View class="items-start">
					<Button label={t("settings.bots.removeButton")} variant="danger" size="sm" loading={removing()} onPress={() => void remove()} testID="remove-bot" />
				</View>
			</If>
		</>
	);
}

// ---- New Bot and Edit ----------------------------------------------------------

/** New Bot, or Edit for one there is. Each window has one, and shows it when it was opened from there. `onCreated`: the
 * main window's way to the new bot's page. */
export function BotSheet(props: { window: "main" | "settings"; onCreated?: (id: string) => void }) {
	const busy = signal(false);
	const error = signal<string | null>(null);
	let purpose: InputRef | undefined;
	// Computed, as `named` below: read from the draft directly, each letter typed would present the sheet and build its
	// fields again, dropping the focus.
	const open = computed(() => sheet()?.window === props.window);
	// The last draft stays drawn while the sheet closes.
	let last: Draft = { name: "", look: { color: "blue" }, description: "" };
	const draft = () => (last = (open() && sheet()?.draft) || last);
	const set = (change: Partial<Draft>) => {
		error.set(null);
		sheet.update((s) => s && { ...s, draft: { ...s.draft, ...change } });
	};
	/** Jarvis keeps its name. */
	const named = computed(() => draft().bot?.id !== DEFAULT_BOT);
	const close = () => {
		error.set(null);
		sheet.set(null);
	};
	const commit = async () => {
		const { bot, name, look, description } = untracked(draft);
		if (busy() || !name.trim()) return;
		busy.set(true);
		error.set(null);
		try {
			if (bot) {
				await request("bot-save", { op: "edit", botId: bot.id, ...(bot.id !== DEFAULT_BOT && { name }), look, description });
				close();
			} else {
				const { id } = await request<{ id: string }>("bot-save", { op: "create", name, look, description });
				close();
				toast({ title: t("settings.bots.ready", { name: name.trim() }), description: t("settings.bots.readyDetail") });
				(props.onCreated ?? openBot)(id);
			}
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<FormSheet
			open={open()}
			onClose={close}
			title={draft().bot ? t("settings.bots.editTitle", { name: draft().bot!.name }) : t("settings.bots.new")}
			commitLabel={draft().bot ? t("common.save") : t("settings.bots.create")}
			busy={busy()}
			disabled={!draft().name.trim()}
			onCommit={() => void commit()}
			testID="bot-sheet"
			commitTestID={draft().bot ? "save-bot" : "create-bot"}
		>
			<Scroll class={pointer ? "-mx-1 shrink" : "-mx-4 flex-1"} contentClass={`gap-4 ${pointer ? "px-1 pb-1" : "px-4"}`} contentStyle={pointer ? undefined : { paddingBottom: keyboardFrame().height + 24 }} keyboardShouldPersistTaps="handled">
				<View class="items-center py-1">
					<BotAvatar name={draft().name} look={draft().look} size="xl" />
				</View>
				<If when={named()}>
					<Field
						label={t("common.name")}
						value={draft().name}
						onChange={(name) => set({ name })}
						placeholder={t("settings.bots.namePlaceholder")}
						autoCapitalize="sentences"
						returnKeyType="next"
						onSubmit={() => purpose?.focus()}
						error={error()}
						autoFocus={!draft().bot}
						testID="bot-name"
					/>
				</If>
				<LookPicker name={draft().name} value={draft().look} onChange={(look) => set({ look })} />
				<Field
					label={t("settings.bots.purpose")}
					value={draft().description}
					onChange={(description) => set({ description })}
					placeholder={t("settings.bots.purposePlaceholder")}
					help={t("settings.bots.purposeHelp")}
					error={named() ? null : error()}
					autoCapitalize="sentences"
					returnKeyType="done"
					onSubmit={() => void commit()}
					ref={(input) => (purpose = input)}
					testID="bot-purpose"
				/>
			</Scroll>
		</FormSheet>
	);
}
