// A bot's page (bots.md, DESIGN.md "Managing bots"), which stands beside its Thread where there is room, the sheet that
// makes a bot or edits one's name, look and purpose, and the one that makes a room.

import { AlertDialog } from "nsh/base";
import { computed, inputModality, keyboardFrame, Scroll, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { type Bot, confirmedFor, currentBot, inOrder, offers, primaryBot, requestOf, SPACE, spaceView, stateOf } from "../agent";
import { pinAction } from "../components/BotList";
import { SpaceAway } from "../components/SpaceAway";
import { avatarOf, botActivity, freeColor, lookOf } from "../components/look";
import { Page, SidePanel } from "../components/Page";
import { errorText } from "../errors";
import { detailsOpen, openPlace, openPlaceOf, openRoom, type Place, push, roomBeside, showBot, threadUnder, wide } from "../nav";
import { plural } from "../language";
import { say } from "../said";
import { knowledgeOf, Memory, personaDraft } from "./Memory";
import { Button, DropdownMenu, type InputRef, toast } from "nsh-ui";
import { BotAvatar, FormSheet, Group, Icon, IconButton, type Look, LookPicker, MenuItem, pointer, Row, SettingSwitch, TextArea, TextField, toastError } from "../ui";

/** The most bots a space keeps; the agent refuses more. */
const BOT_LIMIT = 9;

const request = <T = unknown>(type: string, body: Record<string, unknown>) => requestOf<T>(SPACE, type, body);

// ---- what the list and the menus do ----------------------------------------------

type Draft = { bot?: Bot; name: string; look: Look; description: string };
/** The New Bot or Edit sheet being filled in, over the main window. */
const sheet = signal<Draft | null>(null);
/** The New Room sheet is open. */
const roomSheet = signal(false);

export function newBot() {
	const bots = untracked(spaceView)?.bots ?? [];
	if (bots.length >= BOT_LIMIT) return toastError(t("settings.bots.full"));
	sheet.set({ name: "", look: { color: freeColor(bots) }, description: "" });
}

export const editBot = (bot: Bot) => sheet.set({ bot, name: bot.name, look: lookOf(bot), description: bot.description });

export const newRoom = () => roomSheet.set(true);

/** Opens a bot's page. The sidebar layout turns to the bot, whose details open beside its Thread or, with no room there,
 * above it; a phone only pushes the page. */
export function aboutBot(id: string) {
	if (wide()) {
		showBot(id);
		if (roomBeside()) return detailsOpen.set(true);
	}
	push({ name: "bot", id });
}

/** Makes a bot the primary one, in place of the one there was. */
export const makePrimary = (id: string) => void request("bot-save", { op: "primary", botId: id }).catch((e) => toastError(t("settings.bots.changeFailed"), errorText(e)));

// ---- a bot's page ------------------------------------------------------------

type Knowledge = "persona" | "memory";

function KnowledgePage(props: { bot: string; page: Knowledge }) {
	return (
		<If when={props.page === "persona"} else={<Memory bot={props.bot} />}>
			<PersonaEditor bot={props.bot} />
		</If>
	);
}

const titleOf = (id: string, page: Knowledge) => t("settings.bots.pageOf", { page: page === "persona" ? t("settings.persona.title") : t(`settings.category.${page}`), bot: spaceView()?.bots.find((b) => b.id === id)?.name ?? "" });

/** A bot's page, or its Persona or Memory above it. A phone's holds its places too. */
export function BotPage(props: { id: string; page?: Knowledge }) {
	const pin = () => pinAction(props.id);
	return (
		<If
			when={props.page}
			else={
				// No title in the bar: the name stands under the avatar.
				<Page
					title=""
					grouped
					trailing={<If when={!wide()}><IconButton icon={pin().icon!} label={pin().label} onPress={() => pin().onSelect()} testID="bot-pin" /></If>}
					iosItems={wide() ? undefined : [{ key: "pin", symbol: pin().symbol!, label: pin().label, onPress: () => pin().onSelect() }]}
					testID="bot-page"
				>
					<BotOverview id={props.id} page onOpen={(page) => push({ name: "bot", id: props.id, page })} />
				</Page>
			}
		>
			<Page title={titleOf(props.id, props.page!)} grouped testID={`bot-${props.page}`}>
				<KnowledgePage bot={props.id} page={props.page!} />
			</Page>
		</If>
	);
}

/** The same beside the bot's Thread, with its Memory inside. */
export function BotDetails(props: { id: string; onClose: () => void }) {
	const page = signal<Knowledge | undefined>(undefined);
	/** From the keyboard: the button it was on goes with the page, so the next page takes the focus. */
	let byKeyboard = false;
	const turn = (to?: Knowledge) => {
		byKeyboard = inputModality() === "keyboard";
		page.set(to);
	};
	return (
		<If
			when={page()}
			else={
				<SidePanel title="" onClose={props.onClose} takeFocus={byKeyboard} testID="bot-details">
					<BotOverview id={props.id} onOpen={turn} />
				</SidePanel>
			}
		>
			<SidePanel title={titleOf(props.id, page()!)} onBack={() => turn()} onClose={props.onClose} takeFocus={byKeyboard} testID={`details-${page()}`}>
				<KnowledgePage bot={props.id} page={page()!} />
			</SidePanel>
		</If>
	);
}

/** One bot: who it is, Edit and Message, on a phone its places, then what can be changed. `page`: a page of its own, not
 * the panel beside its Thread. */
function BotOverview(props: { id: string; page?: boolean; onOpen: (page: Knowledge) => void }) {
	// Kept while it is being removed: its record goes before the page does.
	let last: Bot | undefined;
	const bot = () => (last = spaceView()?.bots.find((b) => b.id === props.id) ?? last);
	/** Back leads to its Thread already. */
	const fromThread = () => !wide() && threadUnder() && currentBot() === props.id;
	const starred = () => primaryBot()?.id === props.id && (spaceView()?.bots.length ?? 0) > 1;
	return (
		<If when={bot()} else={<SpaceAway />}>
			<View class="items-center gap-3 pt-2">
				<BotAvatar {...avatarOf(bot()!, starred())} size="xl" />
				<View class="items-center gap-1 px-4">
					<Text role="header" class={`${pointer ? "text-lg" : "text-2xl"} text-center font-semibold text-foreground`}>{bot()!.name}</Text>
					<If when={bot()!.description}>
						<Text class={`${pointer ? "text-sm" : "text-[15px]"} text-center leading-snug text-muted-foreground`}>{bot()!.description}</Text>
					</If>
					<If when={botActivity(bot()!, spaceView())}>
						{(activity) => <Text class={`${pointer ? "text-xs" : "text-[13px]"} font-medium text-link`}>{activity()}</Text>}
					</If>
				</View>
				<View class="flex-row gap-2">
					<If when={props.page && !fromThread()}>
						<Button onPress={() => showBot(props.id)} testID="bot-message"><Icon name="message-circle" tone="onPrimary" />{t("settings.bots.message")}</Button>
					</If>
					<If when={offers("bots")}>
						<Button variant="secondary" onPress={() => editBot(bot()!)} testID="bot-edit"><Icon name="pencil" />{t("settings.bots.edit")}</Button>
					</If>
				</View>
			</View>
			{/* The sidebar has them, one click away. */}
			<If when={!wide()}>
				<BotPlaces id={props.id} />
			</If>
			<If when={offers("bots")} else={<ReadOnlyBot bot={bot()!} />}>
				<BotControls bot={bot()!} onOpen={props.onOpen} />
			</If>
		</If>
	);
}

/** What there is to see of a bot where the server takes no changes to one: on a phone its routines, and its Persona. */
function ReadOnlyBot(props: { bot: Bot }) {
	return (
		<If when={!wide() || props.bot.persona}>
			<Group testID="bot-about">
				<If when={!wide()}><RoutinesRow first id={props.bot.id} /></If>
				<If when={props.bot.persona}>
					<Row first={wide()} title={t("settings.persona.title")} detail={props.bot.persona} icon="user-round" />
				</If>
			</Group>
		</If>
	);
}

/** On a phone, what the bot made and does, each with its live state: the way to it from anywhere. */
function BotPlaces(props: { id: string }) {
	const s = () => stateOf(props.id);
	const pinned = () => s()?.artifacts.filter((a) => a.pin && a.status === "active").length ?? 0;
	const running = () => s()?.tasks.filter((task) => task.status === "running" || task.status === "queued").length ?? 0;
	const waiting = () => s()?.tasks.filter((task) => task.status === "needs_decision").length ?? 0;
	const go = (place: Place) => () => openPlaceOf(props.id, place);
	return (
		<Group testID="bot-places">
			<Row first title={t("place.library")} icon="library" chevron onPress={go("library")} testID="place-library" />
			<Row title={t("place.board")} icon="layout-grid" value={pinned() ? t("places.pinned", { count: pinned() }) : undefined} chevron onPress={go("board")} testID="place-board" />
			<Row title={t("place.tasks")} icon="send" value={waiting() ? t("places.waiting", { count: waiting() }) : running() ? t("places.running", { count: running() }) : undefined} chevron onPress={go("tasks")} testID="place-tasks" />
			<Row title={t("place.notes")} icon="notebook" chevron onPress={go("notes")} testID="place-notes" />
		</Group>
	);
}

function RoutinesRow(props: { id: string; first?: boolean }) {
	const s = () => stateOf(props.id);
	const on = () => s()?.routines.filter((r) => r.status === "enabled").length ?? 0;
	return <Row first={props.first} title={t("place.routines")} icon="alarm-clock" value={s() ? t("places.routinesOn", { count: on() }) : undefined} chevron onPress={() => openPlaceOf(props.id, "routines")} testID="place-routines" />;
}

/** The Persona: how a bot speaks and the rules it follows, saved once it differs, after device authentication. Beside the Thread it is in the panel, on a phone a page. */
function PersonaEditor(props: { bot: string; titled?: boolean }) {
	let last: Bot | undefined;
	const bot = () => (last = spaceView()?.bots.find((b) => b.id === props.bot) ?? last);
	const persona = personaDraft(() => props.bot);
	const changed = () => persona.text() !== null && persona.text() !== bot()?.persona;
	const saving = signal(false);
	const save = async () => {
		const id = props.bot;
		saving.set(true);
		try {
			const sent = await confirmedFor(SPACE, "bot-save", { op: "edit", botId: id, persona: persona.text() }, t("settings.persona.reason", { bot: bot()?.name ?? "" }));
			if (sent) persona.drop(id);
		} catch (e) {
			toastError(t("settings.bots.changeFailed"), errorText(e));
		} finally {
			saving.set(false);
		}
	};
	return (
		<Group title={props.titled ? t("settings.persona.title") : undefined} note={t("settings.persona.note", { bot: bot()?.name ?? "" })}>
			<View class="gap-3 p-4">
				<TextArea hideLabel label={t("settings.persona.title")} value={persona.text() ?? bot()?.persona ?? ""} onChange={persona.set} placeholder={t("settings.persona.placeholder")} maxHeight={props.titled ? 220 : 320} class={props.titled ? "min-h-20" : "min-h-32"} testID="bot-persona" />
				<If when={changed()}>
					<View class="flex-row gap-2">
						<Button size="sm" loading={saving()} onPress={() => void save()} testID="bot-persona-save">{t("common.save")}</Button>
						<Button variant="secondary" size="sm" disabled={saving()} onPress={() => persona.drop()} testID="bot-persona-cancel">{t("common.cancel")}</Button>
					</View>
				</If>
			</View>
		</Group>
	);
}

function BotControls(props: { bot: Bot; onOpen: (page: Knowledge) => void }) {
	const primary = computed(() => primaryBot()?.id === props.bot.id);
	const others = () => inOrder(spaceView()).filter((b) => b.id !== props.bot.id);
	/** The servers and hosts limited to other bots: what this one can't use of what the device has. */
	const withheld = () => [...(spaceView()?.mcp ?? []), ...(spaceView()?.ssh ?? [])].filter((c) => c.bots && !c.bots.includes(props.bot.id)).map((c) => ("alias" in c ? c.alias : c.name));
	const knowledge = knowledgeOf(() => props.bot.id);
	/** What is there, in a word; nothing until it is known. */
	const facts = () => {
		const k = knowledge();
		const n = k?.facts.length;
		if (!n) return k ? t("settings.bots.none") : undefined;
		return t(`settings.bots.facts.${plural(n)}`, { count: n });
	};
	const removing = signal(false);
	const save = (body: Record<string, unknown>) => request("bot-save", { op: "edit", botId: props.bot.id, ...body });
	const change = (body: Record<string, unknown>) => void save(body).catch((e) => toastError(t("settings.bots.changeFailed"), errorText(e)));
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
			const reply = await confirmedFor<{ name: string; folder: string; where: string }>(SPACE, "bot-save", { op: "remove", botId: id }, t("auth.remove", { name }));
			if (reply === undefined) return;
			const { folder, where } = reply.result;
			// The window turns to another bot once the agent says this one is gone.
			openPlace("thread");
			toast(t("settings.bots.removed.title", { name }), { description: t(`settings.bots.removed.${where !== "trash" ? "kept" : "trash"}`, { folder }) });
		} catch (e) {
			toastError(t("settings.bots.removeFailed", { name }), errorText(e));
		} finally {
			removing.set(false);
		}
	};
	return (
		<>
			<If when={wide()}>
				<PersonaEditor titled bot={props.bot.id} />
			</If>
			<Group title={wide() ? undefined : t("settings.bots.configure")}>
				<If when={!wide()}>
					<RoutinesRow first id={props.bot.id} />
					<Row title={t("settings.persona.title")} icon="user-round" value={props.bot.persona.trim() ? undefined : t("settings.bots.none")} chevron onPress={() => props.onOpen("persona")} testID="bot-open-persona" />
				</If>
				<If when={offers("memory")}>
					<Row first={wide()} title={t("settings.category.memory")} icon="brain" value={facts()} chevron onPress={() => props.onOpen("memory")} testID="bot-memory" />
				</If>
				<Row first={wide() && !offers("memory")} title={t("settings.bots.shared")} icon="wrench" detail={withheld().length ? t("settings.bots.withheld", { names: withheld().join(t("list.separator")) }) : t("settings.bots.sharedDetail")} testID="bot-shared" />
			</Group>
			<Group title={t("settings.bots.others")}>
				<Row first title={t("settings.bots.handoffs")} detail={t("settings.bots.handoffsBoth")} action={<SettingSwitch hideLabel label={t("settings.bots.handoffs")} checked={props.bot.handoffs} onChange={(on) => change({ handoffs: on })} testID="bot-handoffs" />} />
			</Group>
			<Group note={t("settings.bots.primaryNote")}>
				<Row
					first
					title={t("settings.bots.primary")}
					icon="star"
					action={
						<If when={primary()} else={<Button variant="secondary" size="sm" onPress={() => makePrimary(props.bot.id)} testID="bot-primary">{t("bots.makePrimary")}</Button>}>
							{/* From the primary bot itself, choose who takes its place. */}
							<If when={others().length > 0}>
								<DropdownMenu trigger={<Button variant="secondary" size="sm" testID="bot-replace">{t("bots.replace")}</Button>}>
									<Each of={others()} key={(b) => b.id}>
										{(b) => <MenuItem label={b().name} avatar={avatarOf(b())} onSelect={() => makePrimary(b().id)} testID={`replace-${b().id}`} />}
									</Each>
								</DropdownMenu>
							</If>
						</If>
					}
					testID="primary-row"
				/>
			</Group>
			{/* The primary bot can't be removed, only replaced. */}
			<If when={!primary()}>
				<View class="items-start">
					<Button variant="destructive" size="sm" loading={removing()} onPress={() => void remove()} testID="remove-bot">{t("settings.bots.removeButton")}</Button>
				</View>
			</If>
		</>
	);
}

// ---- New Bot and Edit ----------------------------------------------------------

/** New Bot, or Edit for one there is. A new bot's Thread opens next: it can answer at once. */
export function BotSheet() {
	const busy = signal(false);
	const error = signal<string | null>(null);
	let purpose: InputRef | undefined;
	// Computed: read from the draft directly, each letter typed would present the sheet and build its fields again,
	// dropping the focus.
	const open = computed(() => sheet() !== null);
	// The last draft stays drawn while the sheet closes.
	let last: Draft = { name: "", look: { color: "blue" }, description: "" };
	const draft = () => (last = sheet() ?? last);
	const set = (change: Partial<Draft>) => {
		error.set(null);
		sheet.update((s) => s && { ...s, ...change });
	};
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
				await request("bot-save", { op: "edit", botId: bot.id, name, look, description });
				close();
			} else {
				const { id } = await request<{ id: string }>("bot-save", { op: "create", name, look, description });
				close();
				showBot(id);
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
				<TextField label={t("common.name")} value={draft().name} onChange={(name) => set({ name })} placeholder={t("settings.bots.namePlaceholder")} autoCapitalize="sentences" returnKeyType="next" onSubmit={() => purpose?.focus()} error={error()} autoFocus={!draft().bot} testID="bot-name" />
				<LookPicker name={draft().name} value={draft().look} onChange={(look) => set({ look })} />
				<TextField label={t("settings.bots.purpose")} value={draft().description} onChange={(description) => set({ description })} placeholder={t("settings.bots.purposePlaceholder")} help={t("settings.bots.purposeHelp")} autoCapitalize="sentences" returnKeyType="done" onSubmit={() => void commit()} ref={(input) => (purpose = input)} testID="bot-purpose" />
			</Scroll>
		</FormSheet>
	);
}

// ---- New Room --------------------------------------------------------------------

/** New Room: its name and which bots are in it. The room opens next. */
export function RoomSheet() {
	const name = signal("");
	const members = signal<string[]>([]);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const close = () => {
		roomSheet.set(false);
		name.set("");
		members.set([]);
		error.set(null);
	};
	const create = async () => {
		if (busy()) return;
		busy.set(true);
		error.set(null);
		try {
			const { id } = await request<{ id: string }>("room", { op: "create", name: name(), members: members() });
			close();
			openRoom(id);
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<FormSheet open={roomSheet()} onClose={close} title={t("settings.rooms.new")} commitLabel={t("settings.rooms.create")} busy={busy()} disabled={!name().trim() || members().length < 2} onCommit={() => void create()} testID="room-sheet" commitTestID="create-room">
			<Scroll class={pointer ? "-mx-1 shrink" : "-mx-4 flex-1"} contentClass={`gap-4 ${pointer ? "px-1 pb-1" : "px-4"}`} contentStyle={pointer ? undefined : { paddingBottom: keyboardFrame().height + 24 }} keyboardShouldPersistTaps="handled">
				<TextField label={t("common.name")} value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder={t("settings.rooms.placeholder")} autoCapitalize="sentences" error={error()} autoFocus testID="new-room-name" />
				<Group title={t("settings.rooms.members")} note={t("settings.rooms.newNote")}>
					<Each of={spaceView()?.bots ?? []} key={(b) => b.id}>
						{(b, i) => (
							<Row
								first={i() === 0}
								title={b().name}
								detail={b().handoffs ? b().description || undefined : t("settings.rooms.handoffsOff")}
								avatar={avatarOf(b())}
								action={<SettingSwitch hideLabel label={b().name} disabled={!b().handoffs} checked={members().includes(b().id)} onChange={(on) => members.update((list) => (on ? [...list, b().id] : list.filter((id) => id !== b().id)))} testID={`room-member-${b().id}`} />}
							/>
						)}
					</Each>
				</Group>
			</Scroll>
		</FormSheet>
	);
}
