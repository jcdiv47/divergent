// Settings (docs/DESIGN.md "Navigation and Settings"): one catalog in four groups under the assistant's identity card,
// which opens Running and Keys. Phones push each category; the Mac shows them in its own Settings window.

import { AlertDialog } from "nsh/base";
import { Notifications, platform, resource, setColorScheme, signal, Storage, Text, untracked, View } from "nsh";
import { Application } from "nsh/desktop";
import { t } from "nsh/i18n";
import { appState, authenticate, localShell, login, type LoginStatus, type Bot, confirmedFor, currentBot, currentBotRecord, currentDevice, currentHub, currentHubReach, DEFAULT_BOT, deviceKind, deviceState, hubState, keyState, refreshKeys, removeKey, requestFor, selectBot, showInFinder } from "../agent";
import { errorText } from "../errors";
import { botActivity } from "../components/BotMenu";

const botName = () => currentBotRecord()?.name ?? "Jarvis";

/** Settings always talk to this device's own agent: a paired Mac's bots are changed on the Mac, and its gate refuses
 * Settings messages anyway (devices.md "Using a hub's bots"). With a Mac's bot showing, a bot page is read-only. */
const localBot = () => (currentHub() ? DEFAULT_BOT : currentBot());
function request<T = unknown>(type: string, body: Record<string, unknown> = {}): Promise<T> {
	return requestFor<T>(untracked(localBot), type, body);
}

/** The pages about the bot the window shows, rather than this device. */
const BOT_PAGES = new Set<SettingsPage>(["profile", "directions", "memory", "usage", "always"]);
import { Page } from "../components/Page";
import { McpPage } from "./McpServers";
import { BackupsPage } from "./Backups";
import { DevicesPage } from "./Kits";
import { SshPage } from "./SshHosts";
import { UpdatesPage } from "./Updates";
import { WebhooksPage } from "./Webhooks";
import { ModelTierPage, openTier, tierEditing, TIERS } from "./ModelTier";
import { openQuickAsk, setQuickAskShortcut, shortcutOn, shortcutTaken } from "./QuickAsk";
import { bytes, sentence, shortDate } from "../format";
import { chooseLanguage, formatLocale, language, LANGUAGES, plural } from "../language";
import { openRoom, type SettingsPage, settingsPage } from "../nav";
import { type Said, say } from "../said";
import { Badge, Button, confirm, Empty, Field, gliding, Group, KeyField, type KeyFieldControl, Icon, IconTile, pointer, Row, SearchField, Segmented, Spinner, StatusDot, Switch, TextArea, type TileColor, toast, toastError } from "../ui";
import type { IconName } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

export type Category = { page: SettingsPage; title: string; icon: IconName; color: TileColor; group: SettingsGroup };
export type SettingsGroup = (typeof SETTINGS_GROUPS)[number];
export const SETTINGS_GROUPS = ["assistant", "device", "tools", "app"] as const;

export function deviceName(): string {
	return t(`device.this.${deviceKind()}`);
}

export function categories(): Category[] {
	return [
		{ page: "profile", title: t("settings.category.profile"), icon: "user-round", color: "blue", group: "assistant" },
		{ page: "directions", title: t("settings.category.directions"), icon: "shield-check", color: "orange", group: "assistant" },
		{ page: "memory", title: t("settings.category.memory"), icon: "brain", color: "pink", group: "assistant" },
		{ page: "bots", title: t("settings.category.bots"), icon: "bot", color: "indigo", group: "assistant" },
		{ page: "usage", title: t("settings.category.usage"), icon: "gauge", color: "green", group: "assistant" },
		{ page: "vault", title: t("settings.category.vault"), icon: "folder", color: "cyan", group: "device" },
		...(currentDevice()?.kind === "mac" ? [{ page: "backups" as const, title: t("settings.category.backups"), icon: "archive" as const, color: "orange" as const, group: "device" as const }] : []),
		{ page: "devices", title: t("settings.category.devices"), icon: "smartphone", color: "blue", group: "device" },
		{ page: "mcp", title: t("settings.category.mcp"), icon: "plug", color: "blue", group: "tools" },
		...(currentDevice()?.kind === "mac"
			? [
					{ page: "ssh" as const, title: t("settings.category.ssh"), icon: "server" as const, color: "gray" as const, group: "tools" as const },
					{ page: "webhooks" as const, title: t("settings.category.webhooks"), icon: "link" as const, color: "purple" as const, group: "tools" as const },
				]
			: []),
		{ page: "tools", title: t(`settings.category.tools.${deviceKind()}`), icon: "wrench", color: "gray", group: "tools" },
		{ page: "always", title: t("settings.category.always"), icon: "badge-check", color: "green", group: "tools" },
		{ page: "appearance", title: t("settings.appearance.title"), icon: "palette", color: "purple", group: "app" },
		{ page: "notifications", title: t("settings.category.notifications"), icon: "bell", color: "orange", group: "app" },
		...(currentDevice()?.kind === "mac" ? [{ page: "quickask" as const, title: t("settings.category.quickAsk"), icon: "command" as const, color: "gray" as const, group: "app" as const }] : []),
		{ page: "updates", title: t("settings.category.updates"), icon: "refresh-cw", color: "blue", group: "app" },
	];
}

/** The categories a search finds, by their name or by what is in them ("OpenAI", "dark"); all of them without one.
 * Running and Keys, which the identity card opens, is one of them. */
export function searchSettings(query: string): Category[] {
	const all: Category[] = [{ page: "running", title: t("settings.category.running"), icon: "key-round", color: "gray", group: "device" }, ...categories()];
	const words = query.toLowerCase().split(/\s+/).filter(Boolean);
	return all.filter((c) => {
		const text = `${c.title} ${t(`settings.keywords.${c.page}` as Parameters<typeof t>[0])}`.toLowerCase();
		return words.every((word) => text.includes(word));
	});
}

export function statusText(): { label: string; tone: "success" | "warning" | "muted" } {
	const s = deviceState();
	if (!s) return { label: t("settings.status.starting"), tone: "muted" };
	if (s.keyed.length === 0) return { label: t("settings.status.needsKey"), tone: "warning" };
	return { label: t("settings.status.running"), tone: "success" };
}

/** The assistant's identity card: where it runs and, only when it isn't running, a dot on the avatar and the state
 * beside it. Opens Running and Keys. */
export function IdentityCard(props: { onPress: () => void; /** In the Mac Settings sidebar: a row of it. */ compact?: boolean; selected?: boolean }) {
	const name = () => deviceState()?.bots[0]?.name ?? "Jarvis";
	const running = () => statusText().tone === "success";
	const dot = () => (statusText().tone === "warning" ? "bg-warning" : "bg-faint");
	return (
		<View role="button" accessibilityLabel={t(`settings.identity.label.${deviceKind()}`, { name: name(), status: statusText().label })} onPress={props.onPress} class={`flex-row items-center gap-3 ${props.compact ? `rounded-(--radius) p-2 ${props.selected ? "bg-sidebar-selected" : "hover:bg-hover active:bg-pressed"}` : `rounded-(--radius-lg) ${pointer ? "bg-muted p-3" : "bg-card p-4"} active:opacity-80`} focus-visible:outline-2 focus-visible:outline-ring`} style={continuous} testID="identity-card">
			<View>
				<View class={`items-center justify-center rounded-full bg-primary ${props.compact ? "size-9" : "size-12"}`}>
					<Text class={`${props.compact ? "text-base" : "text-xl"} font-semibold text-primary-foreground`}>{name().slice(0, 1)}</Text>
				</View>
				<If when={!running()}>
					<View class={`absolute -bottom-0.5 -right-0.5 size-3.5 rounded-full border-2 ${pointer ? "border-muted" : "border-card"} ${dot()}`} />
				</If>
			</View>
			<View class="flex-1 gap-0.5">
				<Text class={`line-clamp-1 ${pointer ? "text-[14px]" : "text-lg"} font-semibold text-foreground`}>{name()}</Text>
				<Text class="text-[13px] text-muted-foreground">{running() ? t(`settings.identity.runsOn.${deviceKind()}`) : statusText().label}</Text>
			</View>
			<If when={!props.compact}>
				<Icon name="chevron-right" size={14} tone="faint" />
			</If>
		</View>
	);
}

const groupTitle = (group: SettingsGroup) => (group === "device" ? deviceName() : t(`settings.group.${group}`));

/** The phone's Settings index. */
export function SettingsIndex(props: { open: (page: SettingsPage) => void }) {
	const query = signal("");
	const found = () => searchSettings(query());
	const row = (c: Category, first: boolean) => <Row first={first} title={c.title} icon={c.icon} tile={c.color} chevron onPress={() => props.open(c.page)} testID={`settings-${c.page}`} />;
	return (
		<Page title={t("settings.title")} grouped testID="settings">
			<SearchField value={query()} onChange={query.set} placeholder={t("settings.search")} label={t("settings.search")} />
			<If
				when={!query().trim()}
				else={
					<If when={found().length > 0} else={<Empty icon="search" title={t("settings.noResults")} />}>
						<Group>
							<Each of={found()} key={(c) => c.page}>{(c, i) => row(c(), i() === 0)}</Each>
						</Group>
					</If>
				}
			>
				<IdentityCard onPress={() => props.open("running")} />
				<Each of={[...SETTINGS_GROUPS]}>
					{(group) => (
						<Group title={groupTitle(group())}>
							<Each of={categories().filter((c) => c.group === group())} key={(c) => c.page}>{(c, i) => row(c(), i() === 0)}</Each>
						</Group>
					)}
				</Each>
			</If>
		</Page>
	);
}

export function titleOf(page: SettingsPage): string {
	if (page === "running") return t("settings.category.running");
	return categories().find((c) => c.page === page)?.title ?? t("settings.title");
}

/** One Settings category's content. */
export function SettingsContent(props: { page: SettingsPage }) {
	// MCP Servers has its own pages: the list and each server's editor.
	if (props.page === "mcp") return <McpPage />;
	if (props.page === "ssh") return <SshPage />;
	if (props.page === "webhooks") return <WebhooksPage />;
	if (props.page === "backups") return <BackupsPage />;
	if (props.page === "devices") return <DevicesPage />;
	if (props.page === "updates") return <UpdatesPage />;
	// A tier's model page takes Profile and Models' place in the Mac's Settings window, which has no page stack.
	if (props.page === "profile")
		return (
			<If when={platform.desktop && tierEditing()} else={<CategoryPage page="profile" />}>
				<ModelTierPage tier={tierEditing()!} onBack={() => tierEditing.set(null)} />
			</If>
		);
	return <CategoryPage page={props.page} />;
}

function CategoryPage(props: { page: SettingsPage }) {
	return (
		<Page title={titleOf(props.page)} grouped>
			<If when={currentHub() !== null && BOT_PAGES.has(props.page)} else={<BotOrDevicePage page={props.page} />}>
				<HubBotSettings />
			</If>
		</Page>
	);
}

/** A paired Mac's bot, read-only: where it runs, what it is, and where its settings are changed. */
function HubBotSettings() {
	const bot = () => currentBotRecord();
	const mac = () => currentHubReach()?.hubName ?? t("settings.hub.theMac");
	return (
		<Group
			title={bot()?.name ?? t("settings.hub.bot")}
			note={t("settings.hub.note", { bot: bot()?.name ?? t("settings.hub.thisBot"), mac: mac() })}
			testID="hub-bot-settings"
		>
			<Row first title={t("settings.hub.runsOn")} value={mac()} icon="monitor" />
			<If when={bot()?.description}>
				<Row title={t("common.description")} detail={bot()!.description} icon="text-quote" />
			</If>
			<If when={bot()?.persona}>
				<Row title={t("settings.persona.title")} detail={bot()!.persona} icon="user-round" />
			</If>
		</Group>
	);
}

/** One page's content, for this device's own bot or this device. The page is picked in the body, which runs once: picked
 * by a function in the JSX, it would be built again, its drafts and open forms lost, whenever an `If` at its top changed. */
function BotOrDevicePage(props: { page: SettingsPage }) {
	switch (props.page) {
		case "running":
			return <RunningAndKeys />;
		case "profile":
			return <ProfileAndModels />;
		case "directions":
			return <Directions />;
		case "memory":
			return <Memory />;
		case "bots":
			return <Bots />;
		case "usage":
			return <Usage />;
		case "vault":
			return <Vault />;
		case "tools":
			return <DeviceTools />;
		case "always":
			return <AlwaysAllowed />;
		case "appearance":
			return <Appearance />;
		case "notifications":
			return <NotificationsPage />;
		case "quickask":
			return <QuickAskAndShortcuts />;
		default:
			return <Empty icon="settings" title={t("settings.comingLater")} />;
	}
}

// ---- Running and Keys -------------------------------------------------------

type KeyService = { service: "openai" | "openrouter" | "deepseek" | "brave" | "amap"; title: string };
const MODEL_KEYS: KeyService[] = [
	{ service: "openai", title: "OpenAI" },
	{ service: "openrouter", title: "OpenRouter" },
	{ service: "deepseek", title: "DeepSeek" },
];
const SERVICE_KEYS: KeyService[] = [
	{ service: "brave", title: "Brave" },
	{ service: "amap", title: "Amap" },
];

function KeyRow(props: KeyService & { first: boolean }) {
	const unlocks = () => t(`settings.keys.unlocks.${props.service}`);
	const open = signal(false);
	const busy = signal(false);
	const error = signal<string | null>(null);
	let field: KeyFieldControl | undefined;
	const has = () => keyState()[props.service] === true;
	const save = () => {
		if (busy()) return;
		if (!field?.filled()) {
			error.set(t("settings.keys.missing"));
			return;
		}
		busy.set(true);
		error.set(null);
		// The field saves the key itself, straight to the Keychain, after device authentication.
		field.save();
	};
	const saved = () => {
		busy.set(false);
		gliding(() => open.set(false));
		refreshKeys();
		toast({ title: t("settings.keys.savedToast", { service: props.title }) });
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: t("settings.keys.removeTitle", { service: props.title }),
			description: t("settings.keys.removeDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "remove", label: t("common.remove"), role: "destructive" },
			],
		});
		if (action !== "remove") return;
		try {
			await removeKey(props.service);
		} catch (error) {
			toastError(t("settings.keys.removeFailed"), errorText(error));
		}
	};
	return (
		<View>
			<Row
				first={props.first}
				title={props.title}
				detail={has() ? t("settings.keys.saved", { unlocks: unlocks() }) : unlocks()}
				icon={has() ? "circle-check" : "key-round"}
				iconTone={has() ? "success" : "muted"}
				action={has() ? <Button label={t("settings.keys.remove")} size="sm" onPress={() => void remove()} /> : <Button label={open() ? t("common.cancel") : t("settings.keys.add")} size="sm" onPress={() => {
							error.set(null);
							gliding(() => open.update((v) => !v));
						}} testID={`add-${props.service}`} />}
			/>
			<If when={open()}>
				<View class={`gap-2 ${pointer ? "px-3 pb-3" : "px-4 pb-4"}`}>
					<KeyField
						service={props.service}
						label={t("settings.keys.label", { service: props.title })}
						placeholder={t("settings.keys.placeholder")}
						error={error()}
						returnKeyType="done"
						autoFocus
						onFilledChange={() => error.set(null)}
						onSubmit={save}
						onSaved={saved}
						onFailed={(message) => {
							busy.set(false);
							error.set(message);
						}}
						control={(c) => (field = c)}
						testID={`key-${props.service}`}
					/>
					<Button label={t("settings.keys.save")} variant="primary" size="sm" loading={busy()} onPress={save} class="self-start" />
				</View>
			</If>
		</View>
	);
}

function RunningAndKeys() {
	return (
		<>
			<View class={`flex-row items-center gap-3 rounded-(--radius-lg) ${pointer ? "bg-muted p-3" : "bg-card p-4"}`} style={continuous}>
				<View class="size-11 items-center justify-center rounded-full bg-primary">
					<Text class="text-lg font-semibold text-primary-foreground">{(deviceState()?.bots[0]?.name ?? "J").slice(0, 1)}</Text>
				</View>
				<View class="flex-1 gap-1">
					<Text class="text-[15px] font-semibold text-foreground">{t(`settings.running.runsOn.${deviceKind()}`, { name: deviceState()?.bots[0]?.name ?? "Jarvis" })}</Text>
					<StatusDot tone={statusText().tone} label={statusText().label} />
				</View>
			</View>
			<If when={currentDevice()?.kind === "mac"}>
				<OnThisMac />
			</If>
			<Group title={t("settings.keys.model")} note={t("settings.keys.modelNote")}>
				<Each of={MODEL_KEYS}>{(k, i) => <KeyRow {...k()} first={i() === 0} />}</Each>
			</Group>
			<Group title={t("settings.keys.service")}>
				<Each of={SERVICE_KEYS}>{(k, i) => <KeyRow {...k()} first={i() === 0} />}</Each>
			</Group>
		</>
	);
}

/** Keep Running and Open at Login (host.md "The Mac"). Turning Keep Running on quits the app so launchd starts it. */
function OnThisMac() {
	const status = signal<LoginStatus | null>(null);
	const atLogin = signal(false);
	const busy = signal(false);
	const refresh = () => {
		void login.status().then(status.set, () => status.set(null));
		void Application.launchAtLogin().then(atLogin.set, () => atLogin.set(false));
	};
	refresh();
	const keepRunning = async (on: boolean) => {
		if (on) {
			const { action } = await AlertDialog.show({
				title: t("settings.running.keepTitle"),
				description: t("settings.running.keepConfirm"),
				actions: [
					{ id: "cancel", label: t("common.cancel"), role: "cancel" },
					{ id: "on", label: t("settings.running.keepAction") },
				],
			});
			if (action !== "on") return;
		}
		busy.set(true);
		try {
			// A login item too would start a second copy at login.
			if (on && atLogin()) await Application.setLaunchAtLogin(false);
			const restart = await login.keepRunning(on);
			if (restart) {
				Application.quit();
				return;
			}
			toast({ title: on ? t("settings.running.keepOn") : t("settings.running.keepOff") });
		} catch (e) {
			toastError(on ? t("settings.running.keepOnFailed") : t("settings.running.keepOffFailed"), errorText(e));
		} finally {
			busy.set(false);
			refresh();
		}
	};
	const openAtLogin = async (on: boolean) => {
		busy.set(true);
		try {
			await Application.setLaunchAtLogin(on);
		} catch (e) {
			toastError(on ? t("settings.running.loginOnFailed") : t("settings.running.loginOffFailed"), errorText(e));
		} finally {
			busy.set(false);
			refresh();
		}
	};
	const available = () => status()?.available === true;
	return (
		<Group title={t("settings.running.onThisMac")} note={available() ? t("settings.running.onThisMacNote") : t("settings.running.installedOnly")} testID="on-this-mac">
			<Row
				first
				title={t("settings.running.keep")}
				detail={t("settings.running.keepDetail")}
				icon="refresh-cw"
				action={<Switch label={t("settings.running.keep")} hideLabel checked={status()?.keepRunning === true} disabled={!available() || busy()} onChange={(on) => void keepRunning(on)} testID="keep-running" />}
			/>
			<Row
				title={t("settings.running.login")}
				detail={status()?.keepRunning ? t("settings.running.loginCovered") : t("settings.running.loginDetail")}
				icon="log-in"
				action={<Switch label={t("settings.running.login")} hideLabel checked={atLogin() && status()?.keepRunning !== true} disabled={!available() || busy() || status()?.keepRunning === true} onChange={(on) => void openAtLogin(on)} testID="open-at-login" />}
			/>
		</Group>
	);
}

// ---- Profile and Models -----------------------------------------------------

function ProfileAndModels() {
	const bot = () => currentBotRecord();
	const persona = signal(bot()?.persona ?? "");
	const homeName = signal(appState()?.homeArea?.name ?? "");
	const lat = signal(appState()?.homeArea ? String(appState()!.homeArea!.latitude) : "");
	const lon = signal(appState()?.homeArea ? String(appState()!.homeArea!.longitude) : "");
	const saved = signal(false);
	const saving = signal(false);
	const values = () => JSON.stringify([persona(), homeName(), lat(), lon()]);
	const kept = signal(values());
	const savePrefs = async () => {
		const latitude = Number(lat().replace(",", "."));
		const longitude = Number(lon().replace(",", "."));
		const home = homeName().trim() && Number.isFinite(latitude) && Number.isFinite(longitude) && lat().trim() && lon().trim() ? { name: homeName().trim(), latitude, longitude } : homeName().trim() === "" ? null : undefined;
		if (home === undefined) {
			toastError(t("settings.home.check"), t("settings.home.checkDetail"));
			return;
		}
		saving.set(true);
		try {
			await request("preferences", { persona: persona(), homeArea: home });
		} catch (e) {
			toastError(t("settings.saveFailed"), errorText(e));
			return;
		} finally {
			saving.set(false);
		}
		kept.set(values());
		saved.set(true);
		setTimeout(() => saved.set(false), 1500);
	};
	return (
		<>
			<Group title={t("settings.persona.title")} note={t("settings.persona.note", { bot: botName() })}>
				<View class={pointer ? "p-3" : "p-4"}>
					<TextArea label={t("settings.persona.title")} variant="field" value={persona()} onChange={persona.set} placeholder={t("settings.persona.placeholder")} maxHeight={220} class="min-h-20" />
				</View>
			</Group>
			<Group title={t("settings.home.title")} note={t("settings.home.note")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("common.name")} value={homeName()} onChange={homeName.set} placeholder={t("settings.home.placeholder")} />
					<View class="flex-row gap-3">
						<Field label={t("settings.home.latitude")} value={lat()} onChange={lat.set} placeholder="30.27" class="flex-1" />
						<Field label={t("settings.home.longitude")} value={lon()} onChange={lon.set} placeholder="120.15" class="flex-1" />
					</View>
				</View>
			</Group>
			<Button label={saved() ? t("common.saved") : t("settings.savePreferences")} variant="primary" icon={saved() ? "check" : undefined} loading={saving()} disabled={values() === kept()} onPress={() => void savePrefs()} class="self-start" />
			<Group title={t("settings.tiers.title")} note={t("settings.tiers.note")}>
				<Each of={TIERS}>
					{(tier, i) => {
						const current = () => appState()?.tiers[tier()];
						return <Row first={i() === 0} title={t(`tier.${tier()}.title`)} detail={t(`tier.${tier()}.detail`)} value={current()?.name} chevron onPress={() => openTier(tier())} testID={`tier-${tier()}`} />;
					}}
				</Each>
			</Group>
		</>
	);
}

// ---- Directions and Memory ---------------------------------------------------

type MemorySnapshot = { facts: { id: string; tag: string; until?: string; date: string; text: string }[]; directions: string; revision: string; skills: { name: string; description: string; body: string }[] };

const memoryVersion = signal(0);

function Directions() {
	const memory = resource(() => memoryVersion() + 1, () => request<MemorySnapshot>("memory"));
	const text = signal<string | null>(null);
	const saving = signal(false);
	const value = () => text() ?? memory()?.directions ?? "";
	const save = async () => {
		saving.set(true);
		try {
			const sent = (await confirmedFor(untracked(localBot), "directions", { text: value() }, t("settings.directions.reason", { bot: botName() }))) !== undefined;
			if (sent) {
				toast({ title: t("settings.directions.saved") });
				text.set(null);
				memoryVersion.update((v) => v + 1);
			}
		} finally {
			saving.set(false);
		}
	};
	return (
		<>
			<Group note={t("settings.directions.note")}>
				<View class={pointer ? "p-3" : "p-4"}>
					<TextArea label={t("settings.category.directions")} variant="field" value={value()} onChange={(v) => text.set(v)} placeholder={t("settings.directions.placeholder")} maxHeight={pointer ? 420 : 320} class="min-h-48" testID="directions-text" />
				</View>
			</Group>
			<Button label={t("common.save")} variant="primary" loading={saving()} disabled={text() === null} onPress={() => void save()} class="self-start" />
		</>
	);
}

function Memory() {
	const memory = resource(() => memoryVersion() + 1, () => request<MemorySnapshot>("memory"));
	const newFact = signal("");
	const tag = signal<"pinned" | "aging" | "perishable">("aging");
	const skillName = signal("");
	const skillDescription = signal("");
	const skillBody = signal("");
	const add = async () => {
		if (!newFact().trim()) return;
		try {
			await request("memory-edit", { op: "add", text: newFact(), tag: tag(), revision: memory()?.revision, until: tag() === "perishable" ? new Date(Date.now() + 7 * 86_400_000).toISOString().slice(0, 10) : undefined });
			newFact.set("");
			memoryVersion.update((v) => v + 1);
		} catch (error) {
			toastError(t("settings.facts.failed"), errorText(error));
		}
	};
	const forget = async (fact: { id: string; text: string }) => {
		if (!(await confirm({ title: t("settings.facts.forgetTitle"), description: t("settings.facts.forgetDetail", { fact: fact.text }), action: t("settings.facts.forget"), destructive: true }))) return;
		try {
			await request("memory-edit", { op: "forget", id: fact.id, revision: memory()?.revision });
			memoryVersion.update((v) => v + 1);
		} catch (error) {
			toastError(t("settings.facts.failed"), errorText(error));
		}
	};
	const newSkill = signal(false);
	const saveSkill = async () => {
		try {
			await request("skill-save", { name: skillName().trim(), description: skillDescription(), body: skillBody() });
			skillName.set("");
			skillDescription.set("");
			skillBody.set("");
			memoryVersion.update((v) => v + 1);
			gliding(() => newSkill.set(false));
			toast({ title: t("settings.skills.saved") });
		} catch (error) {
			toastError(t("settings.skills.failed"), errorText(error));
		}
	};
	return (
		<>
			<Group title={t("settings.facts.title", { bot: botName() })} note={t("settings.facts.note", { bot: botName() })}>
				<If when={(memory()?.facts.length ?? 0) > 0} else={<Row first title={t("settings.facts.empty")} detail={t("settings.facts.emptyDetail", { bot: botName() })} />}>
					<Each of={memory()?.facts ?? []} key={(f) => f.id}>
						{(f, i) => (
							<Row
								first={i() === 0}
								title={f().text}
								detail={`${f().tag === "pinned" ? t("settings.facts.pinned") : f().tag === "perishable" ? t("settings.facts.until", { date: f().until ? shortDate(f().until!) : "" }) : t("settings.facts.standard")} · ${t("settings.facts.added", { date: shortDate(f().date) })}`}
								action={<Button label={t("settings.facts.forget")} size="sm" variant="ghost" onPress={() => void forget(f())} />}
							/>
						)}
					</Each>
				</If>
			</Group>
			<Group title={t("settings.facts.add")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("settings.facts.label")} value={newFact()} onChange={newFact.set} placeholder={t("settings.facts.placeholder")} onSubmit={() => void add()} />
					<Segmented label={t("settings.facts.retention")} options={[{ value: "pinned", label: t("settings.facts.pinned") }, { value: "aging", label: t("settings.facts.standard") }, { value: "perishable", label: t("settings.facts.temporary") }]} value={tag()} onChange={(v) => tag.set(v as never)} />
					<Button label={t("settings.facts.add")} variant="primary" size="sm" disabled={!newFact().trim()} onPress={() => void add()} class="self-start" />
				</View>
			</Group>
			<Group title={t("settings.skills.title", { bot: botName() })} note={t("settings.skills.note", { bot: botName() })}>
				<Each of={memory()?.skills ?? []} key={(s) => s.name}>
					{(s, i) => <Row first={i() === 0} title={s().name} detail={s().description} icon="book-open" />}
				</Each>
				<Row first={(memory()?.skills.length ?? 0) === 0} title={t("settings.skills.add")} icon="plus" iconTone="primary" onPress={() => gliding(() => newSkill.update((v) => !v))} testID="new-skill" />
				<If when={newSkill()}>
					<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
						<Field label={t("settings.skills.new")} value={skillName()} onChange={skillName.set} placeholder="ferry-check" autoCapitalize="none" />
						<Field label={t("settings.skills.when")} value={skillDescription()} onChange={skillDescription.set} placeholder={t("settings.skills.whenPlaceholder")} />
						<TextArea label={t("settings.skills.steps")} variant="field" value={skillBody()} onChange={skillBody.set} placeholder={t("settings.skills.stepsPlaceholder")} />
						<Button label={t("settings.skills.save")} variant="primary" size="sm" disabled={!skillName().trim()} onPress={() => void saveSkill()} class="self-start" />
					</View>
				</If>
			</Group>
		</>
	);
}

/** Settings → Bots (bots.md, DESIGN.md "Switching bots and reading handoffs"): the bots, New Bot, and the current bot's
 * access with Remove Bot… apart below it. New bots start with tools and handoffs off. */
function Bots() {
	const bots = () => deviceState()?.bots ?? [];
	const groups = () => deviceState()?.accessGroups ?? [];
	const creating = signal(false);
	const newRoom = signal(false);
	const removed = signal<string | null>(null);
	return (
		<>
			<Group note={removed() ?? t("settings.bots.note")}>
				<Each of={bots()} key={(b) => b.id}>
					{(b, i) => (
						<Row
							first={i() === 0}
							title={b().name}
							detail={sentence([b().description, botActivity(b())].filter(Boolean).join(" · ")) || undefined}
							icon="bot"
							iconTone={!currentHub() && b().id === currentBot() ? "primary" : "muted"}
							value={!currentHub() && b().id === currentBot() ? t("settings.bots.current") : b().id === DEFAULT_BOT ? t("common.default") : undefined}
							onPress={() => selectBot(b().id)}
							testID={`bots-${b().id}`}
						/>
					)}
				</Each>
				<Row title={t("settings.bots.new")} icon="plus" iconTone="primary" onPress={() => gliding(() => creating.update((v) => !v))} testID="new-bot" />
			</Group>
			<If when={currentHubReach()?.paired && hubState()}>
				{/* A paired Mac's bots, read-only: their settings are changed on the Mac (devices.md "Using a hub's bots"). */}
				<Group title={t("bots.onHub", { mac: currentHubReach()?.hubName ?? t("settings.hub.theMac") })} note={t("settings.bots.onHubNote", { mac: currentHubReach()?.hubName ?? t("settings.hub.theMac") })}>
					<Each of={hubState()?.bots ?? []} key={(b) => b.id}>
						{(b, i) => (
							<Row
								first={i() === 0}
								title={b().name}
								detail={b().description || undefined}
								icon="monitor"
								value={currentHub() && b().id === currentBot() ? t("settings.bots.current") : undefined}
								onPress={() => selectBot(b().id, currentHubReach()?.hubId ?? null)}
								testID={`hub-bots-${b().id}`}
							/>
						)}
					</Each>
				</Group>
			</If>
			<Group title={t("settings.rooms.title")} note={t("settings.rooms.note")}>
				<Each of={deviceState()?.rooms ?? []} key={(r) => r.id}>
					{(r, i) => <Row first={i() === 0} title={r().name} detail={r().members.map((m) => say(m.name)).join(t("list.separator"))} icon="users" chevron onPress={() => openRoom(r().id)} testID={`rooms-${r().id}`} />}
				</Each>
				<Row first={(deviceState()?.rooms ?? []).length === 0} title={t("settings.rooms.new")} icon="plus" iconTone="primary" onPress={() => gliding(() => newRoom.update((v) => !v))} testID="new-room" />
			</Group>
			<If when={newRoom()}>
				<NewRoom onDone={(id) => {
					gliding(() => newRoom.set(false));
					if (id) openRoom(id);
				}} />
			</If>
			<If when={creating()}>
				<NewBot
					groups={groups()}
					onDone={(id) => {
						gliding(() => creating.set(false));
						if (id) selectBot(id);
					}}
				/>
			</If>
			<If when={!currentHub() && currentBotRecord()}>
				<BotAccess
					bot={currentBotRecord()!}
					groups={groups()}
					onRemoved={(text) => {
						removed.set(text);
						selectBot(DEFAULT_BOT);
					}}
				/>
			</If>
		</>
	);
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

function NewBot(props: { groups: { id: string; title: Said; detail: Said }[]; onDone: (id?: string) => void }) {
	const name = signal("");
	const description = signal("");
	const access = signal<Record<string, boolean>>({});
	const handoffs = signal(false);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const create = async () => {
		busy.set(true);
		error.set(null);
		try {
			const { id } = await request<{ id: string }>("bot-save", {
				op: "create",
				name: name(),
				description: description(),
				handoffs: handoffs(),
				access: Object.entries(access()).filter(([, on]) => on).map(([g]) => g),
			});
			toast({ title: t("settings.bots.ready", { name: name().trim() }), description: t("settings.bots.readyDetail") });
			props.onDone(id);
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<Group title={t("settings.bots.new")} note={t("settings.bots.newNote")}>
			<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
				<Field label={t("common.name")} value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder={t("settings.bots.namePlaceholder")} autoCapitalize="sentences" error={error()} autoFocus testID="new-bot-name" />
				<Field label={t("settings.bots.seenAs")} value={description()} onChange={description.set} placeholder={t("settings.bots.seenAsPlaceholder")} testID="new-bot-description" />
			</View>
			<Each of={props.groups}>
				{(g) => <Row title={say(g().title)} detail={say(g().detail)} action={<Switch hideLabel label={say(g().title)} checked={access()[g().id] === true} onChange={(on) => access.update((a) => ({ ...a, [g().id]: on }))} />} />}
			</Each>
			<Row title={t("settings.bots.handoffs")} detail={t("settings.bots.handoffsNew")} action={<Switch hideLabel label={t("settings.bots.handoffs")} checked={handoffs()} onChange={handoffs.set} testID="new-bot-handoffs" />} />
			<View class={`flex-row gap-2 ${pointer ? "p-3" : "p-4"}`}>
				<Button label={t("settings.bots.create")} variant="primary" size="sm" loading={busy()} disabled={!name().trim()} onPress={() => void create()} testID="create-bot" />
				<Button label={t("common.cancel")} size="sm" onPress={() => props.onDone()} />
			</View>
		</Group>
	);
}

function BotAccess(props: { bot: Bot; groups: { id: string; title: Said; detail: Said }[]; onRemoved: (text: string) => void }) {
	const description = signal(props.bot.description);
	const removing = signal(false);
	const save = (body: Record<string, unknown>) => void request("bot-save", { op: "edit", botId: props.bot.id, ...body }).catch((e) => toastError(t("settings.bots.changeFailed"), errorText(e)));
	const remove = async () => {
		const name = props.bot.name;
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
			const reply = await confirmedFor<{ name: string; folder: string; where: string }>(DEFAULT_BOT, "bot-save", { op: "remove", botId: props.bot.id }, t("auth.remove", { name }));
			if (reply === undefined) return;
			const { folder, where } = reply.result;
			props.onRemoved(t(`settings.bots.removed.${where !== "trash" ? "kept" : deviceKind() === "mac" ? "trash" : "files"}`, { name, folder }));
		} catch (e) {
			toastError(t("settings.bots.removeFailed", { name }), errorText(e));
		} finally {
			removing.set(false);
		}
	};
	return (
		<>
			<Group title={t("settings.bots.access", { bot: props.bot.name })} note={t("settings.bots.accessNote")}>
				<View class={pointer ? "p-3" : "p-4"}>
					<Field label={t("settings.bots.seenAs")} value={description()} onChange={description.set} onBlur={() => description() !== props.bot.description && save({ description: description() })} placeholder={t("settings.bots.descriptionPlaceholder")} testID="bot-description" />
				</View>
				<Each of={props.groups}>
					{(g) => <Row title={say(g().title)} detail={say(g().detail)} action={<Switch hideLabel label={say(g().title)} checked={props.bot.access[g().id] === true} onChange={(on) => save({ access: { [g().id]: on } })} testID={`access-${g().id}`} />} />}
				</Each>
				<Row title={t("settings.bots.handoffs")} detail={t("settings.bots.handoffsBoth")} action={<Switch hideLabel label={t("settings.bots.handoffs")} checked={props.bot.handoffs} onChange={(on) => save({ handoffs: on })} testID="bot-handoffs" />} />
			</Group>
			<If when={props.bot.id !== DEFAULT_BOT}>
				<View class="items-start">
					<Button label={t("settings.bots.removeButton")} variant="danger" size="sm" loading={removing()} onPress={() => void remove()} testID="remove-bot" />
				</View>
			</If>
		</>
	);
}

function Usage() {
	const usage = resource(() => request<{ models?: Record<string, { cost?: { total?: number }; input?: number; output?: number }> }>("usage"));
	/** A model by the name the catalog gives it, else its id without the provider's. */
	const nameOf = (model: string) => Object.values(deviceState()?.models ?? {}).flat().find((m) => model === m.id || model === `${m.provider}/${m.id}`)?.name ?? model.split("/").at(-1)!;
	const rows = () =>
		Object.entries(usage()?.models ?? {})
			.map(([model, u]) => ({ model, cost: u.cost?.total ?? 0, tokens: (u.input ?? 0) + (u.output ?? 0) }))
			.sort((a, b) => b.cost - a.cost);
	const dollars = (n: number) => (n > 0 && n < 0.01 ? "< $0.01" : `$${n.toLocaleString(formatLocale(), { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`);
	return (
		<Group title={t("settings.usage.title")} note={t("settings.usage.note")}>
			<If when={usage()} else={<View class="items-center py-6"><Spinner size={18} /></View>}>
				<If when={rows().length > 0} else={<Row first title={t("settings.usage.empty")} icon="gauge" />}>
					<Each of={rows()} key={(r) => r.model}>
						{(r, i) => <Row first={i() === 0} title={nameOf(r().model)} detail={t("settings.usage.tokens", { count: r().tokens.toLocaleString(formatLocale()) })} value={dollars(r().cost)} icon="cpu" />}
					</Each>
					<If when={rows().length > 1}>
						<Row title={t("settings.usage.total")} value={dollars(rows().reduce((sum, r) => sum + r.cost, 0))} icon="gauge" iconTone="primary" />
					</If>
				</If>
			</If>
		</Group>
	);
}

type Dataset = { name: string; title: string; rows: number; bytes: number; tables: { name: string; rows: number }[]; problem?: string };

function Vault() {
	const info = resource(() => request<{ location: string; datasets: string; datasetList?: Dataset[]; files: number; bytes: number }>("vault"));
	const show = () => void showInFinder().catch((e) => toastError(t("settings.vault.openFailed"), errorText(e)));
	return (
		<>
			<Group title={t("settings.vault.location")} note={t("settings.vault.note")}>
				<Row first title={t(`settings.vault.where.${deviceKind()}`)} detail={info()?.location ?? "…"} icon="folder" action={currentDevice()?.kind === "mac" ? <Button label={t("settings.vault.show")} size="sm" onPress={show} testID="vault-show" /> : undefined} />
				<Row title={t("settings.vault.size")} value={info() ? t("settings.vault.files", { count: info()!.files, size: bytes(info()!.bytes) }) : "…"} icon="hard-drive" />
			</Group>
			<Group
				title={t("settings.vault.datasets.title")}
				note={t(`settings.vault.datasets.note.${deviceKind() === "mac" ? "mac" : "other"}`)}
			>
				<If when={(info()?.datasetList?.length ?? 0) > 0} else={<Row first title={info() ? t("settings.vault.datasets.empty") : "…"} icon="database" />}>
					<Each of={info()!.datasetList!} key={(d) => d.name}>
						{(d, i) => (
							<Row
								first={i() === 0}
								title={d().title}
								detail={d().problem ? t("settings.vault.datasets.problem", { problem: d().problem ?? "" }) : t(`settings.vault.rows.${plural(d().rows)}`, { count: d().rows.toLocaleString(formatLocale()), size: bytes(d().bytes) })}
								icon={d().problem ? "triangle-alert" : "database"}
								iconTone={d().problem ? "destructive" : "muted"}
								testID={`dataset-${d().name}`}
							/>
						)}
					</Each>
				</If>
			</Group>
		</>
	);
}

function DeviceTools() {
	return (
		<>
			<Group title={t("settings.tools.builtIn")} note={t("settings.tools.builtInNote")}>
				<Row first title={t("settings.tools.weather")} detail={t("settings.tools.weatherDetail")} icon="cloud-sun" value={t("policy.allow")} />
				<Row title={t("settings.tools.web")} detail={keyState().brave ? t("settings.tools.brave") : keyState().deepseek ? t("settings.tools.deepseek") : t("settings.tools.webNeedsKey")} icon="globe" value={keyState().brave || keyState().deepseek ? t("policy.allow") : t("common.off")} />
				<Row title={t("settings.category.vault")} detail={t("settings.tools.vaultDetail")} icon="notebook" value={t("policy.allow")} />
				<Row title={t("settings.tools.board")} detail={t("settings.tools.boardDetail")} icon="layout-grid" value={t("policy.allow")} />
			</Group>
			<If when={currentDevice()?.kind === "mac"}>
				<LocalShell />
			</If>
			<Group title={t("settings.tools.device")} note={t("settings.tools.deviceNote")}>
				<Row first title={t("settings.tools.location")} icon="map-pin" value={t("settings.tools.later")} />
				<Row title={t("settings.tools.calendar")} icon="calendar" value={t("settings.tools.later")} />
				<Row title={t("settings.tools.reminders")} icon="list-checks" value={t("settings.tools.later")} />
			</Group>
		</>
	);
}

/** This Mac's Tools → Local Shell (capabilities.md "Local shell"): set up a dedicated standard account, run the helper
 * there, then Verify and Enable with authentication. Disable blocks the next requests at once. */
function LocalShell() {
	const status = signal<{ enabled: boolean; user: string | null }>({ enabled: false, user: null });
	const account = signal("");
	void localShell.status().then((s) => {
		status.set(s);
		if (s.user) account.set(s.user);
	});
	const setup = signal<{ user: string; appUid: number } | null>(null);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const refresh = () => void localShell.status().then(status.set);
	const begin = async () => {
		error.set(null);
		try {
			const result = await localShell.setup(account().trim());
			setup.set({ user: result.user, appUid: result.appUid });
			refresh();
		} catch (e) {
			error.set(errorText(e));
		}
	};
	const enable = async () => {
		busy.set(true);
		error.set(null);
		try {
			await localShell.enable();
			setup.set(null);
			refresh();
			toast({ title: t("settings.shell.onToast"), description: t("settings.shell.onDetail") });
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const disable = async () => {
		try {
			await localShell.disable();
			refresh();
			toast({ title: t("settings.shell.offToast"), description: t("settings.shell.offDetail") });
		} catch (e) {
			toastError(t("settings.shell.offFailed"), errorText(e));
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Group title={t("settings.shell.title")} note={t("settings.shell.note")}>
			<If
				when={status().enabled}
				else={
					<View class={`gap-3 ${pad}`}>
						<If
							when={setup()}
							else={
								<>
									<Field label={t("settings.shell.account")} value={account()} onChange={(v) => { account.set(v); error.set(null); }} placeholder="divergent" autoCapitalize="none" error={error()} testID="shell-user" />
									<Button label={t("settings.shell.setUp")} size="sm" onPress={() => void begin()} disabled={!account().trim()} class="self-start" testID="shell-setup" />
								</>
							}
						>
							<Text class="text-[13px] leading-snug text-foreground">{t("settings.shell.instructions", { user: setup()?.user ?? "" })}</Text>
							<View class="rounded-(--radius-sm) bg-well px-3 py-2">
								<Text class="select-text font-mono text-[13px] text-foreground" testID="shell-command">{`./divergent-shell --app-uid ${setup()?.appUid}`}</Text>
							</View>
							<Text class="text-[13px] text-muted-foreground">{t("settings.shell.switchBack")}</Text>
							<If when={error()}>
								<Text class="text-[13px] text-destructive">{error()}</Text>
							</If>
							<View class="flex-row gap-2">
								<Button label={t("settings.shell.verify")} variant="primary" size="sm" loading={busy()} onPress={() => void enable()} testID="shell-enable" />
								<Button label={t("common.cancel")} size="sm" onPress={() => setup.set(null)} />
							</View>
						</If>
					</View>
				}
			>
				<Row first title={t("settings.shell.on", { user: status().user ?? "" })} detail={t("settings.shell.worksIn", { user: status().user ?? "" })} icon="terminal" iconTone="success" action={<Button label={t("settings.shell.disable")} size="sm" variant="danger" onPress={() => void disable()} testID="shell-disable" />} />
			</If>
		</Group>
	);
}

function AlwaysAllowed() {
	const grants = () => appState()?.grants ?? [];
	return (
		<Group note={t("settings.grants.note")}>
			<If when={grants().length > 0} else={<Row first title={t("settings.grants.empty")} detail={t("settings.grants.emptyDetail")} />}>
				<Each of={grants()} key={(g) => g.tool}>
					{(g, i) => <Row first={i() === 0} title={g().tool} icon="badge-check" action={<Button label={t("settings.grants.revoke")} size="sm" onPress={() => void request("preferences", { revokeGrant: g().tool }).catch((e) => toastError(t("settings.grants.failed"), errorText(e)))} />} />}
				</Each>
			</If>
		</Group>
	);
}

export const appearance = signal<"system" | "light" | "dark">("system");
void Storage.getItem("appearance").then((v) => {
	if (v === "light" || v === "dark" || v === "system") {
		appearance.set(v);
		setColorScheme(v);
	}
});

function Appearance() {
	return (
		<>
			<Group title={t("settings.appearance.title")} note={t("settings.appearance.note")}>
				<View class={pointer ? "p-3" : "p-4"}>
					<Segmented
						label={t("settings.appearance.title")}
						options={[{ value: "system", label: t("settings.appearance.system") }, { value: "light", label: t("settings.appearance.light") }, { value: "dark", label: t("settings.appearance.dark") }]}
						value={appearance()}
						onChange={(v) => {
							appearance.set(v);
							setColorScheme(v);
							void Storage.setItem("appearance", v);
						}}
					/>
				</View>
			</Group>
			<Group title={t("settings.language.title")} note={t("settings.language.note")} testID="language">
				<View class={pointer ? "p-3" : "p-4"}>
					<Segmented
						label={t("settings.language.title")}
						options={[{ value: "system", label: t("settings.language.system") }, ...LANGUAGES.map((l) => ({ value: l.value, label: l.name }))]}
						value={language()}
						onChange={chooseLanguage}
					/>
				</View>
			</Group>
		</>
	);
}

function NotificationsPage() {
	const permission = resource(() => Notifications.permission().catch(() => "unavailable" as const));
	return (
		<Group note={t("settings.notifications.note")}>
			<Row
				first
				title={t("settings.category.notifications")}
				detail={permission() === "granted" ? t("common.on") : permission() === "denied" ? t("settings.notifications.denied") : permission() === "unavailable" ? t("settings.notifications.unavailable") : t("settings.notifications.notSetUp")}
				icon="bell"
				action={permission() === "default" ? <Button label={t("settings.notifications.turnOn")} size="sm" variant="primary" onPress={() => void Notifications.requestPermission().then(() => permission.refetch())} /> : undefined}
			/>
		</Group>
	);
}

// ---- Quick Ask and Shortcuts (Mac) ----------------------------------------------

const APP_SHORTCUTS = [
	{ id: "thread", keys: "⌘1" },
	{ id: "board", keys: "⌘2" },
	{ id: "tasks", keys: "⌘3" },
	{ id: "routines", keys: "⌘4" },
	{ id: "notes", keys: "⌘5" },
	{ id: "search", keys: "⌘F" },
	{ id: "steps", keys: "⌥⌘↑ ⌥⌘↓" },
	{ id: "switchBots", keys: "⌃1–⌃9" },
	{ id: "settings", keys: "⌘," },
] as const;

function QuickAskAndShortcuts() {
	const busy = signal(false);
	const toggle = async (on: boolean) => {
		busy.set(true);
		try {
			const got = await setQuickAskShortcut(on);
			if (on && !got) toastError(t("settings.quickAsk.takenTitle"), t("settings.quickAsk.takenDetail"));
		} finally {
			busy.set(false);
		}
	};
	return (
		<>
			<Group title={t("settings.quickAsk.title")} note={t("settings.quickAsk.note", { bot: botName() })}>
				<Row first title={t("settings.quickAsk.title")} detail={t("settings.quickAsk.detail")} icon="sparkles" action={<Button label={t("common.open")} size="sm" onPress={openQuickAsk} testID="open-quick-ask" />} />
				<Row
					title={t("settings.quickAsk.shortcut")}
					detail={shortcutTaken() ? t("settings.quickAsk.shortcutTaken") : t("settings.quickAsk.shortcutDetail")}
					icon="command"
					action={<Switch label={t("settings.quickAsk.shortcutLabel")} hideLabel checked={shortcutOn()} disabled={busy()} onChange={(on) => void toggle(on)} testID="quick-ask-shortcut" />}
				/>
			</Group>
			<Group title={t("settings.shortcuts.title")}>
				<Each of={APP_SHORTCUTS}>{(s, i) => <Row first={i() === 0} title={t(`settings.shortcuts.${s().id}`)} value={s().keys} />}</Each>
			</Group>
		</>
	);
}

export { authenticate, Badge, Switch };
