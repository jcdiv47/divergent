// Settings (docs/DESIGN.md "Navigation and Settings"): one catalog in four groups under the assistant's identity card,
// which opens Running and Keys. Phones push each category; the Mac shows them in its own Settings window.

import { AlertDialog } from "nsh/base";
import { Notifications, platform, resource, setColorScheme, signal, Storage, Text, untracked, View } from "nsh";
import { Application } from "nsh/desktop";
import { t } from "nsh/i18n";
import { appState, authenticate, localShell, login, type LoginStatus, type Bot, confirmedFor, currentBot, currentBotRecord, currentDevice, currentHub, currentHubReach, DEFAULT_BOT, deviceState, hubState, keyState, refreshKeys, removeKey, requestFor, selectBot, showInFinder } from "../agent";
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
import { ModelTierPage, openTier, TIER_INFO, tierEditing } from "./ModelTier";
import { openQuickAsk, setQuickAskShortcut, shortcutOn, shortcutTaken } from "./QuickAsk";
import { bytes } from "../format";
import { chooseLanguage, language, LANGUAGES } from "../language";
import { openRoom, type SettingsPage, settingsPage } from "../nav";
import { Badge, Button, Empty, Field, Group, KeyField, type KeyFieldControl, Icon, IconTile, pointer, Row, Segmented, StatusDot, Switch, TextArea, type TileColor, toast, toastError } from "../ui";
import type { IconName } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

export type Category = { page: SettingsPage; title: string; icon: IconName; color: TileColor; group: "Assistant" | "Device" | "Tools" | "App" };

export function deviceName(): string {
	const kind = currentDevice()?.kind;
	return kind === "mac" ? "This Mac" : kind === "tablet" ? "This iPad" : "This iPhone";
}

export function categories(): Category[] {
	return [
		{ page: "profile", title: "Profile and Models", icon: "user-round", color: "blue", group: "Assistant" },
		{ page: "directions", title: "Directions", icon: "shield-check", color: "orange", group: "Assistant" },
		{ page: "memory", title: "Memory", icon: "brain", color: "pink", group: "Assistant" },
		{ page: "bots", title: "Bots", icon: "bot", color: "indigo", group: "Assistant" },
		{ page: "usage", title: "Usage and Budgets", icon: "gauge", color: "green", group: "Assistant" },
		{ page: "vault", title: "Vault", icon: "folder", color: "cyan", group: "Device" },
		...(currentDevice()?.kind === "mac" ? [{ page: "backups" as const, title: "Backups", icon: "archive" as const, color: "orange" as const, group: "Device" as const }] : []),
		{ page: "devices", title: "Devices", icon: "smartphone", color: "blue", group: "Device" },
		{ page: "mcp", title: "MCP Servers", icon: "plug", color: "blue", group: "Tools" },
		...(currentDevice()?.kind === "mac"
			? [
					{ page: "ssh" as const, title: "SSH Hosts", icon: "server" as const, color: "gray" as const, group: "Tools" as const },
					{ page: "webhooks" as const, title: "Webhooks", icon: "link" as const, color: "purple" as const, group: "Tools" as const },
				]
			: []),
		{ page: "tools", title: `${deviceName()}'s Tools`, icon: "wrench", color: "gray", group: "Tools" },
		{ page: "always", title: "Always Allowed", icon: "badge-check", color: "green", group: "Tools" },
		{ page: "appearance", title: t("settings.appearance.title"), icon: "palette", color: "purple", group: "App" },
		{ page: "notifications", title: "Notifications", icon: "bell", color: "orange", group: "App" },
		...(currentDevice()?.kind === "mac" ? [{ page: "quickask" as const, title: "Quick Ask and Shortcuts", icon: "command" as const, color: "gray" as const, group: "App" as const }] : []),
		{ page: "updates", title: "Updates", icon: "refresh-cw", color: "blue", group: "App" },
	];
}

export function statusText(): { label: string; tone: "success" | "warning" | "muted" } {
	const s = deviceState();
	if (!s) return { label: "Starting…", tone: "muted" };
	if (s.keyed.length === 0) return { label: "Needs a model key", tone: "warning" };
	return { label: "Running", tone: "success" };
}

/** The assistant's identity card: where it runs and, only when it isn't running, a dot on the avatar and the state
 * beside it. Opens Running and Keys. */
export function IdentityCard(props: { onPress: () => void; compact?: boolean }) {
	const name = () => deviceState()?.bots[0]?.name ?? "Jarvis";
	const running = () => statusText().tone === "success";
	const dot = () => (statusText().tone === "warning" ? "bg-warning" : "bg-faint");
	return (
		<View role="button" accessibilityLabel={`${name()}, runs on ${deviceName().replace("This", "this")}. ${statusText().label}`} onPress={props.onPress} class={`flex-row items-center gap-3 rounded-(--radius-lg) ${pointer ? "bg-muted p-3" : "bg-card p-4"} active:opacity-80`} style={continuous} testID="identity-card">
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
				<Text class="text-[13px] text-muted-foreground">{running() ? `Runs on ${deviceName().replace("This", "this")}` : statusText().label}</Text>
			</View>
			<Icon name="chevron-right" size={14} tone="faint" />
		</View>
	);
}

/** The phone's Settings index. */
export function SettingsIndex(props: { open: (page: SettingsPage) => void }) {
	const groups = ["Assistant", "Device", "Tools", "App"] as const;
	return (
		<Page title="Settings" grouped testID="settings">
			<IdentityCard onPress={() => props.open("running")} />
			<Each of={[...groups]}>
				{(group) => (
					<Group title={group() === "Device" ? deviceName() : group()}>
						<Each of={categories().filter((c) => c.group === group())} key={(c) => c.page}>
							{(c, i) => <Row first={i() === 0} title={c().title} icon={c().icon} tile={c().color} chevron onPress={() => props.open(c().page)} testID={`settings-${c().page}`} />}
						</Each>
					</Group>
				)}
			</Each>
		</Page>
	);
}

export function titleOf(page: SettingsPage): string {
	if (page === "running") return "Running and Keys";
	return categories().find((c) => c.page === page)?.title ?? "Settings";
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
	const mac = () => currentHubReach()?.hubName ?? "the Mac";
	return (
		<Group
			title={bot()?.name ?? "Bot"}
			note={`${bot()?.name ?? "This bot"} runs on ${mac()}, which keeps its models, Directions, memory, usage and grants. Open Settings on ${mac()} to see or change them.`}
			testID="hub-bot-settings"
		>
			<Row first title="Runs on" value={mac()} icon="monitor" />
			<If when={bot()?.description}>
				<Row title="Description" detail={bot()!.description} icon="text-quote" />
			</If>
			<If when={bot()?.persona}>
				<Row title="Persona" detail={bot()!.persona} icon="user-round" />
			</If>
		</Group>
	);
}

/** One page's content, for this device's own bot or this device. */
function BotOrDevicePage(props: { page: SettingsPage }) {
	return (
		<>
			{(() => {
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
						return <Empty icon="settings" title="Coming later" />;
				}
			})()}
		</>
	);
}

// ---- Running and Keys -------------------------------------------------------

const MODEL_KEYS: { service: string; title: string; unlocks: string }[] = [
	{ service: "openai", title: "OpenAI", unlocks: "Chat models, Read Aloud voices and Talk's Realtime mode" },
	{ service: "openrouter", title: "OpenRouter", unlocks: "Models from many providers" },
	{ service: "deepseek", title: "DeepSeek", unlocks: "DeepSeek models, web search and page reading" },
];
const SERVICE_KEYS: { service: string; title: string; unlocks: string }[] = [
	{ service: "brave", title: "Brave", unlocks: "Web search" },
	{ service: "amap", title: "Amap", unlocks: "Places and routes" },
];

function KeyRow(props: { service: string; title: string; unlocks: string; first: boolean }) {
	const open = signal(false);
	const busy = signal(false);
	const error = signal<string | null>(null);
	let field: KeyFieldControl | undefined;
	const has = () => keyState()[props.service] === true;
	const save = () => {
		if (busy()) return;
		if (!field?.filled()) {
			error.set("Paste the key first.");
			return;
		}
		busy.set(true);
		error.set(null);
		// The field saves the key itself, straight to the Keychain, after device authentication.
		field.save();
	};
	const saved = () => {
		busy.set(false);
		open.set(false);
		refreshKeys();
		toast({ title: `${props.title} key saved` });
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: `Remove the ${props.title} key?`,
			description: "It's deleted from this device's Keychain.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "remove", label: "Remove", role: "destructive" },
			],
		});
		if (action !== "remove") return;
		try {
			await removeKey(props.service);
		} catch (error) {
			toastError("The key wasn't removed", error instanceof Error ? error.message : String(error));
		}
	};
	return (
		<View>
			<Row
				first={props.first}
				title={props.title}
				detail={has() ? `Saved · ${props.unlocks}` : props.unlocks}
				icon={has() ? "circle-check" : "key-round"}
				iconTone={has() ? "success" : "muted"}
				action={has() ? <Button label="Remove…" size="sm" onPress={() => void remove()} /> : <Button label={open() ? "Cancel" : "Add…"} size="sm" onPress={() => {
							error.set(null);
							open.update((v) => !v);
						}} testID={`add-${props.service}`} />}
			/>
			<If when={open()}>
				<View class={`gap-2 ${pointer ? "px-3 pb-3" : "px-4 pb-4"}`}>
					<KeyField
						service={props.service}
						label={`${props.title} key`}
						placeholder="Paste the key"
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
					<Button label="Save Key" variant="primary" size="sm" loading={busy()} onPress={save} class="self-start" />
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
					<Text class="text-[15px] font-semibold text-foreground">{`${deviceState()?.bots[0]?.name ?? "Jarvis"} runs on ${deviceName().replace("This", "this")}`}</Text>
					<StatusDot tone={statusText().tone} label={statusText().label} />
				</View>
			</View>
			<If when={currentDevice()?.kind === "mac"}>
				<OnThisMac />
			</If>
			<Group title="Model Keys" note="Keys go to this device's Keychain and never leave it. The assistant only knows which services have one.">
				<Each of={MODEL_KEYS}>{(k, i) => <KeyRow {...k()} first={i() === 0} />}</Each>
			</Group>
			<Group title="Service Keys">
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
				title: "Turn on Keep Running?",
				description: "Divergent quits and starts again in a moment, then starts at login and again after a crash. Quit still stops it.",
				actions: [
					{ id: "cancel", label: "Cancel", role: "cancel" },
					{ id: "on", label: "Turn On and Restart" },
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
			toast({ title: on ? "Keep Running is on" : "Keep Running is off" });
		} catch (e) {
			toastError(on ? "Keep Running didn't turn on" : "Keep Running didn't turn off", e instanceof Error ? e.message : String(e));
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
			toastError(on ? "Open at Login didn't turn on" : "Open at Login didn't turn off", e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
			refresh();
		}
	};
	const available = () => status()?.available === true;
	return (
		<Group title="On This Mac" note={available() ? "Routines and tasks run only while Divergent runs. Closing the window leaves it running in the menu bar." : "Keep Running and Open at Login work in the installed app."} testID="on-this-mac">
			<Row
				first
				title="Keep Running"
				detail="Starts Divergent at login, and again after a crash. Quit stops it."
				icon="refresh-cw"
				action={<Switch label="Keep Running" hideLabel checked={status()?.keepRunning === true} disabled={!available() || busy()} onChange={(on) => void keepRunning(on)} testID="keep-running" />}
			/>
			<Row
				title="Open at Login"
				detail={status()?.keepRunning ? "Keep Running already starts Divergent at login." : "Opens Divergent when you log in."}
				icon="log-in"
				action={<Switch label="Open at Login" hideLabel checked={atLogin() && status()?.keepRunning !== true} disabled={!available() || busy() || status()?.keepRunning === true} onChange={(on) => void openAtLogin(on)} testID="open-at-login" />}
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
	const savePrefs = async () => {
		const latitude = Number(lat().replace(",", "."));
		const longitude = Number(lon().replace(",", "."));
		const home = homeName().trim() && Number.isFinite(latitude) && Number.isFinite(longitude) && lat().trim() && lon().trim() ? { name: homeName().trim(), latitude, longitude } : homeName().trim() === "" ? null : undefined;
		if (home === undefined) {
			toastError("Check the home area", "Enter a name and both coordinates, like 30.27 and 120.15.");
			return;
		}
		await request("preferences", { persona: persona(), homeArea: home });
		saved.set(true);
		setTimeout(() => saved.set(false), 1500);
	};
	return (
		<>
			<Group title="Persona" note={`Added to ${botName()}'s own voice. Keep it short.`}>
				<View class={pointer ? "p-3" : "p-4"}>
					<TextArea label="Persona" variant="field" value={persona()} onChange={persona.set} placeholder="Call me JC. Be playful." />
				</View>
			</Group>
			<Group title="Home Area" note="Weather uses it when no place is named. The assistant sees the name.">
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label="Name" value={homeName()} onChange={homeName.set} placeholder="Home" />
					<View class="flex-row gap-3">
						<Field label="Latitude" value={lat()} onChange={lat.set} placeholder="30.27" class="flex-1" />
						<Field label="Longitude" value={lon()} onChange={lon.set} placeholder="120.15" class="flex-1" />
					</View>
				</View>
			</Group>
			<Button label={saved() ? "Saved" : "Save Preferences"} variant="primary" onPress={() => void savePrefs()} class="self-start" />
			<Group title="Model Tiers" note="With one key, every tier uses that provider. A saved choice always wins.">
				<Each of={TIER_INFO}>
					{(t, i) => {
						const current = () => appState()?.tiers[t().tier];
						return <Row first={i() === 0} title={t().title} detail={t().detail} value={current()?.name} chevron onPress={() => openTier(t().tier)} testID={`tier-${t().tier}`} />;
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
			const sent = (await confirmedFor(untracked(localBot), "directions", { text: value() }, `Change ${botName()}'s Directions`)) !== undefined;
			if (sent) {
				toast({ title: "Directions saved" });
				text.set(null);
				memoryVersion.update((v) => v + 1);
			}
		} finally {
			saving.set(false);
		}
	};
	return (
		<>
			<Group title="Directions" note="Standing rules in your own words, like “use metric units”. Saved as Directions.md in your vault. Saving asks you to authenticate.">
				<View class={pointer ? "p-3" : "p-4"}>
					<TextArea label="Directions" variant="field" value={value()} onChange={(v) => text.set(v)} placeholder="- Use metric units&#10;- Call me JC" testID="directions-text" />
				</View>
			</Group>
			<Button label="Save" variant="primary" loading={saving()} disabled={text() === null} onPress={() => void save()} class="self-start" />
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
			toastError("The fact wasn't saved", error instanceof Error ? error.message : String(error));
		}
	};
	const saveSkill = async () => {
		try {
			await request("skill-save", { name: skillName().trim(), description: skillDescription(), body: skillBody() });
			skillName.set("");
			skillDescription.set("");
			skillBody.set("");
			memoryVersion.update((v) => v + 1);
			toast({ title: "Skill saved" });
		} catch (error) {
			toastError("The skill wasn't saved", error instanceof Error ? error.message : String(error));
		}
	};
	return (
		<>
			<Group title={`Facts · ${botName()}`} note={`What ${botName()} knows about you, from Facts.md in its vault folder. Pinned facts come first; temporary ones expire.`}>
				<If when={(memory()?.facts.length ?? 0) > 0} else={<Row first title="No facts yet" detail={`${botName()} remembers what you tell it, or add one below.`} />}>
					<Each of={memory()?.facts ?? []} key={(f) => f.id}>
						{(f, i) => (
							<Row
								first={i() === 0}
								title={f().text}
								detail={`${f().tag === "pinned" ? "Pinned" : f().tag === "perishable" ? `Until ${f().until}` : "Standard"} · ${f().date}`}
								action={<Button label="Forget" size="sm" variant="ghost" onPress={() => void request("memory-edit", { op: "forget", id: f().id, revision: memory()?.revision }).then(() => memoryVersion.update((v) => v + 1))} />}
							/>
						)}
					</Each>
				</If>
			</Group>
			<Group title="Add Fact">
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label="Fact" value={newFact()} onChange={newFact.set} placeholder="Allergic to peanuts" onSubmit={() => void add()} />
					<Segmented label="Retention" options={[{ value: "pinned", label: "Pinned" }, { value: "aging", label: "Standard" }, { value: "perishable", label: "Temporary" }]} value={tag()} onChange={(v) => tag.set(v as never)} />
					<Button label="Add Fact" variant="primary" size="sm" onPress={() => void add()} class="self-start" />
				</View>
			</Group>
			<Group title={`Skills · ${botName()}`} note={`Saved procedures ${botName()} can follow. Keep passwords and keys out of them.`}>
				<Each of={memory()?.skills ?? []} key={(s) => s.name}>
					{(s, i) => <Row first={i() === 0} title={s().name} detail={s().description} icon="book-open" />}
				</Each>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"} ${(memory()?.skills.length ?? 0) > 0 ? "border-t border-hairline" : ""}`}>
					<Field label="New Skill" value={skillName()} onChange={skillName.set} placeholder="ferry-check" autoCapitalize="none" />
					<Field label="When to use it" value={skillDescription()} onChange={skillDescription.set} placeholder="Checking ferry times to the island" />
					<TextArea label="Steps" variant="field" value={skillBody()} onChange={skillBody.set} placeholder="1. Search the ferry company's timetable…" />
					<Button label="Save Skill" variant="primary" size="sm" disabled={!skillName().trim()} onPress={() => void saveSkill()} class="self-start" />
				</View>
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
			<Group title="Bots" note={removed() ?? "Each bot has its own Thread, Board, memory, tasks and routines. They share this device's keys and budget."}>
				<Each of={bots()} key={(b) => b.id}>
					{(b, i) => (
						<Row
							first={i() === 0}
							title={b().name}
							detail={[b().description, botActivity(b())].filter(Boolean).join(" · ") || undefined}
							icon="bot"
							iconTone={!currentHub() && b().id === currentBot() ? "primary" : "muted"}
							value={!currentHub() && b().id === currentBot() ? "Current" : b().id === DEFAULT_BOT ? "Default" : undefined}
							onPress={() => selectBot(b().id)}
							testID={`bots-${b().id}`}
						/>
					)}
				</Each>
				<Row title="New Bot" icon="plus" iconTone="primary" onPress={() => creating.update((v) => !v)} testID="new-bot" />
			</Group>
			<If when={currentHubReach()?.paired && hubState()}>
				{/* A paired Mac's bots, read-only: their settings are changed on the Mac (devices.md "Using a hub's bots"). */}
				<Group title={`On ${currentHubReach()?.hubName ?? "the Mac"}`} note={`These bots run on ${currentHubReach()?.hubName ?? "the Mac"}. Open Settings there to change a connector, a key, a bot's access or its Directions.`}>
					<Each of={hubState()?.bots ?? []} key={(b) => b.id}>
						{(b, i) => (
							<Row
								first={i() === 0}
								title={b().name}
								detail={b().description || undefined}
								icon="monitor"
								value={currentHub() && b().id === currentBot() ? "Current" : undefined}
								onPress={() => selectBot(b().id, currentHubReach()?.hubId ?? null)}
								testID={`hub-bots-${b().id}`}
							/>
						)}
					</Each>
				</Group>
			</If>
			<Group title="Rooms" note="Two to eight of your bots discuss what you post. Each member needs Ask and Answer Other Bots on.">
				<Each of={deviceState()?.rooms ?? []} key={(r) => r.id}>
					{(r, i) => <Row first={i() === 0} title={r().name} detail={r().members.map((m) => m.name).join(", ")} icon="users" chevron onPress={() => openRoom(r().id)} testID={`rooms-${r().id}`} />}
				</Each>
				<Row first={(deviceState()?.rooms ?? []).length === 0} title="New Room" icon="plus" iconTone="primary" onPress={() => newRoom.update((v) => !v)} testID="new-room" />
			</Group>
			<If when={newRoom()}>
				<NewRoom onDone={(id) => {
					newRoom.set(false);
					if (id) openRoom(id);
				}} />
			</If>
			<If when={creating()}>
				<NewBot
					groups={groups()}
					onDone={(id) => {
						creating.set(false);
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
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<Group title="New Room" note="Choose two to eight bots. Bots with Ask and Answer Other Bots off can't join.">
			<View class={pointer ? "p-3" : "p-4"}>
				<Field label="Name" value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder="House" autoCapitalize="sentences" error={error()} testID="new-room-name" />
			</View>
			<Each of={deviceState()?.bots ?? []} key={(b) => b.id}>
				{(b) => (
					<Row
						title={b().name}
						detail={b().handoffs ? b().description || undefined : "Ask and Answer Other Bots is off"}
						action={<Switch hideLabel label={b().name} disabled={!b().handoffs} checked={members().includes(b().id)} onChange={(on) => members.update((list) => (on ? [...list, b().id] : list.filter((id) => id !== b().id)))} testID={`room-member-${b().id}`} />}
					/>
				)}
			</Each>
			<View class={`flex-row gap-2 ${pointer ? "p-3" : "p-4"}`}>
				<Button label="Create Room" variant="primary" size="sm" loading={busy()} disabled={!name().trim() || members().length < 2} onPress={() => void create()} testID="create-room" />
				<Button label="Cancel" size="sm" onPress={() => props.onDone()} />
			</View>
		</Group>
	);
}

function NewBot(props: { groups: { id: string; title: string; detail: string }[]; onDone: (id?: string) => void }) {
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
			toast({ title: `${name().trim()} is ready`, description: "Set its persona in Profile and Models and its standing instructions in Directions." });
			props.onDone(id);
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<Group title="New Bot" note="Enable just the tools it needs. You can change its access later.">
			<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
				<Field label="Name" value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder="Homelab" autoCapitalize="sentences" error={error()} autoFocus testID="new-bot-name" />
				<Field label="How other bots see it" value={description()} onChange={description.set} placeholder="Looks after the home server and network" testID="new-bot-description" />
			</View>
			<Each of={props.groups}>
				{(g) => <Row title={g().title} detail={g().detail} action={<Switch hideLabel label={g().title} checked={access()[g().id] === true} onChange={(on) => access.update((a) => ({ ...a, [g().id]: on }))} />} />}
			</Each>
			<Row title="Ask and Answer Other Bots" detail="Lets it hand requests to your other bots and answer theirs" action={<Switch hideLabel label="Ask and Answer Other Bots" checked={handoffs()} onChange={handoffs.set} testID="new-bot-handoffs" />} />
			<View class={`flex-row gap-2 ${pointer ? "p-3" : "p-4"}`}>
				<Button label="Create Bot" variant="primary" size="sm" loading={busy()} disabled={!name().trim()} onPress={() => void create()} testID="create-bot" />
				<Button label="Cancel" size="sm" onPress={() => props.onDone()} />
			</View>
		</Group>
	);
}

function BotAccess(props: { bot: Bot; groups: { id: string; title: string; detail: string }[]; onRemoved: (text: string) => void }) {
	const description = signal(props.bot.description);
	const removing = signal(false);
	const save = (body: Record<string, unknown>) => void request("bot-save", { op: "edit", botId: props.bot.id, ...body }).catch((e) => toastError("The change wasn't saved", e instanceof Error ? e.message : String(e)));
	const remove = async () => {
		const name = props.bot.name;
		const { action } = await AlertDialog.show({
			title: `Remove ${name}?`,
			description: `Its routines and tasks end, it leaves its rooms, and the window goes back to Jarvis. Its folder moves from the vault to the Trash, where you can put it back.`,
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "remove", label: "Remove Bot", role: "destructive" },
			],
		});
		if (action !== "remove") return;
		removing.set(true);
		try {
			const reply = await confirmedFor<{ name: string; folder: string; where: string }>(DEFAULT_BOT, "bot-save", { op: "remove", botId: props.bot.id }, `Remove ${name}`);
			if (reply === undefined) return;
			const { folder, where } = reply.result;
			const trash = currentDevice()?.kind === "mac" ? "the Trash" : "Recently Deleted in Files";
			props.onRemoved(where === "trash" ? `${name} was removed. Its folder “${folder}” is in ${trash}.` : `${name} was removed. Its folder “${folder}” stays in the vault.`);
		} catch (e) {
			toastError(`${name} wasn't removed`, e instanceof Error ? e.message : String(e));
		} finally {
			removing.set(false);
		}
	};
	return (
		<>
			<Group title={`Edit Current Bot Access · ${props.bot.name}`} note="Turning a tool group off applies on the next call; it can't recall a command already sent.">
				<View class={pointer ? "p-3" : "p-4"}>
					<Field label="How other bots see it" value={description()} onChange={description.set} onBlur={() => description() !== props.bot.description && save({ description: description() })} placeholder="What this bot is for" testID="bot-description" />
				</View>
				<Each of={props.groups}>
					{(g) => <Row title={g().title} detail={g().detail} action={<Switch hideLabel label={g().title} checked={props.bot.access[g().id] === true} onChange={(on) => save({ access: { [g().id]: on } })} testID={`access-${g().id}`} />} />}
				</Each>
				<Row title="Ask and Answer Other Bots" detail="Needed on both bots for a handoff" action={<Switch hideLabel label="Ask and Answer Other Bots" checked={props.bot.handoffs} onChange={(on) => save({ handoffs: on })} testID="bot-handoffs" />} />
			</Group>
			<If when={props.bot.id !== DEFAULT_BOT}>
				<View class="items-start">
					<Button label="Remove Bot…" variant="danger" size="sm" loading={removing()} onPress={() => void remove()} testID="remove-bot" />
				</View>
			</If>
		</>
	);
}

function Usage() {
	const usage = resource(() => request<{ models?: Record<string, { cost?: { total?: number }; input?: number; output?: number }> }>("usage"));
	const rows = () => Object.entries(usage()?.models ?? {}).map(([model, u]) => ({ model, cost: u.cost?.total ?? 0, tokens: (u.input ?? 0) + (u.output ?? 0) }));
	return (
		<Group title="Spend by Model" note="Estimated from each provider's prices. Budgets come later.">
			<If when={rows().length > 0} else={<Row first title="No usage yet" />}>
				<Each of={rows()} key={(r) => r.model}>
					{(r, i) => <Row first={i() === 0} title={r().model} detail={`${r().tokens.toLocaleString()} tokens`} value={`$${r().cost.toFixed(4)}`} icon="cpu" />}
				</Each>
			</If>
		</Group>
	);
}

type Dataset = { name: string; title: string; rows: number; bytes: number; tables: { name: string; rows: number }[]; problem?: string };

function Vault() {
	const info = resource(() => request<{ location: string; datasets: string; datasetList?: Dataset[]; files: number; bytes: number }>("vault"));
	const show = () => void showInFinder().catch((e) => toastError("Couldn't open the vault folder", e instanceof Error ? e.message : String(e)));
	return (
		<>
			<Group title="Location" note="Your directions, facts, notes and skills are plain files here. Edit them in any app; Divergent notices. Each device has its own vault and never syncs it.">
				<Row first title={currentDevice()?.kind === "mac" ? "Vault folder" : "Files → On My iPhone → Divergent"} detail={info()?.location ?? "…"} icon="folder" action={currentDevice()?.kind === "mac" ? <Button label="Show in Finder" size="sm" onPress={show} testID="vault-show" /> : undefined} />
				<Row title="Size" value={info() ? `${info()!.files} files · ${bytes(info()!.bytes)}` : "…"} icon="hard-drive" />
			</Group>
			<Group
				title="Datasets"
				note={`Tables of your data, kept in the app's private storage, where other apps can't read them.${currentDevice()?.kind === "mac" ? "" : " Deleting the app deletes them."} To bring in a CSV, JSON or SQLite file, put it in the vault's Import folder and ask your assistant.`}
			>
				<If when={(info()?.datasetList?.length ?? 0) > 0} else={<Row first title={info() ? "No datasets yet" : "…"} icon="database" />}>
					<Each of={info()!.datasetList!} key={(d) => d.name}>
						{(d, i) => (
							<Row
								first={i() === 0}
								title={d().title}
								detail={d().problem ? `Not being written: ${d().problem}` : `${d().rows.toLocaleString()} ${d().rows === 1 ? "row" : "rows"} · ${bytes(d().bytes)}`}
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
			<Group title="Built In" note="Weather uses Open-Meteo and needs no key. Web search and page reading use your DeepSeek or Brave key.">
				<Row first title="Weather" detail="Forecasts for a named place or your home area" icon="cloud-sun" value="Allow" />
				<Row title="Web" detail={keyState().brave ? "Brave search" : keyState().deepseek ? "DeepSeek search and Fetch" : "Needs a DeepSeek or Brave key"} icon="globe" value={keyState().brave || keyState().deepseek ? "Allow" : "Off"} />
				<Row title="Vault" detail="Notes, facts, skills" icon="notebook" value="Allow" />
				<Row title="Board" detail="Artifacts you keep" icon="layout-grid" value="Allow" />
			</Group>
			<If when={currentDevice()?.kind === "mac"}>
				<LocalShell />
			</If>
			<Group title="Device Tools" note="Location, Calendar, Reminders and Health come later; a tool this device doesn't offer is never used.">
				<Row first title="Location" icon="map-pin" value="Later" />
				<Row title="Calendar" icon="calendar" value="Later" />
				<Row title="Reminders" icon="list-checks" value="Later" />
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
			error.set(e instanceof Error ? e.message : String(e));
		}
	};
	const enable = async () => {
		busy.set(true);
		error.set(null);
		try {
			await localShell.enable();
			setup.set(null);
			refresh();
			toast({ title: "Local shell is on", description: "Every operation still asks you first." });
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const disable = async () => {
		try {
			await localShell.disable();
			refresh();
			toast({ title: "Local shell is off", description: "Stop the helper in the dedicated account with Control-C." });
		} catch (e) {
			toastError("It wasn't turned off", e instanceof Error ? e.message : String(e));
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Group title="Local Shell" note="Runs commands and edits files in a separate standard macOS account with no admin rights or personal files, never yours. Every operation asks you first, and only operator and coder tasks you start can use it.">
			<If
				when={status().enabled}
				else={
					<View class={`gap-3 ${pad}`}>
						<If
							when={setup()}
							else={
								<>
									<Field label="Dedicated account's short name" value={account()} onChange={(v) => { account.set(v); error.set(null); }} placeholder="divergent" autoCapitalize="none" error={error()} testID="shell-user" />
									<Button label="Set Up Local Shell" size="sm" onPress={() => void begin()} disabled={!account().trim()} class="self-start" testID="shell-setup" />
								</>
							}
						>
							<Text class="text-[13px] leading-snug text-foreground">{`Switch to the ${setup()?.user} account, open Terminal in the folder with divergent-shell, run this and leave it running:`}</Text>
							<View class="rounded-(--radius-sm) bg-well px-3 py-2">
								<Text class="select-text font-mono text-[13px] text-foreground" testID="shell-command">{`./divergent-shell --app-uid ${setup()?.appUid}`}</Text>
							</View>
							<Text class="text-[13px] text-muted-foreground">Then switch back here. No password goes into Divergent.</Text>
							<If when={error()}>
								<Text class="text-[13px] text-destructive">{error()}</Text>
							</If>
							<View class="flex-row gap-2">
								<Button label="Verify and Enable" variant="primary" size="sm" loading={busy()} onPress={() => void enable()} testID="shell-enable" />
								<Button label="Cancel" size="sm" onPress={() => setup.set(null)} />
							</View>
						</If>
					</View>
				}
			>
				<Row first title={`On · ${status().user}`} detail={`Works in ${status().user}'s Divergent folder`} icon="terminal" iconTone="success" action={<Button label="Disable Local Shell" size="sm" variant="danger" onPress={() => void disable()} testID="shell-disable" />} />
			</If>
		</Group>
	);
}

function AlwaysAllowed() {
	const grants = () => appState()?.grants ?? [];
	return (
		<Group title="Always Allowed" note="Tools you allowed from an approval card with Always Allow This. Revoke one to be asked again.">
			<If when={grants().length > 0} else={<Row first title="Nothing yet" detail="Grants appear here when you choose Always Allow This." />}>
				<Each of={grants()} key={(g) => g.tool}>
					{(g, i) => <Row first={i() === 0} title={g().tool} icon="badge-check" action={<Button label="Revoke…" size="sm" onPress={() => void request("preferences", { revokeGrant: g().tool })} />} />}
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
		<Group title="Notifications" note="Answers you didn't wait for, approvals, decisions, reminders and routine results arrive as notifications while the Thread isn't on screen.">
			<Row
				first
				title="Notifications"
				detail={permission() === "granted" ? "On" : permission() === "denied" ? "Turned off in system settings" : permission() === "unavailable" ? "Not available in this build" : "Not set up"}
				icon="bell"
				action={permission() === "default" ? <Button label="Turn On" size="sm" variant="primary" onPress={() => void Notifications.requestPermission().then(() => permission.refetch())} /> : undefined}
			/>
		</Group>
	);
}

// ---- Quick Ask and Shortcuts (Mac) ----------------------------------------------

const APP_SHORTCUTS: { title: string; keys: string }[] = [
	{ title: "Thread", keys: "⌘1" },
	{ title: "Board", keys: "⌘2" },
	{ title: "Tasks", keys: "⌘3" },
	{ title: "Routines", keys: "⌘4" },
	{ title: "Notes", keys: "⌘5" },
	{ title: "Search", keys: "⌘F" },
	{ title: "Previous or Next Message", keys: "⌥⌘↑ ⌥⌘↓" },
	{ title: "Switch Bots", keys: "⌃1–⌃9" },
	{ title: "Settings", keys: "⌘," },
];

function QuickAskAndShortcuts() {
	const busy = signal(false);
	const toggle = async (on: boolean) => {
		busy.set(true);
		try {
			const got = await setQuickAskShortcut(on);
			if (on && !got) toastError("Another app uses ⌥⌘J", "The menu bar still opens Quick Ask.");
		} finally {
			busy.set(false);
		}
	};
	return (
		<>
			<Group title="Quick Ask" note={`Asks ${botName()}, the bot selected in the main window. The answer and any approvals appear in the Thread.`}>
				<Row first title="Quick Ask" detail="Also in the menu bar's sparkle menu." icon="sparkles" action={<Button label="Open" size="sm" onPress={openQuickAsk} testID="open-quick-ask" />} />
				<Row
					title="Global Shortcut"
					detail={shortcutTaken() ? "Another app uses ⌥⌘J. The menu bar still opens Quick Ask." : "⌥⌘J opens Quick Ask from any app."}
					icon="command"
					action={<Switch label="Global Shortcut, Option-Command-J" hideLabel checked={shortcutOn()} disabled={busy()} onChange={(on) => void toggle(on)} testID="quick-ask-shortcut" />}
				/>
			</Group>
			<Group title="Shortcuts in Divergent">
				<Each of={APP_SHORTCUTS}>{(s, i) => <Row first={i() === 0} title={s().title} value={s().keys} />}</Each>
			</Group>
		</>
	);
}

export { authenticate, Badge, Switch };
