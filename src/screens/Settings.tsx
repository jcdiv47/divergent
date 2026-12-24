// Settings (docs/DESIGN.md "Navigation and Settings"): what belongs to this device, in four groups under its card, which
// opens Running and Keys; what belongs to one bot is on the bot's page. Phones push each category; the Mac shows them in
// its own Settings window.

import { AlertDialog } from "nsh/base";
import { platform, resource, setColorScheme, signal, Storage, Text, View } from "nsh";
import { Application } from "nsh/desktop";
import { t } from "nsh/i18n";
import { authenticate, localShell, login, type LoginStatus, currentDevice, DEVICE, deviceKind, deviceState, deviceWording, keyState, keyStoreName, primaryBot, refreshKeys, removeKey, requestFor, showInFinder } from "../agent";
import { errorText } from "../errors";
import { avatarOf } from "../components/look";

/** Settings are this device's own, whichever bot shows: a paired Mac's are changed on the Mac (devices.md "Using a hub's
 * bots"). */
const request = <T = unknown>(type: string, body: Record<string, unknown> = {}) => requestFor<T>(DEVICE, type, body);
import { Page } from "../components/Page";
import { McpPage } from "./McpServers";
import { BackupsPage } from "./Backups";
import { DevicesPage } from "./Kits";
import { Skills } from "./Skills";
import { SshPage } from "./SshHosts";
import { UpdatesPage } from "./Updates";
import { WebhooksPage } from "./Webhooks";
import { ModelTierPage, openTier, tierEditing, TIERS } from "./ModelTier";
import { openQuickAsk, setQuickAskShortcut, shortcutOn, shortcutTaken } from "./QuickAsk";
import { bytes, sentence, shortDate } from "../format";
import { chooseLanguage, formatLocale, language, LANGUAGES, plural } from "../language";
import { type SettingsPage, settingsPage } from "../nav";
import { notificationAccess, turnOnNotifications } from "../notifications";
import { Badge, Button, Empty, Field, gliding, Group, KeyField, type KeyFieldControl, Icon, IconTile, pointer, Row, SearchField, Segmented, Spinner, StatusDot, Switch, type TileColor, toast, toastError, transition } from "../ui";
import type { IconName } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

export type Category = { page: SettingsPage; title: string; icon: IconName; color: TileColor; group: SettingsGroup };
export type SettingsGroup = (typeof SETTINGS_GROUPS)[number];
export const SETTINGS_GROUPS = ["general", "device", "tools", "app"] as const;

export function deviceName(): string {
	return t(`device.this.${deviceWording()}`);
}

export function categories(): Category[] {
	return [
		{ page: "models", title: t("settings.category.models"), icon: "cpu", color: "indigo", group: "general" },
		{ page: "usage", title: t("settings.category.usage"), icon: "gauge", color: "green", group: "general" },
		{ page: "vault", title: t("settings.category.vault"), icon: "folder", color: "cyan", group: "device" },
		...(currentDevice()?.kind === "mac" ? [{ page: "backups" as const, title: t("settings.category.backups"), icon: "archive" as const, color: "orange" as const, group: "device" as const }] : []),
		{ page: "devices", title: t("settings.category.devices"), icon: "smartphone", color: "blue", group: "device" },
		{ page: "skills", title: t("settings.category.skills"), icon: "book-open", color: "orange", group: "tools" },
		{ page: "mcp", title: t("settings.category.mcp"), icon: "plug", color: "blue", group: "tools" },
		...(currentDevice()?.kind === "mac"
			? [
					{ page: "ssh" as const, title: t("settings.category.ssh"), icon: "server" as const, color: "gray" as const, group: "tools" as const },
					{ page: "webhooks" as const, title: t("settings.category.webhooks"), icon: "link" as const, color: "purple" as const, group: "tools" as const },
				]
			: []),
		{ page: "tools", title: t(`settings.category.tools.${deviceWording()}`), icon: "wrench", color: "gray", group: "tools" },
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

const deviceIcon = (): IconName => (deviceKind() === "mac" ? "monitor" : "smartphone");
/** Whether this device's bots run, and how many there are. */
const runs = () => {
	const count = deviceState()?.bots.length ?? 0;
	return statusText().tone === "success" ? t(`settings.device.runs.${plural(count)}`, { count }) : statusText().label;
};

/** This device's card: how many bots run on it, or what keeps them from running. Opens Running and Keys. */
export function DeviceCard(props: { onPress: () => void; /** In the Mac Settings sidebar: a row of it. */ compact?: boolean; selected?: boolean }) {
	return (
		<View role="button" accessibilityLabel={[deviceName(), runs()].join(t("list.separator"))} accessibilityState={{ selected: props.selected === true }} onPress={props.onPress} class={`flex-row items-center gap-3 ${props.compact ? `rounded-(--radius) p-2 ${transition.wash} ${props.selected ? "bg-sidebar-selected" : "hover:bg-hover active:bg-pressed"}` : `rounded-(--radius-lg) ${pointer ? "bg-muted p-3" : "bg-card p-4"} active:opacity-80`} focus-visible:outline-2 focus-visible:outline-ring`} style={continuous} testID="device-card">
			<IconTile icon={deviceIcon()} color="gray" />
			<View class="flex-1 gap-0.5">
				<Text class={`line-clamp-1 ${pointer ? "text-[14px]" : "text-lg"} font-semibold text-foreground`}>{deviceName()}</Text>
				<Text class={`text-[13px] ${statusText().tone === "warning" ? "text-warning" : "text-muted-foreground"}`}>{runs()}</Text>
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
				<DeviceCard onPress={() => props.open("running")} />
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
	// A tier's model page takes its category's place in the Mac's Settings window, which has no page stack.
	if (props.page === "models")
		return (
			<If when={platform.desktop && tierEditing()} else={<CategoryPage page="models" />}>
				<ModelTierPage tier={tierEditing()!} onBack={() => tierEditing.set(null)} />
			</If>
		);
	return <CategoryPage page={props.page} />;
}

function CategoryPage(props: { page: SettingsPage }) {
	return (
		<Page title={titleOf(props.page)} grouped>
			<PageContent page={props.page} />
		</Page>
	);
}

/** One page's content. The page is picked in the body, which runs once: picked
 * by a function in the JSX, it would be built again, its drafts and open forms lost, whenever an `If` at its top changed. */
function PageContent(props: { page: SettingsPage }) {
	switch (props.page) {
		case "running":
			return <RunningAndKeys />;
		case "models":
			return <Models />;
		case "usage":
			return <Usage />;
		case "vault":
			return <Vault />;
		case "tools":
			return <DeviceTools />;
		case "skills":
			return <Skills />;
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
			description: t("settings.keys.removeDetail", { store: keyStoreName() }),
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
				<IconTile icon={deviceIcon()} color="gray" />
				<View class="flex-1 gap-1">
					<Text class="text-[15px] font-semibold text-foreground">{deviceName()}</Text>
					<StatusDot tone={statusText().tone} label={statusText().label} />
				</View>
			</View>
			<If when={currentDevice()?.kind === "mac"}>
				<OnThisMac />
			</If>
			<Group title={t("settings.keys.model")} note={t("settings.keys.modelNote", { store: keyStoreName() })}>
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

// ---- Models and Home Area -----------------------------------------------------

function Models() {
	const homeName = signal(deviceState()?.homeArea?.name ?? "");
	const lat = signal(deviceState()?.homeArea ? String(deviceState()!.homeArea!.latitude) : "");
	const lon = signal(deviceState()?.homeArea ? String(deviceState()!.homeArea!.longitude) : "");
	const saved = signal(false);
	const saving = signal(false);
	const values = () => JSON.stringify([homeName(), lat(), lon()]);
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
			await request("preferences", { homeArea: home });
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
			<Group title={t("settings.home.title")} note={t("settings.home.note")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("common.name")} value={homeName()} onChange={homeName.set} placeholder={t("settings.home.placeholder")} />
					<View class="flex-row gap-3">
						<Field label={t("settings.home.latitude")} value={lat()} onChange={lat.set} placeholder="30.27" class="flex-1" />
						<Field label={t("settings.home.longitude")} value={lon()} onChange={lon.set} placeholder="120.15" class="flex-1" />
					</View>
					<Button label={saved() ? t("common.saved") : t("settings.home.save")} variant="primary" size="sm" icon={saved() ? "check" : undefined} loading={saving()} disabled={values() === kept()} onPress={() => void savePrefs()} class="self-start" />
				</View>
			</Group>
			<Group title={t("settings.tiers.title")} note={t("settings.tiers.note")}>
				<Each of={TIERS}>
					{(tier, i) => {
						const current = () => deviceState()?.tiers[tier()];
						return <Row first={i() === 0} title={t(`tier.${tier()}.title`)} detail={t(`tier.${tier()}.detail`)} value={current()?.name} chevron onPress={() => openTier(tier())} testID={`tier-${tier()}`} />;
					}}
				</Each>
			</Group>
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
			<Group title={t("settings.vault.location")} note={t(`settings.vault.note.${deviceWording() === "android" ? "android" : "files"}`)}>
				<Row first title={t(`settings.vault.where.${deviceWording()}`)} detail={deviceWording() === "android" ? undefined : (info()?.location ?? "…")} icon="folder" action={currentDevice()?.kind === "mac" ? <Button label={t("settings.vault.show")} size="sm" onPress={show} testID="vault-show" /> : undefined} />
				<Row title={t("settings.vault.size")} value={info() ? t("settings.vault.files", { count: info()!.files, size: bytes(info()!.bytes) }) : "…"} icon="hard-drive" />
			</Group>
			<Group
				title={t("settings.vault.datasets.title")}
				note={t(`settings.vault.datasets.note.${deviceWording() === "android" ? "android" : deviceKind() === "mac" ? "mac" : "other"}`)}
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
	const grants = () => deviceState()?.grants ?? [];
	const botOf = (id: string) => deviceState()?.bots.find((b) => b.id === id);
	return (
		<Group note={t("settings.grants.note")}>
			<If when={grants().length > 0} else={<Row first title={t("settings.grants.empty")} detail={t("settings.grants.emptyDetail")} />}>
				<Each of={grants()} key={(g) => `${g.botId}/${g.tool}`}>
					{(g, i) => <Row first={i() === 0} title={g().tool} detail={botOf(g().botId)?.name} avatar={botOf(g().botId) && avatarOf(botOf(g().botId)!)} action={<Button label={t("settings.grants.revoke")} size="sm" onPress={() => void requestFor(g().botId, "preferences", { revokeGrant: g().tool }).catch((e) => toastError(t("settings.grants.failed"), errorText(e)))} />} />}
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
	const permission = notificationAccess;
	return (
		<Group note={t("settings.notifications.note")}>
			<Row
				first
				title={t("settings.category.notifications")}
				detail={permission() === "granted" ? t("common.on") : permission() === "denied" ? t("settings.notifications.denied") : permission() === "unavailable" ? t("settings.notifications.unavailable") : t("settings.notifications.notSetUp")}
				icon="bell"
				action={
					<If when={permission() === "default" || (permission() === "denied" && !platform.desktop)}>
						<Button label={t(permission() === "denied" ? "settings.notifications.openSettings" : "settings.notifications.turnOn")} size="sm" variant={permission() === "denied" ? "secondary" : "primary"} onPress={() => void turnOnNotifications()} testID="turn-on-notifications" />
					</If>
				}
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
	{ id: "library", keys: "⌘6" },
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
			<Group title={t("settings.quickAsk.title")} note={t("settings.quickAsk.note", { bot: primaryBot()?.name ?? "" })}>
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
