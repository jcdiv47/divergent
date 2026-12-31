// Settings (docs/DESIGN.md "Navigation and Settings"): what belongs to this device, in four groups under its card, which
// opens Devices; what belongs to one bot is on the bot's page. Phones push each category; the Mac shows them in
// its own Settings window.

import { AlertDialog } from "nsh/base";
import { platform, resource, setColorScheme, signal, Storage, Text, View } from "nsh";
import { Application } from "nsh/desktop";
import { AppSettings } from "nsh/mobile";
import { t } from "nsh/i18n";
import { awayTitle, confirmedFor, currentDevice, deviceKind, deviceWording, keyState, login, type LoginStatus, offers, primaryBot, requestOf, SPACE, space, spaceAway, spaceStatus, spaceView, shareNow } from "../agent";
import { errorText } from "../errors";
import { avatarOf } from "../components/look";

const request = <T = unknown>(type: string, body: Record<string, unknown> = {}) => requestOf<T>(SPACE, type, body);
import { Page } from "../components/Page";
import { McpPage } from "./McpServers";
import { DevicesPage } from "./Space";
import { FinishSettingUp, toolsSeen } from "./FinishSettingUp";
import { Skills } from "./Skills";
import { SshPage } from "./SshHosts";
import { AwayPage } from "./Away";
import { dollars, SpendingPage } from "./Spending";
import { WebhooksPage } from "./Webhooks";
import { UpdatesPage } from "./Updates";
import { AiServicePage, AiServices, serviceOpen } from "./AiService";
import { ModelTierPage, openTier, tierEditing, TIERS } from "./ModelTier";
import { openQuickAsk, setQuickAskShortcut, shortcutOn, shortcutTaken } from "./QuickAsk";
import { bytes, dayAndTime, sentence, shortDate } from "../format";
import { chooseHours, chooseLanguage, formatLocale, hours, language, LANGUAGES, plural } from "../language";
import { push, type SettingsPage, settingsPage } from "../nav";
import { locationAccess } from "../location";
import { askBattery, batteryAllows, notificationAccess, setStaysConnected, staysConnected, turnOnNotifications } from "../notifications";
import { Button, Spinner, toast } from "nsh-ui";
import { EmptyState, gliding, Group, Icon, type IconName, IconTile, KeyField, type KeyFieldControl, pointer, Row, SearchField, Segmented, type SegmentedOption, SettingSwitch, StatusDot, TextField, type TileColor, toastError, transition } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

export type Category = { page: SettingsPage; title: string; icon: IconName; color: TileColor; group: SettingsGroup };
export type SettingsGroup = (typeof SETTINGS_GROUPS)[number];
export const SETTINGS_GROUPS = ["general", "data", "tools", "app"] as const;

export function deviceName(): string {
	return t(`device.this.${deviceWording()}`);
}

export function categories(): Category[] {
	const mac = currentDevice()?.kind === "mac";
	const all: (Category & { when?: boolean })[] = [
		{ page: "ai", title: t("ai.title"), icon: "sparkles", color: "indigo", group: "general" },
		{ page: "models", title: t("settings.category.models"), icon: "cpu", color: "indigo", group: "general", when: offers("models") },
		{ page: "usage", title: t("settings.category.usage"), icon: "gauge", color: "green", group: "general", when: offers("usage") },
		{ page: "devices", title: t("settings.category.devices"), icon: "smartphone", color: "blue", group: "data" },
		{ page: "vault", title: t("settings.category.vault"), icon: "folder", color: "cyan", group: "data", when: offers("vault") },
		{ page: "skills", title: t("settings.category.skills"), icon: "book-open", color: "orange", group: "tools", when: offers("skills") },
		{ page: "mcp", title: t("settings.category.mcp"), icon: "plug", color: "blue", group: "tools", when: offers("mcp") },
		{ page: "ssh", title: t("settings.category.ssh"), icon: "server", color: "gray", group: "tools", when: offers("ssh") },
		{ page: "webhooks", title: t("settings.category.webhooks"), icon: "link", color: "purple", group: "tools", when: spaceView()?.webhooks != null },
		{ page: "tools", title: t("settings.category.tools"), icon: "wrench", color: "gray", group: "tools", when: offers("tools") },
		{ page: "always", title: t("settings.category.always"), icon: "badge-check", color: "green", group: "tools", when: offers("always") },
		{ page: "appearance", title: t("settings.appearance.page"), icon: "palette", color: "purple", group: "app" },
		{ page: "notifications", title: t("settings.category.notifications"), icon: "bell", color: "orange", group: "app" },
		{ page: "away", title: t("away.title"), icon: "clock", color: "indigo", group: "app", when: spaceView()?.away !== undefined },
		{ page: "running", title: t("settings.category.running"), icon: "refresh-cw", color: "gray", group: "app", when: mac },
		{ page: "quickask", title: t("settings.category.quickAsk"), icon: "command", color: "gray", group: "app", when: mac },
		{ page: "updates", title: t("settings.category.updates"), icon: "refresh-cw", color: "blue", group: "app" },
	];
	return all.filter((category) => category.when !== false);
}

/** The categories a search finds, by their name or by what is in them ("dark"); all of them without one. */
export function searchSettings(query: string): Category[] {
	const all = categories();
	const words = query.toLowerCase().split(/\s+/).filter(Boolean);
	return all.filter((c) => {
		const text = `${c.title} ${t(`settings.keywords.${c.page}` as Parameters<typeof t>[0])}`.toLowerCase();
		return words.every((word) => text.includes(word));
	});
}

/** How this device stands with its space. */
export function statusText(): { label: string; tone: "success" | "warning" | "muted" } {
	const reach = spaceStatus().reach;
	if (reach === "connected") return { label: t("space.connected"), tone: "success" };
	if (reach === "unlocking") return { label: t("space.unlocking"), tone: "muted" };
	return spaceAway() ? { label: awayTitle(), tone: "warning" } : { label: t("common.connecting"), tone: "muted" };
}

const deviceIcon = (): IconName => (deviceKind() === "mac" ? "monitor" : "smartphone");

/** This device's card, which says whether its space can be reached. Opens Devices. */
export function DeviceCard(props: { onPress: () => void; /** In the Mac Settings sidebar: a row of it. */ compact?: boolean; selected?: boolean }) {
	return (
		<View role="button" accessibilityLabel={[deviceName(), statusText().label].join(t("list.separator"))} accessibilityState={{ selected: props.selected === true }} onPress={props.onPress} class={`flex-row items-center gap-3 ${props.compact ? `rounded-(--radius-lg) p-2 ${transition.wash} ${props.selected ? "bg-sidebar-accent" : "hover:bg-hover active:bg-pressed"}` : `rounded-(--panel-radius) bg-card p-4 active:opacity-80`} focus-visible:outline-(length:--ring-width) focus-visible:outline-ring`} style={continuous} testID="device-card">
			<IconTile icon={deviceIcon()} color="gray" />
			<View class="flex-1 gap-0.5">
				<Text class={`line-clamp-1 ${pointer ? "text-sm" : "text-lg"} font-semibold text-foreground`}>{deviceName()}</Text>
				<Text class={`text-[13px] ${statusText().tone === "warning" ? "text-warning-ink" : "text-muted-foreground"}`}>{statusText().label}</Text>
			</View>
			<If when={!props.compact}>
				<Icon name="chevron-right" size={14} tone="faint" />
			</If>
		</View>
	);
}

const groupTitle = (group: SettingsGroup) => t(`settings.group.${group}`);

/** The phone's Settings index. */
export function SettingsIndex(props: { open: (page: SettingsPage) => void }) {
	const query = signal("");
	const found = () => searchSettings(query());
	// The category is read where the row shows it, so its title follows the language.
	const row = (c: () => Category, first: () => boolean) => <Row first={first()} title={c().title} icon={c().icon} tile={c().color} chevron onPress={() => props.open(c().page)} testID={`settings-${c().page}`} />;
	return (
		<Page title={t("settings.title")} grouped testID="settings">
			<SearchField value={query()} onChange={query.set} placeholder={t("settings.search")} label={t("settings.search")} />
			<If
				when={!query().trim()}
				else={
					<If when={found().length > 0} else={<EmptyState icon="search" title={t("settings.noResults")} />}>
						<Group>
							<Each of={found()} key={(c) => c.page}>{(c, i) => row(c, () => i() === 0)}</Each>
						</Group>
					</If>
				}
			>
				<FinishSettingUp open={props.open} />
				<DeviceCard onPress={() => props.open("devices")} />
				<Each of={SETTINGS_GROUPS.filter((g) => categories().some((c) => c.group === g))}>
					{(group) => (
						<Group title={groupTitle(group())}>
							<Each of={categories().filter((c) => c.group === group())} key={(c) => c.page}>{(c, i) => row(c, () => i() === 0)}</Each>
						</Group>
					)}
				</Each>
			</If>
		</Page>
	);
}

export function titleOf(page: SettingsPage): string {
	return categories().find((c) => c.page === page)?.title ?? t("settings.title");
}

/** One Settings category's content. */
export function SettingsContent(props: { page: SettingsPage }) {
	// MCP Servers has its own pages: the list and each server's editor.
	if (props.page === "mcp") return <McpPage />;
	if (props.page === "ssh") return <SshPage />;
	if (props.page === "devices") return <DevicesPage />;
	if (props.page === "updates") return <UpdatesPage />;
	// A tier's model page takes its category's place in the Mac's Settings window, which has no page stack.
	if (props.page === "models")
		return (
			<If when={platform.desktop && tierEditing()} else={<CategoryPage page="models" />}>
				<ModelTierPage tier={tierEditing()!} onBack={() => tierEditing.set(null)} />
			</If>
		);
	if (props.page === "ai")
		return (
			<If when={platform.desktop && serviceOpen()} else={<CategoryPage page="ai" />}>
				<AiServicePage service={serviceOpen()!} onBack={() => serviceOpen.set(null)} />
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
			return <OnThisMac />;
		case "ai":
			return <AiServices />;
		case "models":
			return (
				<>
					<Models />
					<If when={offers("usage")}>
						<Usage />
					</If>
				</>
			);
		case "usage":
			return <SpendingPage />;
		case "vault":
			return <Vault />;
		case "tools":
			toolsSeen();
			return <DeviceTools />;
		case "skills":
			return <Skills />;
		case "webhooks":
			return <WebhooksPage />;
		case "always":
			return <AlwaysAllowed />;
		case "appearance":
			return <Appearance />;
		case "notifications":
			return <NotificationsPage />;
		case "away":
			return <AwayPage />;
		case "quickask":
			return <QuickAskAndShortcuts />;
		default:
			return <EmptyState icon="settings" title={t("settings.comingLater")} />;
	}
}

// ---- Running (Mac) ------------------------------------------------------------

/** Keep Running and Open at Login (server.md "The Mac app"). Turning Keep Running on quits the app so launchd starts it. */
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
			toast(on ? t("settings.running.keepOn") : t("settings.running.keepOff"));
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
				action={<SettingSwitch label={t("settings.running.keep")} hideLabel checked={status()?.keepRunning === true} disabled={!available() || busy()} onChange={(on) => void keepRunning(on)} testID="keep-running" />}
			/>
			<Row
				title={t("settings.running.login")}
				detail={status()?.keepRunning ? t("settings.running.loginCovered") : t("settings.running.loginDetail")}
				icon="log-in"
				action={<SettingSwitch label={t("settings.running.login")} hideLabel checked={atLogin() && status()?.keepRunning !== true} disabled={!available() || busy() || status()?.keepRunning === true} onChange={(on) => void openAtLogin(on)} testID="open-at-login" />}
			/>
		</Group>
	);
}

// ---- Models --------------------------------------------------------------------

function Models() {
	return (
		<Group title={t("settings.tiers.title")} note={t("settings.tiers.note")}>
			<Each of={TIERS}>
				{(tier, i) => {
					const current = () => spaceView()?.tiers[tier()];
					return <Row first={i() === 0} title={t(`tier.${tier()}.title`)} detail={t(`tier.${tier()}.detail`)} value={current()?.name} chevron onPress={() => openTier(tier())} testID={`tier-${tier()}`} />;
				}}
			</Each>
		</Group>
	);
}

function Usage() {
	const usage = resource(() => request<{ models?: Record<string, { cost?: { total?: number }; input?: number; output?: number }> }>("usage"));
	/** A model by the name the catalog gives it, else its id without the provider's. */
	const nameOf = (model: string) => Object.values(spaceView()?.models ?? {}).flat().find((m) => model === m.id || model === `${m.provider}/${m.id}`)?.name ?? model.split("/").at(-1)!;
	const rows = () =>
		Object.entries(usage()?.models ?? {})
			.map(([model, u]) => ({ model, cost: u.cost?.total ?? 0, tokens: (u.input ?? 0) + (u.output ?? 0) }))
			.sort((a, b) => b.cost - a.cost);
	return (
		<Group title={t("settings.usage.title")} note={t("settings.usage.note")}>
			<If when={usage()} else={<View class="items-center py-6"><Spinner class="size-4.5 text-muted-foreground" /></View>}>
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
	return (
		<>
			<Group>
				<Row first title={t("settings.vault.size")} value={info() ? t("settings.vault.files", { count: info()!.files, size: bytes(info()!.bytes) }) : "…"} icon="hard-drive" />
			</Group>
			<Group
				title={t("settings.vault.datasets.title")}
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

type Shareable = "calendar" | "reminders" | "location";

/** Whether this device shares one of its tools' data ahead of time, for when it isn't connected (server.md "Device tools"). */
function ShareRow(props: { kind: Shareable }) {
	const busy = signal(false);
	const id = () => spaceStatus().deviceId ?? "";
	const on = () => spaceView()?.sharing?.[id()]?.includes(props.kind) === true;
	const at = () => spaceView()?.shared?.[id()]?.[props.kind];
	const tool = () => (props.kind === "location" ? "location_current" : `${props.kind}_list`);
	const save = async (next: boolean) => {
		if (busy()) return;
		busy.set(true);
		try {
			const name = spaceStatus().devices.find((d) => d.id === id())?.name ?? deviceName();
			const done = await confirmedFor(SPACE, "share-save", { group: props.kind, on: next, name }, t(next ? "settings.share.onReason" : "settings.share.offReason", { what: t(`settings.share.${props.kind}.what`) }));
			// At once, and the system may ask now: the person is here.
			if (done && next) shareNow();
		} catch (e) {
			toastError(t("settings.tools.saveFailed"), errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<If when={spaceView()?.served?.[id()]?.includes(tool())}>
			<Row
				title={t("settings.share.title")}
				detail={on() ? (at() ? t("settings.share.last", { time: dayAndTime(at()!) }) : t("settings.share.none")) : t(`settings.share.${props.kind}.detail`)}
				icon="share"
				action={<SettingSwitch hideLabel label={t("settings.share.title")} checked={on()} disabled={busy()} onChange={(next) => void save(next)} testID={`share-${props.kind}`} />}
			/>
		</If>
	);
}

/** One group of the devices' tools: whether bots have it, and whether they ask before they add something. It shows once a
 * device has it. */
function DeviceGroup(props: { group: "calendar" | "reminders" | "alarms" | "photos" | "music" | "maps" | "health"; icon: "calendar" | "list-checks" | "alarm-clock" | "image" | "volume-2" | "map" | "activity" }) {
	const busy = signal(false);
	const on = () => spaceView()?.toolGroups?.[props.group] !== false;
	/** Whether it can ask or not before it does something: alarms and photos always do, and a map only shows. */
	const choice = () => (props.group === "calendar" || props.group === "reminders" || props.group === "music" ? props.group : null);
	const shares = () => (props.group === "calendar" || props.group === "reminders" ? props.group : null);
	const policy = () => spaceView()?.toolPolicies?.[props.group] ?? "allow";
	/** The devices that have it, by name, this one first. */
	const who = () => {
		const served = spaceView()?.served ?? {};
		return spaceStatus().devices.filter((d) => served[d.id]?.some((tool) => tool.startsWith(`${props.group}_`)));
	};
	const save = async (change: { on?: boolean; policy?: "allow" | "review" | "ask" }) => {
		if (busy()) return;
		busy.set(true);
		try {
			await confirmedFor(SPACE, "tools-save", { group: props.group, ...change }, t("auth.change", { name: t(`settings.tools.${props.group}.title`) }));
		} catch (e) {
			toastError(t("settings.tools.saveFailed"), errorText(e));
		} finally {
			busy.set(false);
		}
	};
	return (
		<If when={who().length > 0}>
			<Group note={t(`settings.tools.${props.group}.note`)} testID={`tools-${props.group}`}>
				<Row
					first
					title={t(`settings.tools.${props.group}.title`)}
					detail={t("settings.tools.on", { names: who().map((d) => d.name).join(t("list.separator")) })}
					icon={props.icon}
					action={<SettingSwitch hideLabel label={t(`settings.tools.${props.group}.title`)} checked={on()} onChange={(next) => void save({ on: next })} testID={`tools-${props.group}-on`} />}
				/>
				<If when={props.group === "photos" && on() && platform.os === "ios"}>
					<Row title={t("photos.open")} icon="search" iconTone="primary" chevron onPress={() => push({ name: "photo-search" })} testID="open-photo-search" />
				</If>
				<If when={on() && choice()}>
					<View class="gap-2 border-t border-border p-4">
						<Text class="text-[13px] text-muted-foreground">{t(`settings.tools.${choice()!}.before`)}</Text>
						<Segmented label={t(`settings.tools.${choice()!}.before`)} options={[{ value: "allow", label: t("policy.name.allow") }, { value: "review", label: t("policy.name.review") }, { value: "ask", label: t("policy.name.ask") }]} value={policy()} onChange={(next) => void save({ policy: next })} />
					</View>
					<If when={shares()}>{(kind) => <ShareRow kind={kind()} />}</If>
				</If>
			</Group>
		</If>
	);
}

function DeviceTools() {
	const location = locationAccess();
	return (
		<>
			<Group title={t("settings.tools.builtIn")} note={t("settings.tools.builtInNote")}>
				<Row first title={t("settings.tools.weather")} detail={t("settings.tools.weatherDetail")} icon="cloud-sun" value={t("settings.tools.allowed")} />
				<Row title={t("settings.tools.web")} detail={keyState().brave ? t("settings.tools.brave") : keyState().deepseek ? t("settings.tools.deepseek") : t("settings.tools.webNeedsKey")} icon="globe" value={keyState().brave || keyState().deepseek ? t("settings.tools.allowed") : t("common.off")} />
				<Row title={t("settings.category.vault")} detail={t("settings.tools.vaultDetail")} icon="notebook" value={t("settings.tools.allowed")} />
				<Row title={t("settings.tools.board")} detail={t("settings.tools.boardDetail")} icon="layout-grid" value={t("settings.tools.allowed")} />
			</Group>
			<Group title={t("settings.tools.device")} note={t("settings.tools.deviceNote")}>
				<Row
					first
					title={t("settings.tools.location")}
					detail={location() === "granted" ? t("settings.tools.locationOn") : location() === "denied" ? t(platform.desktop ? "settings.tools.locationOffMac" : "settings.tools.locationOff") : location() === "default" ? t("settings.tools.locationAsks") : undefined}
					icon="map-pin"
					value={location() === null ? undefined : t(location() === "granted" ? "settings.tools.allowed" : location() === "denied" ? "common.off" : location() === "default" ? "policy.ask" : "settings.tools.unavailable")}
					action={
						<If when={location() === "denied" && !platform.desktop}>
							<Button variant="secondary" size="sm" onPress={() => void AppSettings.open().catch(() => {})} testID="location-settings">{t("settings.notifications.openSettings")}</Button>
						</If>
					}
					testID="location-row"
				/>
				<ShareRow kind="location" />
			</Group>
			<DeviceGroup group="calendar" icon="calendar" />
			<DeviceGroup group="reminders" icon="list-checks" />
			<DeviceGroup group="alarms" icon="alarm-clock" />
			<DeviceGroup group="photos" icon="image" />
			<DeviceGroup group="music" icon="volume-2" />
			<DeviceGroup group="maps" icon="map" />
			<DeviceGroup group="health" icon="activity" />
		</>
	);
}

function AlwaysAllowed() {
	const grants = () => spaceView()?.grants ?? [];
	const botOf = (id: string) => spaceView()?.bots.find((b) => b.id === id);
	return (
		<Group note={t("settings.grants.note")}>
			<If when={grants().length > 0} else={<Row first title={t("settings.grants.empty")} detail={t("settings.grants.emptyDetail")} />}>
				<Each of={grants()} key={(g) => `${g.botId}/${g.tool}`}>
					{(g, i) => <Row first={i() === 0} title={g().tool} detail={botOf(g().botId)?.name} avatar={botOf(g().botId) && avatarOf(botOf(g().botId)!)} action={<Button variant="secondary" size="sm" onPress={() => void requestOf(g().botId, "preferences", { revokeGrant: g().tool }).catch((e) => toastError(t("settings.grants.failed"), errorText(e)))}>{t("settings.grants.revoke")}</Button>} />}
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

/** A setting of a few options in a `Group`: its words with the control at the end of the line, as in System Settings; under a
 * finger the control goes below them, as wide as the card. */
function ChoiceRow<T extends string>(props: { title: string; detail?: string; options: SegmentedOption<T>[]; value: T; onChange: (value: T) => void; first?: boolean; testID?: string }) {
	const control = (width: string) => <Segmented label={props.title} options={props.options} value={props.value} onChange={props.onChange} class={width} />;
	// One width for every control, so their edges line up from row to row.
	if (pointer) return <Row first={props.first} title={props.title} detail={props.detail} action={control("w-64")} testID={props.testID} />;
	return (
		<View class={props.first ? "" : "border-t border-border"} testID={props.testID}>
			<Row first title={props.title} detail={props.detail} />
			<View class="px-4 pb-4 pt-1">{control("w-full")}</View>
		</View>
	);
}

function Appearance() {
	return (
		<Group note={t("settings.appearance.note")}>
			<ChoiceRow
				first
				title={t("settings.appearance.title")}
				options={[{ value: "system", label: t("settings.appearance.system") }, { value: "light", label: t("settings.appearance.light") }, { value: "dark", label: t("settings.appearance.dark") }]}
				value={appearance()}
				onChange={(v) => {
					appearance.set(v);
					setColorScheme(v);
					void Storage.setItem("appearance", v);
				}}
				testID="appearance"
			/>
			<ChoiceRow
				title={t("settings.language.title")}
				detail={t("settings.language.note")}
				options={[{ value: "system", label: t("settings.language.system") }, ...LANGUAGES.map((l) => ({ value: l.value, label: l.name }))]}
				value={language()}
				onChange={chooseLanguage}
				testID="language"
			/>
			<ChoiceRow
				title={t("settings.hours.title")}
				detail={t("settings.hours.note")}
				options={[{ value: "system", label: t("settings.hours.system") }, { value: "12", label: t("settings.hours.h12") }, { value: "24", label: t("settings.hours.h24") }]}
				value={hours()}
				onChange={chooseHours}
				testID="hours"
			/>
		</Group>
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
						<Button variant={permission() === "denied" ? "secondary" : "default"} size="sm" onPress={() => void turnOnNotifications()} testID="turn-on-notifications">{t(permission() === "denied" ? "settings.notifications.openSettings" : "settings.notifications.turnOn")}</Button>
					</If>
				}
			/>
			<If when={platform.os === "android" && permission() === "granted"}>
				<Row
					title={t("notifications.stay.title")}
					detail={staysConnected() ? t("notifications.stay.detail") : t("notifications.stay.off")}
					icon="refresh-cw"
					action={<SettingSwitch label={t("notifications.stay.title")} hideLabel checked={staysConnected()} onChange={setStaysConnected} testID="stay-connected" />}
				/>
				<If when={staysConnected() && !batteryAllows()}>
					<Row title={t("notifications.stay.battery")} detail={t("notifications.stay.batteryDetail")} icon="triangle-alert" iconTone="warning" action={<Button variant="secondary" size="sm" onPress={askBattery} testID="allow-battery">{t("notifications.stay.allow")}</Button>} />
				</If>
			</If>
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
				<Row first title={t("settings.quickAsk.title")} detail={t("settings.quickAsk.detail")} icon="sparkles" action={<Button variant="secondary" size="sm" onPress={openQuickAsk} testID="open-quick-ask">{t("common.open")}</Button>} />
				<Row
					title={t("settings.quickAsk.shortcut")}
					detail={shortcutTaken() ? t("settings.quickAsk.shortcutTaken") : t("settings.quickAsk.shortcutDetail")}
					icon="command"
					action={<SettingSwitch label={t("settings.quickAsk.shortcutLabel")} hideLabel checked={shortcutOn()} disabled={busy()} onChange={(on) => void toggle(on)} testID="quick-ask-shortcut" />}
				/>
			</Group>
			<Group title={t("settings.shortcuts.title")}>
				<Each of={APP_SHORTCUTS}>{(s, i) => <Row first={i() === 0} title={t(`settings.shortcuts.${s().id}`)} value={s().keys} />}</Each>
			</Group>
		</>
	);
}
