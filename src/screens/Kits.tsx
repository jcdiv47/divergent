// Settings → Devices and setup kits (docs/architecture/devices.md "The relay", "Pairing", setup-kits.md): the relay's
// address and token, on the Mac its paired devices and Pair a Device, Make Setup Kit…, the kits this device made, and
// Use a Setup Link with its preview. No key passes through here:
// a key typed for a kit goes from the secure field into Rust, and a kit's keys reach the UI only as provider names.

import { AlertDialog } from "nsh/base";
import { cleanup, Clipboard, effect, Image, resource, Scroll, signal, Text, untracked, View, windowSize } from "nsh";
import { t } from "nsh/i18n";
import { canPair, currentDevice, DEVICE, type CreatedKit, devices, type DevicesStatus, deviceState, hubLink, type HubLinkStatus, keyStoreName, type KitPlan, kitLink, kits, type MadeKit, pairLink, type PairState, currentHubReach, requestFor } from "../agent";
import { errorText, hostText } from "../errors";
import { Page } from "../components/Page";
import { ago } from "../format";
import { say } from "../said";
import { formatLocale } from "../language";
import type { TierName } from "./ModelTier";
import type { Skill } from "./Skills";
import { Badge, Button, Checkbox, CodeScanner, Field, FormSheet, Group, KeyField, type KeyFieldControl, pointer, Row, Segmented, toast, toastError } from "../ui";

const PROVIDERS: Record<string, string> = { openai: "OpenAI", openrouter: "OpenRouter", deepseek: "DeepSeek", brave: "Brave Search", amap: "Amap" };
const until = (at: number) => new Date(at * 1000).toLocaleDateString(formatLocale(), { month: "short", day: "numeric" });

// ---- Settings → Devices ---------------------------------------------------------------------------------------

export function DevicesPage() {
	const relay = signal(kits.relay());
	const address = signal(relay().address ?? "");
	const error = signal<string | null>(null);
	const tokenError = signal<string | null>(null);
	const saving = signal(false);
	const making = signal(false);
	const version = signal(0);
	const made = resource(
		() => (relay().address ? version() + 1 : 0),
		(v) => (v === 0 ? Promise.resolve([] as MadeKit[]) : kits.made()),
	);
	let token: KeyFieldControl | undefined;
	const saveAddress = async () => {
		saving.set(true);
		error.set(null);
		try {
			relay.set(await kits.setRelay(address()));
			address.set(relay().address ?? "");
			toast({ title: relay().address ? t("devices.relay.saved") : t("devices.relay.removed") });
		} catch (e) {
			error.set(errorText(e));
		} finally {
			saving.set(false);
		}
	};
	const revoke = async (kit: MadeKit) => {
		const { action } = await AlertDialog.show({
			title: t("kits.revokeTitle", { name: kit.name }),
			description: kit.state === "claimed" ? t("kits.revokeUsed") : t("kits.revokeUnused"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "revoke", label: t("kits.revoke"), role: "destructive" },
			],
		});
		if (action !== "revoke") return;
		try {
			await kits.revoke(kit.id);
			version.update((v) => v + 1);
		} catch (e) {
			toastError(t("kits.revokeFailed"), errorText(e));
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={t("settings.category.devices")} grouped testID="devices-page">
			<Group title={t("devices.relay.title")} note={t("devices.relay.note")}>
				<View class={`gap-3 ${pad}`}>
					<Field label={t("common.address")} value={address()} onChange={(v) => { address.set(v); error.set(null); }} placeholder="relay.example.com" keyboardType="url" autoCapitalize="none" error={error()} testID="relay-address" />
					<Button label={address().trim() ? t("devices.relay.saveAddress") : t("devices.relay.remove")} size="sm" loading={saving()} disabled={address().trim() === (relay().address ?? "")} onPress={() => void saveAddress()} class="self-start" testID="relay-save" />
					<If when={relay().address}>
						<KeyField
							service="relay"
							purpose="relay"
							label={t("devices.relay.token")}
							placeholder={relay().token ? t("devices.relay.tokenSaved") : t("devices.relay.tokenPlaceholder")}
							error={tokenError()}
							help={t("devices.relay.tokenHelp", { store: keyStoreName() })}
							onSubmit={() => token?.save()}
							onFilledChange={() => tokenError.set(null)}
							onSaved={() => {
								relay.set(kits.relay());
								toast({ title: t("devices.relay.tokenToast") });
							}}
							onFailed={(m) => tokenError.set(m)}
							control={(c) => (token = c)}
							testID="relay-token"
						/>
						<Button label={t("devices.relay.saveToken")} size="sm" onPress={() => token?.save()} class="self-start" testID="relay-token-save" />
					</If>
				</View>
			</Group>
			<If when={currentDevice()?.kind === "mac"} else={<If when={canPair()}><HubLinkGroup /></If>}>
				<HubDevices />
			</If>
			<Group title={t("kits.title")} note={t("kits.note")}>
				<Row first title={t("kits.makeButton")} icon="package" chevron onPress={() => making.set(true)} testID="kit-make" />
				<Row title={t("welcome.useSetupLink")} icon="link" chevron onPress={() => kitLink.set("")} testID="kit-use" />
				<Each of={made() ?? []} key={(k) => k.id}>
					{(kit) => (
						<Row
							title={kit().name}
							detail={kit().state === "claimed" ? (kit().claimedAt ? t("kits.used", { ago: ago(kit().claimedAt! * 1000).toLowerCase() }) : t("kits.usedAlready")) : kit().state === "unknown" ? t("kits.relayUnreachable") : t("kits.waiting", { date: until(kit().expiresAt) })}
							icon={kit().state === "claimed" ? "circle-check" : "clock"}
							action={<Button label={t("common.revoke")} size="sm" variant="secondary" onPress={() => void revoke(kit())} testID={`kit-revoke-${kit().id}`} />}
						/>
					)}
				</Each>
			</Group>
			<MakeKitSheet open={making()} onClose={() => { making.set(false); version.update((v) => v + 1); }} />
		</Page>
	);
}

// ---- the Mac hub's devices ------------------------------------------------------------------------------------

const platformName = (platform: string) => (platform === "ios" ? t("devices.platform.ios") : platform === "android" ? "Android" : platform);

/** On the Mac: whether it can connect devices, its paired devices with Unpair…, and Pair a Device…. */
function HubDevices() {
	const status = signal<DevicesStatus>({ role: "hub", tunnel: "off", paired: [] });
	const pairing = signal(false);
	const refresh = () => void devices.status().then((next) => status.set(next));
	refresh();
	const id = setInterval(refresh, 2000);
	cleanup(() => clearInterval(id));
	const unpair = async (device: { id: string; name: string }) => {
		const { action } = await AlertDialog.show({
			title: t("devices.unpairTitle", { name: device.name }),
			description: t("devices.unpairDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "unpair", label: t("devices.unpair"), role: "destructive" },
			],
		});
		if (action !== "unpair") return;
		try {
			await devices.unpair(device.id);
			refresh();
			toast({ title: t("devices.unpaired", { name: device.name }) });
		} catch (e) {
			toastError(t("devices.unpairFailed"), errorText(e));
		}
	};
	const tunnelDetail = () => {
		const s = status();
		if (s.tunnel === "running") return t("devices.tunnel.running");
		if (s.tunnel === "starting") return t("devices.tunnel.starting");
		if (s.tunnel === "error") return s.error ? hostText(s.error) : t("devices.tunnel.error");
		if (s.tunnel === "unavailable") return t("devices.tunnel.unavailable");
		return t("devices.tunnel.off");
	};
	return (
		<Group title={t("devices.paired.title")} note={t("devices.paired.note")}>
			<Row first title={status().tunnel === "running" ? t("devices.state.ready") : status().tunnel === "error" ? t("devices.state.error") : t("devices.state.off")} detail={tunnelDetail()} icon={status().tunnel === "running" ? "circle-check" : status().tunnel === "error" ? "triangle-alert" : "circle-dot"} iconTone={status().tunnel === "error" ? "destructive" : status().tunnel === "running" ? "success" : "muted"} testID="hub-state" />
			<Each of={status().paired} key={(d) => d.id}>
				{(device) => (
					<Row
						title={device().name}
						detail={`${platformName(device().platform)} · ${device().connected ? t("devices.connected") : t("devices.notConnected")}`}
						icon="smartphone"
						action={<Button label={t("devices.unpairButton")} size="sm" variant="secondary" onPress={() => void unpair(device())} testID={`unpair-${device().id}`} />}
					/>
				)}
			</Each>
			<Row title={t("devices.pairButton")} icon="plus" chevron onPress={() => status().tunnel === "running" && pairing.set(true)} testID="pair-device" />
			<PairSheet open={pairing()} onClose={() => { pairing.set(false); refresh(); }} />
		</Group>
	);
}

/** Pair a Device: authenticates, shows the code until a device comes, then its six digits and Pair "<name>". */
function PairSheet(props: { open: boolean; onClose: () => void }) {
	const code = signal<{ link: string; qr: string } | null>(null);
	const state = signal<PairState>({ state: "none" });
	const busy = signal(false);
	const error = signal<string | null>(null);
	let poll: ReturnType<typeof setInterval> | undefined;
	const stop = () => {
		if (poll) clearInterval(poll);
		poll = undefined;
	};
	cleanup(stop);
	const close = () => {
		stop();
		if (state().state !== "paired") devices.pairCancel();
		code.set(null);
		state.set({ state: "none" });
		error.set(null);
		props.onClose();
	};
	effect(() => {
		if (!props.open) return;
		untracked(() => {
			void (async () => {
				try {
					code.set(await devices.pairStart());
					state.set({ state: "waiting", expiresIn: 600 });
					poll = setInterval(async () => {
						const next = await devices.pairStatus();
						if (!poll) return;
						state.set(next);
						if (next.state === "paired") {
							stop();
							toast({ title: t("devices.pair.done", { name: next.name }) });
							close();
						} else if (next.state === "cancelled" || next.state === "expired" || next.state === "failed") stop();
					}, 1000);
				} catch (e) {
					error.set(errorText(e));
				}
			})();
		});
	});
	const accept = async () => {
		busy.set(true);
		try {
			await devices.pairAccept();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const s = () => state();
	const confirming = () => s().state === "confirm";
	const replaced = () => (s() as { replaces?: string | null }).replaces;
	const finished = () => ["cancelled", "expired", "failed"].includes(s().state) || (error() !== null && code() === null);
	return (
		<FormSheet
			open={props.open}
			onClose={close}
			title={confirming() ? t("devices.pair.confirmTitle") : t("devices.pair.title")}
			description={
				confirming()
					? replaced()
						? `${t("devices.pair.confirmDetail")} ${t("devices.pair.replaces", { name: replaced()! })}`
						: t("devices.pair.confirmDetail")
					: t("devices.pair.detail")
			}
			commitLabel={confirming() ? t("devices.pair.commit", { name: (s() as { name: string }).name }) : finished() ? t("common.done") : t("common.cancel")}
			commitOnly={!confirming()}
			busy={busy()}
			onCommit={() => (confirming() ? void accept() : close())}
			testID="pair-sheet"
			commitTestID="pair-commit"
		>
			<View class="items-center gap-4">
				<If when={code() && s().state === "waiting"}>
					<Image src={code()!.qr} accessibilityLabel={t("devices.pair.qr")} class="size-56" />
					<Button label={t("kits.copyLink")} size="sm" onPress={() => void Clipboard.writeText(code()!.link).then(() => toast({ title: t("devices.pair.copied") }))} testID="pair-copy" />
					<Text class="text-xs text-muted-foreground">{t("devices.pair.waiting")}</Text>
				</If>
				<If when={confirming()}>
					<Text class="text-[15px] text-foreground">{`${(s() as { name: string }).name} · ${platformName((s() as { platform: string }).platform)}`}</Text>
					<Text class="select-text font-mono text-3xl tracking-widest text-foreground" testID="pair-code">{(s() as { code: string }).code}</Text>
				</If>
				<If when={s().state === "expired"}>
					<Text class="text-[13px] text-muted-foreground">{t("devices.pair.expired")}</Text>
				</If>
				<If when={s().state === "cancelled"}>
					<Text class="text-[13px] text-muted-foreground">{t("devices.pair.cancelled")}</Text>
				</If>
				<If when={s().state === "failed" || error()}>
					<Text class="text-[13px] text-destructive" testID="pair-error">{error() ?? hostText((s() as { error?: string }).error ?? "")}</Text>
				</If>
			</View>
		</FormSheet>
	);
}

// ---- an iPhone or iPad's Mac -----------------------------------------------------------------------------------

/** On iPhone and iPad: the Mac this device is paired to, whether it can be reached, and Unpair; or Connect to a Mac. */
function HubLinkGroup() {
	const status = signal<HubLinkStatus>({ paired: false, joining: null });
	/** The Mac couldn't be reached since it last was: stays while the dials go on, so what it shows doesn't come and go. */
	const lost = signal(false);
	const refresh = () =>
		void hubLink.status().then((next) => {
			status.set(next);
			if (next.reach === "unreachable") lost.set(true);
			else if (next.reach === "connected" || !next.paired) lost.set(false);
		});
	refresh();
	const id = setInterval(refresh, 2000);
	cleanup(() => clearInterval(id));
	const unpair = async () => {
		const name = status().hubName ?? t("settings.hub.theMac");
		const { action } = await AlertDialog.show({
			title: t("devices.link.unpairTitle", { mac: name }),
			description: t("devices.link.unpairDetail", { mac: name }),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "unpair", label: t("devices.unpair"), role: "destructive" },
			],
		});
		if (action !== "unpair") return;
		try {
			const { told } = await hubLink.unpair();
			refresh();
			if (told) toast({ title: t("devices.link.unpaired", { mac: name }) });
			else toast({ title: t("devices.link.unpaired", { mac: name }), description: t("devices.link.toldLater", { mac: name }) });
		} catch (e) {
			toastError(t("devices.link.unpairFailed"), errorText(e));
		}
	};
	const detail = () => {
		const s = status();
		if (s.reach === "connected") return t("devices.link.connected");
		if (s.reach === "connecting") return t("common.connecting");
		if (s.reach === "mismatch") return s.message ? hostText(s.message) : t("devices.link.mismatch");
		const reason = s.message ? hostText(s.message) : t("devices.link.unreachable");
		return s.lastSeen ? t("devices.link.lastSeen", { message: reason, ago: ago(s.lastSeen * 1000).toLowerCase() }) : reason;
	};
	return (
		<Group title="Mac" note={t("devices.link.note")}>
			<If
				when={status().paired}
				else={<Row first title={t("welcome.connectToMac")} detail={t("devices.link.connectDetail")} icon="monitor" chevron onPress={() => pairLink.set("")} testID="connect-mac" />}
			>
				<Row first title={status().hubName ?? "Mac"} detail={detail()} icon="monitor" iconTone={status().reach === "connected" ? "success" : status().reach === "connecting" ? "muted" : "destructive"} testID="hub-link" />
				<If when={lost()}>
					<Row title={t("devices.link.again")} detail={t("devices.link.connectDetail")} icon="link" chevron onPress={() => pairLink.set("")} testID="connect-again" />
				</If>
				<Row title={t("devices.link.unpairButton", { mac: status().hubName ?? t("settings.hub.theMac") })} destructive onPress={() => void unpair()} testID="hub-unpair" />
			</If>
		</Group>
	);
}

/** Connect to a Mac: scan, paste or open the Mac's pairing code, compare the six digits, and wait for Pair on the Mac. */
export function ConnectSheet() {
	const code = signal("");
	const status = signal<HubLinkStatus>({ paired: false, joining: null });
	const busy = signal(false);
	const error = signal<string | null>(null);
	/** A code is on its way to the Mac: before the first status says so, too. */
	const begun = signal(false);
	let poll: ReturnType<typeof setInterval> | undefined;
	const stop = () => {
		if (poll) clearInterval(poll);
		poll = undefined;
	};
	cleanup(stop);
	const close = () => {
		stop();
		hubLink.done();
		begun.set(false);
		code.set("");
		status.set({ paired: false, joining: null });
		error.set(null);
		pairLink.set(null);
	};
	const start = async (text: string) => {
		if (untracked(begun)) return;
		begun.set(true);
		busy.set(true);
		error.set(null);
		try {
			await hubLink.connect(text.trim());
			stop();
			poll = setInterval(async () => {
				const next = await hubLink.status();
				if (!poll) return;
				status.set(next);
				if (next.joining?.state === "paired") {
					stop();
					toast({ title: t("devices.join.done", { mac: next.joining.hubName }), description: t("devices.join.doneDetail") });
					close();
				} else if (next.joining?.state === "failed") stop();
			}, 1000);
		} catch (e) {
			begun.set(false);
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	// A pairing link that opened the app starts at once.
	effect(() => {
		const incoming = pairLink();
		if (incoming) {
			untracked(() => {
				code.set(incoming);
				void start(incoming);
			});
		}
	});
	const joining = () => status().joining;
	const started = () => begun() || joining() !== null;
	/** The Mac this device is paired with, whose pairing the new one takes the place of. */
	const paired = () => currentHubReach()?.hubName;
	const failed = () => (joining()?.state === "failed" ? hostText((joining() as { error: string }).error) : null);
	return (
		<FormSheet
			open={pairLink() !== null}
			onClose={close}
			title={t("welcome.connectToMac")}
			description={
				joining()?.state === "confirm"
					? t("devices.join.confirm")
					: started()
						? t("devices.join.connecting")
						: paired()
							? `${t("devices.join.detail")} ${t("devices.join.replaces", { mac: paired()! })}`
							: t("devices.join.detail")
			}
			commitLabel={failed() ? t("common.done") : started() ? t("common.cancel") : t("devices.join.connect")}
			commitOnly={started()}
			busy={busy()}
			disabled={!started() && !code().trim()}
			onCommit={() => (started() ? close() : void start(code()))}
			testID="connect-sheet"
			commitTestID="connect-commit"
		>
			<View class="gap-4">
				<If when={!started()}>
					<CodeScanner label={t("scanner.label")} onCode={(text) => void start(text)} onOther={() => error.set(t("scanner.other"))} testID="connect-scanner" />
					<Field label={t("devices.join.link")} value={code()} onChange={(v) => { code.set(v); error.set(null); }} placeholder="divergent://pair?…" autoCapitalize="none" autoComplete="off" testID="connect-code" />
				</If>
				<If when={joining()?.state === "confirm"}>
					<Text class="select-text self-center font-mono text-3xl tracking-widest text-foreground" testID="connect-digits">{(joining() as { code: string }).code}</Text>
				</If>
				<If when={error() || failed()}>
					<Text class="text-[13px] text-destructive" testID="connect-error">{error() ?? failed() ?? ""}</Text>
				</If>
			</View>
		</FormSheet>
	);
}

// ---- Make Setup Kit… -------------------------------------------------------------------------------------------

type Choice = { key: string; section: string; title: string; detail?: string; text?: string };
type Memory = { directions: string };
/** What a kit can hold beside the device's state: each bot's Directions, and the device's skills. */
type Held = { memories: Record<string, Memory>; skills: Skill[] };
const NOTHING: Held = { memories: {}, skills: [] };

/** The bot every new device starts with, so a kit has a place of its own for it; any other bot is one the kit brings. */
const isJarvis = (bot: { name: string }) => bot.name.toLowerCase() === "jarvis";

/** What this device can put in a kit, row by row, from its own setup. */
function choices({ memories, skills }: Held): Choice[] {
	const s = deviceState();
	if (s === null) return [];
	const out: Choice[] = [];
	if (s.primaryProvider) {
		const tiers = Object.entries(s.tiers).filter(([, ref]) => ref?.saved).map(([tier, ref]) => `${t(`tier.word.${tier as TierName}`)}: ${ref!.name}`);
		out.push({ key: "models", section: t("kits.section.models"), title: PROVIDERS[s.primaryProvider] ?? s.primaryProvider, detail: tiers.join(" · ") || t("kits.defaultModels") });
	}
	const jarvis = s.bots.find(isJarvis);
	if (jarvis?.persona) out.push({ key: "jarvis:persona", section: "Jarvis", title: t("settings.persona.title"), text: jarvis.persona });
	const directions = jarvis && memories[jarvis.id]?.directions.replace(/^# Directions\s*/, "").trim();
	if (directions) out.push({ key: "jarvis:directions", section: "Jarvis", title: t("settings.category.directions"), text: directions });
	for (const bot of s.bots.filter((b) => !isJarvis(b))) {
		out.push({ key: `bot:${bot.id}`, section: t("bots.title"), title: bot.name, detail: bot.description || undefined, text: bot.persona || undefined });
	}
	for (const skill of skills) out.push({ key: `skill:${skill.name}`, section: t("kits.section.skills"), title: skill.name, detail: skill.description || undefined, text: skill.body });
	for (const r of s.routines) {
		if (r.action.kind !== "run" || (r.trigger.kind !== "every" && r.trigger.kind !== "cron")) continue;
		out.push({ key: `routine:${r.id}`, section: t("kits.section.routines"), title: r.name, detail: t("kits.routineDetail", { bot: s.bots.find((b) => b.id === r.botId)?.name ?? "", schedule: say(r.schedule) }), text: r.action.instruction });
	}
	for (const [group, on] of Object.entries(s.toolGroups ?? {})) {
		if (on && group !== "weather") out.push({ key: `tool:${group}`, section: t("settings.group.tools"), title: group[0]!.toUpperCase() + group.slice(1) });
	}
	if (s.tasksProvider) out.push({ key: "tasks", section: t("kits.section.tasksProvider"), title: s.tasksProvider, detail: t("kits.withoutAccount") });
	if (s.homeArea) out.push({ key: "home", section: t("settings.home.title"), title: s.homeArea.name });
	for (const server of (s.mcp ?? []).filter((m) => m.kind === "http" && !m.builtin && m.url)) {
		out.push({ key: `mcp:${server.id}`, section: t("settings.category.mcp"), title: server.name, detail: t("kits.serverDetail", { url: server.url ?? "" }) });
	}
	return out;
}

/** The kit JSON for the checked rows. It never holds a key: Rust adds the keys typed for the kit when it seals it. */
function buildKit(name: string, picked: Set<string>, { memories, skills: held }: Held): Record<string, unknown> {
	const s = deviceState()!;
	const kit: Record<string, unknown> = { format: "divergent.setup-kit", version: 1 };
	if (name.trim()) kit.name = name.trim();
	const theirs = s.bots.find(isJarvis);
	const botName = (id: string) => (id === theirs?.id ? "Jarvis" : (s.bots.find((b) => b.id === id)?.name ?? ""));
	const includedBot = (id: string) => id === theirs?.id || picked.has(`bot:${id}`);
	if (picked.has("models") && s.primaryProvider) {
		const tiers = Object.fromEntries(Object.entries(s.tiers).filter(([, r]) => r?.saved).map(([tier, r]) => [tier, { provider: r!.provider, model: r!.modelId }]));
		kit.models = Object.keys(tiers).length ? { provider: s.primaryProvider, tiers } : { provider: s.primaryProvider };
	}
	const jarvis: Record<string, string> = {};
	if (picked.has("jarvis:persona")) jarvis.persona = theirs!.persona;
	if (picked.has("jarvis:directions")) jarvis.directions = memories[theirs!.id]!.directions.replace(/^# Directions\s*/, "").trim();
	if (Object.keys(jarvis).length) kit.jarvis = jarvis;
	const servers = (s.mcp ?? []).filter((m) => picked.has(`mcp:${m.id}`));
	const bots = s.bots
		.filter((b) => !isJarvis(b) && picked.has(`bot:${b.id}`))
		.map((b) => {
			const directions = memories[b.id]?.directions.replace(/^# Directions\s*/, "").trim();
			return { name: b.name, ...(b.description ? { description: b.description } : {}), ...(b.persona ? { persona: b.persona } : {}), ...(directions ? { directions } : {}) };
		});
	if (bots.length) kit.bots = bots;
	const skills = held.filter((k) => picked.has(`skill:${k.name}`)).map((k) => ({ name: k.name, ...(k.description ? { description: k.description } : {}), steps: k.body }));
	if (skills.length) kit.skills = skills;
	const routines = s.routines
		.filter((r) => picked.has(`routine:${r.id}`) && includedBot(r.botId) && r.action.kind === "run")
		.map((r) => ({
			bot: botName(r.botId),
			name: r.name,
			schedule: r.trigger.kind === "every" ? { kind: "every", every: r.trigger.every } : { kind: "cron", time: r.trigger.time, ...(r.trigger.days?.length ? { days: r.trigger.days } : {}) },
			time_zone: r.tz ?? "UTC",
			instruction: (r.action as { instruction: string }).instruction,
			delivery: r.delivery,
		}));
	if (routines.length) kit.routines = routines;
	const groups = Object.keys(s.toolGroups ?? {}).filter((g) => picked.has(`tool:${g}`));
	if (groups.length) {
		const policies = Object.fromEntries(groups.map((g) => [g, s.toolPolicies?.[g]]).filter(([, p]) => p === "ask" || p === "review"));
		kit.tools = Object.keys(policies).length ? { groups, write_policy: policies } : { groups };
	}
	if (picked.has("tasks") && s.tasksProvider) kit.tasks_provider = s.tasksProvider;
	if (picked.has("home") && s.homeArea) kit.home_area = s.homeArea;
	if (servers.length) kit.mcp_servers = servers.map((m) => ({ name: m.name, url: m.url }));
	return kit;
}

function MakeKitSheet(props: { open: boolean; onClose: () => void }) {
	const name = signal("");
	const days = signal<"1" | "3" | "7">("3");
	const picked = signal<Set<string>>(new Set());
	const drafted = signal<string[]>([]);
	const adding = signal<string | null>(null);
	const keyError = signal<string | null>(null);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const made = signal<CreatedKit | null>(null);
	let keyField: KeyFieldControl | undefined;
	const held = resource(
		() => (props.open ? (deviceState()?.bots.map((b) => b.id).join(",") ?? "") : ""),
		async (ids) => {
			const memories: Record<string, Memory> = {};
			for (const id of ids ? ids.split(",") : []) memories[id] = await requestFor<Memory>(id, "memory");
			return { memories, skills: ids ? await requestFor<Skill[]>(DEVICE, "skills") : [] } satisfies Held;
		},
	);
	const rows = () => choices(held() ?? NOTHING);
	const sections = () => [...new Set(rows().map((r) => r.section))];
	/** Providers the kit's models need: a key for each can be added. */
	const providers = () => {
		const s = deviceState();
		if (!s?.primaryProvider || !picked().has("models")) return [];
		return [...new Set([s.primaryProvider, ...Object.values(s.tiers).filter((r) => r?.saved).map((r) => r!.provider)])];
	};
	const toggle = (key: string, on: boolean) =>
		picked.update((set) => {
			const next = new Set(set);
			if (on) next.add(key);
			else next.delete(key);
			return next;
		});
	const close = () => {
		kits.forgetDraft();
		drafted.set([]);
		made.set(null);
		picked.set(new Set());
		error.set(null);
		props.onClose();
	};
	const create = async () => {
		if (made()) return close();
		busy.set(true);
		error.set(null);
		try {
			const result = await kits.create(buildKit(name(), picked(), held() ?? NOTHING), Number(days()));
			made.set(result);
			drafted.set([]);
			void Clipboard.writeText(result.link);
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	// The dialog's footer must stay in view on the desktops: the rows scroll within it.
	const maxHeight = () => (pointer ? Math.min(360, windowSize().height * 0.45) : Math.max(260, windowSize().height * 0.75));
	return (
		<FormSheet
			open={props.open}
			onClose={close}
			title={made() ? t("kits.readyTitle") : t("kits.makeTitle")}
			description={made() ? t("kits.readyDetail") : t("kits.makeDetail")}
			commitLabel={made() ? t("common.done") : t("kits.create")}
			commitOnly={made() !== null}
			busy={busy()}
			onCommit={() => void create()}
			testID="make-kit"
			commitTestID="kit-create"
		>
			<Scroll class="shrink" style={{ maxHeight: maxHeight() }} contentClass="gap-4" keyboardShouldPersistTaps="handled">
				<If
					when={made()}
					else={
						<View class="gap-4">
							<Field label={t("common.name")} value={name()} onChange={(v) => name.set(v)} placeholder={t("kits.namePlaceholder")} testID="kit-name" />
							<Each of={sections()}>
								{(section) => (
									<Group title={section()}>
										<Each of={rows().filter((r) => r.section === section())} key={(r) => r.key}>
											{(row, i) => (
												<View class={`gap-1 ${pointer ? "px-3 py-2" : "px-4 py-3"} ${i() === 0 ? "" : "border-t border-hairline"}`}>
													<Checkbox checked={picked().has(row().key)} label={row().title} onChange={(on) => toggle(row().key, on)} testID={`kit-pick-${row().key}`} />
													<If when={row().detail}>
														<Text class="text-xs text-muted-foreground">{row().detail!}</Text>
													</If>
													<If when={row().text}>
														<Text class="select-text text-[13px] leading-snug text-foreground">{row().text!}</Text>
													</If>
												</View>
											)}
										</Each>
									</Group>
								)}
							</Each>
							<If when={providers().length > 0}>
								<Group title={t("kits.keys")} note={t("kits.keysNote")}>
									<Each of={providers()}>
										{(provider, i) => (
											<View class={`gap-2 ${pointer ? "p-3" : "p-4"} ${i() === 0 ? "" : "border-t border-hairline"}`}>
												<If
													when={adding() === provider()}
													else={
														<Row
															first
															title={PROVIDERS[provider()] ?? provider()}
															detail={drafted().includes(provider()) ? t("kits.keyAdded") : t("kits.keyNone")}
															action={<Button label={drafted().includes(provider()) ? t("kits.keyReplace") : t("kits.keyAdd")} size="sm" onPress={() => { keyError.set(null); adding.set(provider()); }} testID={`kit-key-${provider()}`} />}
														/>
													}
												>
													<KeyField
														service={provider()}
														purpose="kit"
														label={t("kits.keyLabel", { provider: PROVIDERS[provider()] ?? provider() })}
														error={keyError()}
														autoFocus
														onSubmit={() => keyField?.save()}
														onSaved={() => {
															drafted.set(kits.drafted());
															adding.set(null);
														}}
														onFailed={(m) => keyError.set(m)}
														control={(c) => (keyField = c)}
														testID={`kit-key-field-${provider()}`}
													/>
													<View class="flex-row gap-2">
														<Button label={t("common.cancel")} size="sm" variant="secondary" onPress={() => adding.set(null)} />
														<Button label={t("kits.keyAddToKit")} size="sm" variant="primary" onPress={() => keyField?.save()} testID={`kit-key-add-${provider()}`} />
													</View>
												</If>
											</View>
										)}
									</Each>
								</Group>
							</If>
							<View class="gap-1.5">
								<Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>{t("kits.expires")}</Text>
								<Segmented label={t("kits.expires")} options={[{ value: "1", label: t("kits.days1") }, { value: "3", label: t("kits.days3") }, { value: "7", label: t("kits.days7") }]} value={days()} onChange={(v) => days.set(v)} />
							</View>
							<If when={error()}>
								<Text class="text-[13px] text-destructive" testID="kit-error">{error()!}</Text>
							</If>
						</View>
					}
				>
					<View class="items-center gap-4" testID="kit-made">
						<Image src={kits.qr(made()!.appLink)} accessibilityLabel={t("kits.qr")} class="size-56" />
						<Text class="select-text text-center font-mono text-xs text-muted-foreground" testID="kit-link">{made()!.link}</Text>
						<If when={made()!.pin}>
							<View class="items-center gap-1">
								<Text class="text-xs text-muted-foreground">{t("kits.pinNote")}</Text>
								<Text class="select-text font-mono text-3xl tracking-widest text-foreground" testID="kit-pin">{made()!.pin!}</Text>
							</View>
						</If>
						<Button label={t("kits.copyLink")} size="sm" onPress={() => void Clipboard.writeText(made()!.link).then(() => toast({ title: t("kits.linkCopied") }))} testID="kit-copy" />
					</View>
				</If>
			</Scroll>
		</FormSheet>
	);
}

// ---- Use a Setup Link ------------------------------------------------------------------------------------------

/** The sheet a setup link opens (from the welcome screen, Settings → Devices, or the link itself): paste, the PIN
 * when the kit holds a key, the preview card by card, and Set Up Divergent. */
export function SetupLinkSheet() {
	const step = signal<"link" | "pin" | "preview">("link");
	const link = signal("");
	const pin = signal("");
	const busy = signal(false);
	const error = signal<string | null>(null);
	const preview = signal<{ digest: string; plan: KitPlan } | null>(null);
	let applied = false;
	const reset = () => {
		step.set("link");
		link.set("");
		pin.set("");
		preview.set(null);
		error.set(null);
		applied = false;
	};
	const close = () => {
		if (!applied) kits.discard();
		reset();
		kitLink.set(null);
	};
	const run = async (work: () => Promise<void>) => {
		busy.set(true);
		error.set(null);
		try {
			await work();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const claim = () =>
		run(async () => {
			const { needsPin } = await kits.claim(link());
			if (needsPin) step.set("pin");
			else await open();
		});
	const open = async () => {
		preview.set(await kits.open(pin()));
		pin.set("");
		step.set("preview");
	};
	const apply = () =>
		run(async () => {
			const done = await kits.apply(preview()!.digest);
			applied = true;
			toast({ title: t("kits.applied"), description: say(done.waiting[0]) || undefined });
			close();
		});
	// A link that opened the app starts at once.
	effect(() => {
		const incoming = kitLink();
		if (incoming) {
			untracked(() => {
				reset();
				link.set(incoming);
				void claim();
			});
		}
	});
	// A wrong PIN clears the field for the next try.
	const openWithPin = () =>
		run(async () => {
			try {
				await open();
			} catch (e) {
				pin.set("");
				throw e;
			}
		});
	const commit = () => (step() === "link" ? void claim() : step() === "pin" ? void openWithPin() : void apply());
	// The dialog's footer must stay in view on the desktops: the rows scroll within it.
	const maxHeight = () => (pointer ? Math.min(360, windowSize().height * 0.45) : Math.max(260, windowSize().height * 0.75));
	return (
		<FormSheet
			open={kitLink() !== null}
			onClose={close}
			title={step() === "preview" ? (say(preview()?.plan.name) || t("kits.untitled")) : t("welcome.useSetupLink")}
			description={
				step() === "link"
					? t("kits.linkDetail")
					: step() === "pin"
						? t("kits.pinDetail")
						: preview()?.plan.fresh
							? t("kits.previewFresh")
							: t("kits.previewAdds")
			}
			commitLabel={step() === "link" ? t("common.continue") : step() === "pin" ? t("common.open") : t("kits.apply")}
			busy={busy()}
			disabled={step() === "link" ? !link().trim() : step() === "pin" ? pin().trim().length !== 6 : false}
			onCommit={commit}
			testID="setup-link"
			commitTestID="setup-link-commit"
		>
			<Scroll class="shrink" style={{ maxHeight: maxHeight() }} contentClass="gap-4" keyboardShouldPersistTaps="handled">
				<If when={step() === "link"}>
					<Field label={t("kits.link")} value={link()} onChange={(v) => { link.set(v); error.set(null); }} placeholder="https://relay.example.com/k/…" keyboardType="url" autoCapitalize="none" autoComplete="off" testID="setup-link-field" />
				</If>
				<If when={step() === "pin"}>
					<Field label={t("kits.pin")} value={pin()} onChange={(v) => { pin.set(v.replace(/\D/g, "").slice(0, 6)); error.set(null); }} placeholder="000000" autoComplete="off" testID="setup-link-pin" />
				</If>
				<If when={step() === "preview" && preview()}>
					<Each of={preview()?.plan.sections ?? []} key={(s) => s.id}>
						{(section) => (
							<Group title={say(section().title)}>
								<Each of={section().rows}>
									{(row, i) => (
										<View class={`gap-1 ${pointer ? "px-3 py-2" : "px-4 py-3"} ${i() === 0 ? "" : "border-t border-hairline"}`}>
											<View class="flex-row items-center gap-2">
												<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-base"} ${row().state === "skipped" ? "text-muted-foreground" : "text-foreground"}`}>{say(row().label)}</Text>
												<Badge label={t(`kits.state.${row().state}`)} tone={row().state === "skipped" ? "neutral" : "primary"} />
											</View>
											<If when={row().detail || row().reason}>
												<Text class="text-xs text-muted-foreground">{[say(row().detail), say(row().reason)].filter(Boolean).join(" · ")}</Text>
											</If>
											<If when={row().text}>
												<Text class="select-text text-[13px] leading-snug text-foreground">{say(row().text)}</Text>
											</If>
										</View>
									)}
								</Each>
							</Group>
						)}
					</Each>
					<If when={currentDevice()?.kind === "mac" && preview()?.plan.fresh}>
						<Text class="text-xs text-muted-foreground">{t("kits.vaultStays", { folder: currentDevice()?.vaultDir ?? t("kits.documents") })}</Text>
					</If>
				</If>
				<If when={error()}>
					<Text class="text-[13px] text-destructive" testID="setup-link-error">{error()!}</Text>
				</If>
			</Scroll>
		</FormSheet>
	);
}
