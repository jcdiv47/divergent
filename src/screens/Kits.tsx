// Settings → Devices and setup kits (docs/architecture/devices.md "The relay", "Pairing", setup-kits.md): the relay's
// address and token, on the Mac its paired devices and Pair a Device, Make Setup Kit…, the kits this device made, and
// Use a Setup Link with its preview. No key passes through here:
// a key typed for a kit goes from the secure field into Rust, and a kit's keys reach the UI only as provider names.

import { AlertDialog } from "nsh/base";
import { cleanup, Clipboard, effect, Image, resource, Scroll, signal, Text, untracked, View, windowSize } from "nsh";
import { appState, currentDevice, DEFAULT_BOT, type CreatedKit, devices, type DevicesStatus, hubLink, type HubLinkStatus, type KitPlan, kitLink, kits, type MadeKit, pairLink, type PairState, requestFor } from "../agent";
import { Page } from "../components/Page";
import { ago } from "../format";
import { Badge, Button, Checkbox, Field, FormSheet, Group, KeyField, type KeyFieldControl, pointer, Row, Segmented, toast, toastError } from "../ui";

const PROVIDERS: Record<string, string> = { openai: "OpenAI", anthropic: "Anthropic", openrouter: "OpenRouter", deepseek: "DeepSeek", brave: "Brave Search", amap: "Amap" };
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const until = (at: number) => new Date(at * 1000).toLocaleDateString(undefined, { month: "short", day: "numeric" });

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
			toast({ title: relay().address ? "Relay saved" : "Relay removed" });
		} catch (e) {
			error.set(message(e));
		} finally {
			saving.set(false);
		}
	};
	const revoke = async (kit: MadeKit) => {
		const { action } = await AlertDialog.show({
			title: `Revoke "${kit.name}"?`,
			description: kit.state === "claimed" ? "It was already used. Revoking removes it from the list; revoke any key it held at its provider." : "The link stops working at once.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "revoke", label: "Revoke", role: "destructive" },
			],
		});
		if (action !== "revoke") return;
		try {
			await kits.revoke(kit.id);
			version.update((v) => v + 1);
		} catch (e) {
			toastError("The kit wasn't revoked", message(e));
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title="Devices" grouped testID="devices-page">
			<Group title="Relay" note="A relay you run holds setup links until they're used, and later connects your devices. It only ever holds encrypted data. Copy its token with `divergent-relay token`.">
				<View class={`gap-3 ${pad}`}>
					<Field label="Address" value={address()} onChange={(v) => { address.set(v); error.set(null); }} placeholder="relay.example.com" keyboardType="url" autoCapitalize="none" error={error()} testID="relay-address" />
					<Button label={address().trim() ? "Save Address" : "Remove Relay"} size="sm" loading={saving()} disabled={address().trim() === (relay().address ?? "")} onPress={() => void saveAddress()} class="self-start" testID="relay-save" />
					<If when={relay().address}>
						<KeyField
							service="relay"
							purpose="relay"
							label="Relay token"
							placeholder={relay().token ? "Saved · paste a new one to replace it" : "Paste the relay's token"}
							error={tokenError()}
							help="It stays in this device's Keychain."
							onSubmit={() => token?.save()}
							onFilledChange={() => tokenError.set(null)}
							onSaved={() => {
								relay.set(kits.relay());
								toast({ title: "Relay token saved" });
							}}
							onFailed={(m) => tokenError.set(m)}
							control={(c) => (token = c)}
							testID="relay-token"
						/>
						<Button label="Save Token" size="sm" onPress={() => token?.save()} class="self-start" testID="relay-token-save" />
					</If>
				</View>
			</Group>
			<If when={currentDevice()?.kind === "mac"} else={<HubLinkGroup />}>
				<HubDevices />
			</If>
			<Group title="Setup Kits" note="A setup kit prefills a new assistant: models, Jarvis, bots, skills and routines, and keys you type for it. Send it as a link; whoever opens it first can use it, once.">
				<Row first title="Make Setup Kit…" icon="package" chevron onPress={() => making.set(true)} testID="kit-make" />
				<Row title="Use a Setup Link" icon="link" chevron onPress={() => kitLink.set("")} testID="kit-use" />
				<Each of={made() ?? []} key={(k) => k.id}>
					{(kit) => (
						<Row
							title={kit().name}
							detail={kit().state === "claimed" ? `Used ${kit().claimedAt ? ago(kit().claimedAt! * 1000).toLowerCase() : ""}` : kit().state === "unknown" ? "The relay can't be reached" : `Waiting · expires ${until(kit().expiresAt)}`}
							icon={kit().state === "claimed" ? "circle-check" : "clock"}
							action={<Button label="Revoke…" size="sm" variant="secondary" onPress={() => void revoke(kit())} testID={`kit-revoke-${kit().id}`} />}
						/>
					)}
				</Each>
			</Group>
			<MakeKitSheet open={making()} onClose={() => { making.set(false); version.update((v) => v + 1); }} />
		</Page>
	);
}

// ---- the Mac hub's devices ------------------------------------------------------------------------------------

const PLATFORMS: Record<string, string> = { ios: "iPhone or iPad", android: "Android" };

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
			title: `Unpair "${device.name}"?`,
			description: "It can't open this Mac's bots or answer its approvals any more. Pair it again to bring it back.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "unpair", label: "Unpair", role: "destructive" },
			],
		});
		if (action !== "unpair") return;
		try {
			await devices.unpair(device.id);
			refresh();
			toast({ title: `${device.name} unpaired` });
		} catch (e) {
			toastError("The device wasn't unpaired", message(e));
		}
	};
	const tunnelDetail = () => {
		const s = status();
		if (s.tunnel === "running") return "Your iPhone, iPad or Android device can open this Mac's bots from anywhere.";
		if (s.tunnel === "starting") return "Connecting to your relay…";
		if (s.tunnel === "error") return s.error ?? "The relay can't be reached.";
		if (s.tunnel === "unavailable") return "This build of Divergent has no tunnel.";
		return "Add your relay above to pair devices.";
	};
	return (
		<Group title="Paired Devices" note="A paired device opens this Mac's bots through an encrypted tunnel and keeps nothing it shows. Its Allow is signed by a key only its Face ID, Touch ID or passcode unlocks.">
			<Row first title={status().tunnel === "running" ? "Ready to pair" : status().tunnel === "error" ? "Can't connect devices" : "Not connecting devices"} detail={tunnelDetail()} icon={status().tunnel === "running" ? "circle-check" : status().tunnel === "error" ? "triangle-alert" : "circle-dot"} iconTone={status().tunnel === "error" ? "destructive" : status().tunnel === "running" ? "success" : "muted"} testID="hub-state" />
			<Each of={status().paired} key={(d) => d.id}>
				{(device) => (
					<Row
						title={device().name}
						detail={`${PLATFORMS[device().platform] ?? device().platform} · ${device().connected ? "Connected now" : "Not connected"}`}
						icon="smartphone"
						action={<Button label="Unpair…" size="sm" variant="secondary" onPress={() => void unpair(device())} testID={`unpair-${device().id}`} />}
					/>
				)}
			</Each>
			<Row title="Pair a Device…" icon="plus" chevron onPress={() => status().tunnel === "running" && pairing.set(true)} testID="pair-device" />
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
							toast({ title: `${next.name} is paired` });
							close();
						} else if (next.state === "cancelled" || next.state === "expired" || next.state === "failed") stop();
					}, 1000);
				} catch (e) {
					error.set(message(e));
				}
			})();
		});
	});
	const accept = async () => {
		busy.set(true);
		try {
			await devices.pairAccept();
		} catch (e) {
			error.set(message(e));
		} finally {
			busy.set(false);
		}
	};
	const s = () => state();
	const confirming = () => s().state === "confirm";
	const finished = () => ["cancelled", "expired", "failed"].includes(s().state) || (error() !== null && code() === null);
	return (
		<FormSheet
			open={props.open}
			onClose={close}
			title={confirming() ? "Pair This Device?" : "Pair a Device"}
			description={
				confirming()
					? "Check that the other device shows the same six digits."
					: "On your iPhone, iPad or Android device, choose Connect to a Mac and scan this code, or open the link. It works once, for ten minutes."
			}
			commitLabel={confirming() ? `Pair "${(s() as { name: string }).name}"` : finished() ? "Done" : "Cancel"}
			commitOnly={!confirming()}
			busy={busy()}
			onCommit={() => (confirming() ? void accept() : close())}
			testID="pair-sheet"
			commitTestID="pair-commit"
		>
			<View class="items-center gap-4">
				<If when={code() && s().state === "waiting"}>
					<Image src={code()!.qr} accessibilityLabel="The pairing code as a QR code" class="size-56" />
					<Button label="Copy Link" size="sm" onPress={() => void Clipboard.writeText(code()!.link).then(() => toast({ title: "Pairing link copied" }))} testID="pair-copy" />
					<Text class="text-xs text-muted-foreground">Waiting for the device…</Text>
				</If>
				<If when={confirming()}>
					<Text class="text-[15px] text-foreground">{`${(s() as { name: string }).name} · ${PLATFORMS[(s() as { platform: string }).platform] ?? ""}`}</Text>
					<Text class="select-text font-mono text-3xl tracking-widest text-foreground" testID="pair-code">{(s() as { code: string }).code}</Text>
				</If>
				<If when={s().state === "expired"}>
					<Text class="text-[13px] text-muted-foreground">The code expired. Start again to pair.</Text>
				</If>
				<If when={s().state === "cancelled"}>
					<Text class="text-[13px] text-muted-foreground">Pairing was cancelled.</Text>
				</If>
				<If when={s().state === "failed" || error()}>
					<Text class="text-[13px] text-destructive" testID="pair-error">{error() ?? (s() as { error?: string }).error ?? ""}</Text>
				</If>
			</View>
		</FormSheet>
	);
}

// ---- an iPhone or iPad's Mac -----------------------------------------------------------------------------------

/** On iPhone and iPad: the Mac this device is paired to, whether it can be reached, and Unpair; or Connect to a Mac. */
function HubLinkGroup() {
	const status = signal<HubLinkStatus>({ paired: false, joining: null });
	const refresh = () => void hubLink.status().then((next) => status.set(next));
	refresh();
	const id = setInterval(refresh, 2000);
	cleanup(() => clearInterval(id));
	const unpair = async () => {
		const name = status().hubName ?? "the Mac";
		const { action } = await AlertDialog.show({
			title: `Unpair from ${name}?`,
			description: `This device stops opening ${name}'s bots, and ${name} is told if it can be reached.`,
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "unpair", label: "Unpair", role: "destructive" },
			],
		});
		if (action !== "unpair") return;
		try {
			const { told } = await hubLink.unpair();
			refresh();
			if (told) toast({ title: `Unpaired from ${name}` });
			else toast({ title: `Unpaired from ${name}`, description: `${name} couldn't be told: unpair this device in its Settings → Devices too.` });
		} catch (e) {
			toastError("This device wasn't unpaired", message(e));
		}
	};
	const detail = () => {
		const s = status();
		if (s.reach === "connected") return "Connected: its bots are in the bot menu.";
		if (s.reach === "connecting") return "Connecting…";
		if (s.reach === "mismatch") return s.message ?? "Update Divergent so both run the same version.";
		const seen = s.lastSeen ? ` Last seen ${ago(s.lastSeen * 1000).toLowerCase()}.` : "";
		return `${s.message ?? "Can't be reached."}${seen}`;
	};
	return (
		<Group title="Mac" note="A Mac you pair this device with keeps its bots and runs them; this device opens them through an encrypted tunnel and keeps nothing it shows.">
			<If
				when={status().paired}
				else={<Row first title="Connect to a Mac" detail="Scan the code from Settings → Devices → Pair a Device on the Mac." icon="monitor" chevron onPress={() => pairLink.set("")} testID="connect-mac" />}
			>
				<Row first title={status().hubName ?? "Mac"} detail={detail()} icon="monitor" iconTone={status().reach === "connected" ? "success" : status().reach === "connecting" ? "muted" : "destructive"} testID="hub-link" />
				<Row title={`Unpair from ${status().hubName ?? "the Mac"}…`} destructive onPress={() => void unpair()} testID="hub-unpair" />
			</If>
		</Group>
	);
}

/** Connect to a Mac: paste or open the Mac's pairing code, compare the six digits, and wait for Pair on the Mac. */
export function ConnectSheet() {
	const code = signal("");
	const status = signal<HubLinkStatus>({ paired: false, joining: null });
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
		hubLink.done();
		code.set("");
		status.set({ paired: false, joining: null });
		error.set(null);
		pairLink.set(null);
	};
	const start = async (text: string) => {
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
					toast({ title: `Paired with ${next.joining.hubName}`, description: "Its bots are in the bot menu." });
					close();
				} else if (next.joining?.state === "failed") stop();
			}, 1000);
		} catch (e) {
			error.set(message(e));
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
	const started = () => joining() !== null;
	const failed = () => (joining()?.state === "failed" ? (joining() as { error: string }).error : null);
	return (
		<FormSheet
			open={pairLink() !== null}
			onClose={close}
			title="Connect to a Mac"
			description={
				joining()?.state === "confirm"
					? "Check that the Mac shows the same six digits, then choose Pair on the Mac."
					: started()
						? "Connecting to the Mac…"
						: "On the Mac, open Settings → Devices → Pair a Device, then scan its code with the camera or paste its link here."
			}
			commitLabel={failed() ? "Done" : started() ? "Cancel" : "Connect"}
			commitOnly={started()}
			busy={busy()}
			disabled={!started() && !code().trim()}
			onCommit={() => (started() ? close() : void start(code()))}
			testID="connect-sheet"
			commitTestID="connect-commit"
		>
			<View class="gap-4">
				<If when={!started()}>
					<Field label="Pairing link" value={code()} onChange={(v) => { code.set(v); error.set(null); }} placeholder="divergent://pair?…" autoCapitalize="none" autoComplete="off" testID="connect-code" />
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
type Memory = { directions: string; skills: { name: string; description: string; body: string }[] };

/** What this device can put in a kit, row by row, from its own setup. */
function choices(memories: Record<string, Memory>): Choice[] {
	const s = appState();
	if (s === null) return [];
	const out: Choice[] = [];
	if (s.primaryProvider) {
		const tiers = Object.entries(s.tiers).filter(([, ref]) => ref?.saved).map(([tier, ref]) => `${tier}: ${ref!.name}`);
		out.push({ key: "models", section: "Models", title: PROVIDERS[s.primaryProvider] ?? s.primaryProvider, detail: tiers.join(" · ") || "The provider's default models" });
	}
	const jarvis = s.bots.find((b) => b.id === DEFAULT_BOT);
	if (jarvis?.persona) out.push({ key: "jarvis:persona", section: "Jarvis", title: "Persona", text: jarvis.persona });
	const directions = memories[DEFAULT_BOT]?.directions.replace(/^# Directions\s*/, "").trim();
	if (directions) out.push({ key: "jarvis:directions", section: "Jarvis", title: "Directions", text: directions });
	for (const bot of s.bots.filter((b) => b.id !== DEFAULT_BOT)) {
		out.push({ key: `bot:${bot.id}`, section: "Bots", title: bot.name, detail: bot.description || undefined, text: bot.persona || undefined });
	}
	for (const bot of s.bots) {
		for (const skill of memories[bot.id]?.skills ?? []) {
			out.push({ key: `skill:${bot.id}:${skill.name}`, section: "Skills", title: skill.name, detail: `${bot.name}${skill.description ? ` · ${skill.description}` : ""}`, text: skill.body });
		}
	}
	for (const r of s.routines) {
		if (r.action.kind !== "run" || (r.trigger.kind !== "every" && r.trigger.kind !== "cron")) continue;
		out.push({ key: `routine:${r.id}`, section: "Routines", title: r.name, detail: `${s.bots.find((b) => b.id === r.botId)?.name ?? ""} · ${r.schedule} · arrives paused`, text: r.action.instruction });
	}
	for (const [group, on] of Object.entries(s.toolGroups ?? {})) {
		if (on && group !== "weather") out.push({ key: `tool:${group}`, section: "Tools", title: group[0]!.toUpperCase() + group.slice(1) });
	}
	if (s.tasksProvider) out.push({ key: "tasks", section: "Tasks Provider", title: s.tasksProvider, detail: "Without your account" });
	if (s.homeArea) out.push({ key: "home", section: "Home Area", title: s.homeArea.name });
	for (const server of (s.mcp ?? []).filter((m) => m.kind === "http" && !m.builtin && m.url)) {
		out.push({ key: `mcp:${server.id}`, section: "MCP Servers", title: server.name, detail: `${server.url} · arrives off, without its token` });
	}
	return out;
}

/** The kit JSON for the checked rows. It never holds a key: Rust adds the keys typed for the kit when it seals it. */
function buildKit(name: string, picked: Set<string>, memories: Record<string, Memory>): Record<string, unknown> {
	const s = appState()!;
	const kit: Record<string, unknown> = { format: "divergent.setup-kit", version: 1 };
	if (name.trim()) kit.name = name.trim();
	const botName = (id: string) => (id === DEFAULT_BOT ? "Jarvis" : (s.bots.find((b) => b.id === id)?.name ?? ""));
	const includedBot = (id: string) => id === DEFAULT_BOT || picked.has(`bot:${id}`);
	if (picked.has("models") && s.primaryProvider) {
		const tiers = Object.fromEntries(Object.entries(s.tiers).filter(([, r]) => r?.saved).map(([tier, r]) => [tier, { provider: r!.provider, model: r!.modelId }]));
		kit.models = Object.keys(tiers).length ? { provider: s.primaryProvider, tiers } : { provider: s.primaryProvider };
	}
	const jarvis: Record<string, string> = {};
	if (picked.has("jarvis:persona")) jarvis.persona = s.bots.find((b) => b.id === DEFAULT_BOT)!.persona;
	if (picked.has("jarvis:directions")) jarvis.directions = memories[DEFAULT_BOT]!.directions.replace(/^# Directions\s*/, "").trim();
	if (Object.keys(jarvis).length) kit.jarvis = jarvis;
	const servers = (s.mcp ?? []).filter((m) => picked.has(`mcp:${m.id}`));
	const bots = s.bots
		.filter((b) => b.id !== DEFAULT_BOT && picked.has(`bot:${b.id}`))
		.map((b) => {
			const directions = memories[b.id]?.directions.replace(/^# Directions\s*/, "").trim();
			const tools = [...(b.access.web ? ["web"] : []), ...servers.filter((m) => b.access[`mcp:${m.id}`]).map((m) => `mcp:${m.name}`)];
			return { name: b.name, ...(b.description ? { description: b.description } : {}), ...(b.persona ? { persona: b.persona } : {}), ...(directions ? { directions } : {}), ...(tools.length ? { tools } : {}) };
		});
	if (bots.length) kit.bots = bots;
	const skills = s.bots.flatMap((b) =>
		(memories[b.id]?.skills ?? [])
			.filter((k) => includedBot(b.id) && picked.has(`skill:${b.id}:${k.name}`))
			.map((k) => ({ bot: botName(b.id), name: k.name, ...(k.description ? { description: k.description } : {}), steps: k.body })),
	);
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
	const memories = resource(
		() => (props.open ? (appState()?.bots.map((b) => b.id).join(",") ?? "") : ""),
		async (ids) => {
			const out: Record<string, Memory> = {};
			for (const id of ids ? ids.split(",") : []) out[id] = await requestFor<Memory>(id, "memory");
			return out;
		},
	);
	const rows = () => choices(memories() ?? {});
	const sections = () => [...new Set(rows().map((r) => r.section))];
	/** Providers the kit's models need: a key for each can be added. */
	const providers = () => {
		const s = appState();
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
			const result = await kits.create(buildKit(name(), picked(), memories() ?? {}), Number(days()));
			made.set(result);
			drafted.set([]);
			void Clipboard.writeText(result.link);
		} catch (e) {
			error.set(message(e));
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
			title={made() ? "Setup Link Ready" : "Make Setup Kit"}
			description={made() ? "The link is copied. Send it, and tell the PIN separately." : "Check what the kit holds. Whoever opens the link sees all of it before anything is set up."}
			commitLabel={made() ? "Done" : "Create Link"}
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
							<Field label="Name" value={name()} onChange={(v) => name.set(v)} placeholder="Family setup" testID="kit-name" />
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
								<Group title="Keys" note="Make a separate key for each person, with a spending cap (an OpenRouter key with a credit limit), so you can revoke it alone. Your own stored keys are never put in a kit. A kit with a key gets a PIN.">
									<Each of={providers()}>
										{(provider, i) => (
											<View class={`gap-2 ${pointer ? "p-3" : "p-4"} ${i() === 0 ? "" : "border-t border-hairline"}`}>
												<If
													when={adding() === provider()}
													else={
														<Row
															first
															title={PROVIDERS[provider()] ?? provider()}
															detail={drafted().includes(provider()) ? "A key is added for this kit" : "No key: they add their own"}
															action={<Button label={drafted().includes(provider()) ? "Replace…" : "Add Key for This Kit…"} size="sm" onPress={() => { keyError.set(null); adding.set(provider()); }} testID={`kit-key-${provider()}`} />}
														/>
													}
												>
													<KeyField
														service={provider()}
														purpose="kit"
														label={`${PROVIDERS[provider()] ?? provider()} key for this kit`}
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
														<Button label="Cancel" size="sm" variant="secondary" onPress={() => adding.set(null)} />
														<Button label="Add to Kit" size="sm" variant="primary" onPress={() => keyField?.save()} testID={`kit-key-add-${provider()}`} />
													</View>
												</If>
											</View>
										)}
									</Each>
								</Group>
							</If>
							<View class="gap-1.5">
								<Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>Expires</Text>
								<Segmented label="Expires" options={[{ value: "1", label: "1 Day" }, { value: "3", label: "3 Days" }, { value: "7", label: "7 Days" }]} value={days()} onChange={(v) => days.set(v)} />
							</View>
							<If when={error()}>
								<Text class="text-[13px] text-destructive" testID="kit-error">{error()!}</Text>
							</If>
						</View>
					}
				>
					<View class="items-center gap-4" testID="kit-made">
						<Image src={kits.qr(made()!.appLink)} accessibilityLabel="The setup link as a QR code" class="size-56" />
						<Text class="select-text text-center font-mono text-xs text-muted-foreground" testID="kit-link">{made()!.link}</Text>
						<If when={made()!.pin}>
							<View class="items-center gap-1">
								<Text class="text-xs text-muted-foreground">PIN, shown only now. Tell it apart from the link.</Text>
								<Text class="select-text font-mono text-3xl tracking-widest text-foreground" testID="kit-pin">{made()!.pin!}</Text>
							</View>
						</If>
						<Button label="Copy Link" size="sm" onPress={() => void Clipboard.writeText(made()!.link).then(() => toast({ title: "Link copied" }))} testID="kit-copy" />
					</View>
				</If>
			</Scroll>
		</FormSheet>
	);
}

// ---- Use a Setup Link ------------------------------------------------------------------------------------------

const STATE_LABELS: Record<string, string> = { set: "Set", added: "Added", paused: "Paused", off: "Off", included: "Included", skipped: "Skipped" };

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
			error.set(message(e));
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
			toast({ title: "Divergent is set up", description: done.waiting[0] });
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
			title={step() === "preview" ? (preview()?.plan.name ?? "Setup kit") : "Use a Setup Link"}
			description={
				step() === "link"
					? "Paste the link you were sent. It works once."
					: step() === "pin"
						? "This kit holds a key, so it needs the six-digit PIN that came with the link."
						: preview()?.plan.fresh
							? "Everything this kit sets up. Nothing changes until you choose Set Up Divergent."
							: "This device is already set up, so the kit only adds what it can. Nothing changes until you choose Set Up Divergent."
			}
			commitLabel={step() === "link" ? "Continue" : step() === "pin" ? "Open" : "Set Up Divergent"}
			busy={busy()}
			disabled={step() === "link" ? !link().trim() : step() === "pin" ? pin().trim().length !== 6 : false}
			onCommit={commit}
			testID="setup-link"
			commitTestID="setup-link-commit"
		>
			<Scroll class="shrink" style={{ maxHeight: maxHeight() }} contentClass="gap-4" keyboardShouldPersistTaps="handled">
				<If when={step() === "link"}>
					<Field label="Setup link" value={link()} onChange={(v) => { link.set(v); error.set(null); }} placeholder="https://relay.example.com/k/…" keyboardType="url" autoCapitalize="none" autoComplete="off" testID="setup-link-field" />
				</If>
				<If when={step() === "pin"}>
					<Field label="PIN" value={pin()} onChange={(v) => { pin.set(v.replace(/\D/g, "").slice(0, 6)); error.set(null); }} placeholder="000000" autoComplete="off" testID="setup-link-pin" />
				</If>
				<If when={step() === "preview" && preview()}>
					<Each of={preview()?.plan.sections ?? []} key={(s) => s.id}>
						{(section) => (
							<Group title={section().title}>
								<Each of={section().rows}>
									{(row, i) => (
										<View class={`gap-1 ${pointer ? "px-3 py-2" : "px-4 py-3"} ${i() === 0 ? "" : "border-t border-hairline"}`}>
											<View class="flex-row items-center gap-2">
												<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-base"} ${row().state === "skipped" ? "text-muted-foreground" : "text-foreground"}`}>{row().label}</Text>
												<Badge label={STATE_LABELS[row().state] ?? row().state} tone={row().state === "skipped" ? "neutral" : "primary"} />
											</View>
											<If when={row().detail || row().reason}>
												<Text class="text-xs text-muted-foreground">{[row().detail, row().reason].filter(Boolean).join(" · ")}</Text>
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
					<If when={currentDevice()?.kind === "mac" && preview()?.plan.fresh}>
						<Text class="text-xs text-muted-foreground">{`Your vault stays in ${currentDevice()?.vaultDir ?? "Documents"}.`}</Text>
					</If>
				</If>
				<If when={error()}>
					<Text class="text-[13px] text-destructive" testID="setup-link-error">{error()!}</Text>
				</If>
			</Scroll>
		</FormSheet>
	);
}
