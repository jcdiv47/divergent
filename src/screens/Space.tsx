// A device's space on a server (docs/architecture/devices.md, docs/DESIGN.md "Joining", "Devices"): joining with a code or
// the recovery code, Save Your Recovery Code, adding and removing devices, locking and leaving. The native side holds the
// keys and does the work; this shows `spaceStatus()`, which it sends whenever something changes.

import { AlertDialog } from "nsh/base";
import { currentWindow, FileDialog, isAvailable as desktopAvailable, Window } from "nsh/desktop";
import { cleanup, Clipboard, effect, Image, platform, resource, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { space, type SpaceDevice, spaceLink, spaceStatus } from "../agent";
import { Page } from "../components/Page";
import { errorText, hostText } from "../errors";
import { ago, bytes } from "../format";
import { Button, toast } from "nsh-ui";
import { CodeScanner, FormSheet, Group, pointer, Row, TextField, toastError } from "../ui";

/** Add a Device…: the window its sheet is open in, which is the one it was asked for in (on the Mac, Settings is a window
 * of its own, and a sheet in the main one would open behind it). */
const adding = signal<string | null>(null);
/** Save Your Recovery Code: the code while the sheet is open, and the window it is open in. */
const saving = signal<{ code: string; window: string } | null>(null);

/** The id of the window the calling component is in, for the sheets it opens. Only while rendering. */
export const sheetWindow = () => (desktopAvailable ? currentWindow().id : "main");

const platformName = (id: string) => (id === "ios" ? t("space.platform.ios") : id === "macos" ? "Mac" : id === "android" ? "Android" : id);
const deviceIcon = (id: string) => (id === "macos" ? "monitor" : "smartphone") as "monitor" | "smartphone";

/** Runs what a button starts, and says when it failed. */
async function attempt(title: string, work: () => Promise<void>) {
	try {
		await work();
	} catch (e) {
		toastError(title, errorText(e));
	}
}

async function ask(title: string, description: string, label: string) {
	const { action } = await AlertDialog.show({
		title,
		description,
		actions: [
			{ id: "cancel", label: t("common.cancel"), role: "cancel" },
			{ id: "go", label, role: "destructive" },
		],
	});
	return action === "go";
}

export const showCode = (window: string) =>
	attempt(t("space.save.failed"), async () => {
		const code = await space.recovery();
		// A window closed in the meantime must not show the code when it is opened again.
		if (code && (!desktopAvailable || Window.get(window))) saving.set({ code, window });
	});

// ---- Settings → Devices, where the space's own groups are all there is ---------------------------------------------------------------------------------------

export function DevicesPage() {
	return (
		<Page title={t("settings.category.devices")} grouped testID="devices-page">
			<SpaceGroups />
		</Page>
	);
}

function SpaceGroups() {
	const window = sheetWindow();
	const state = () => spaceStatus();
	const detail = () => {
		const s = state();
		if (s.reach === "connected") return t("space.connected");
		if (s.reach === "connecting") return t("common.connecting");
		if (s.reach === "unlocking") return t("space.unlocking");
		if (s.reach === "locked") return t("space.reach.locked.title");
		if (s.reach === "replaced" || s.reach === "tampered" || s.reach === "app-old" || s.reach === "server-old") return t(`space.reach.${s.reach}.detail`);
		if (s.reach === "no-key") return [t("space.reach.no-key.detail"), s.problem && hostText(s.problem)].filter(Boolean).join(" ");
		const why = t("host.space.away");
		return s.lastSeen ? t("space.lastSeen", { message: why, ago: ago(s.lastSeen * 1000).toLowerCase() }) : why;
	};
	const there = () => state().reach === "connected";
	const known = () => there() || state().reach === "locked";
	const remove = async (device: SpaceDevice) => {
		if (!(await ask(t("space.remove.title", { name: device.name }), t("space.remove.detail"), t("common.remove")))) return;
		await attempt(t("space.remove.failed"), async () => {
			if (!(await space.remove(device.id))) return;
			toast(t("space.remove.done", { name: device.name }), { description: t("space.remove.newCode") });
		});
	};
	const newCode = async () => {
		if (!(await ask(t("space.newCode.title"), t("space.newCode.detail"), t("space.newCode.commit")))) return;
		await attempt(t("space.save.failed"), async () => {
			if (await space.newRecovery()) await showCode(window);
		});
	};
	const cleared = signal(0);
	const copySize = resource(cleared, () => space.copySize().catch(() => 0));
	const clearCopy = async () => {
		if (!(await ask(t("space.copy.clearTitle"), t("space.copy.clearDetail"), t("space.copy.commit")))) return;
		await attempt(t("space.copy.clearFailed"), async () => {
			await space.clearCopy();
			cleared.update((n) => n + 1);
		});
	};
	const leave = async () => {
		if (!(await ask(t("space.leave.title"), there() ? t("space.leave.detail") : t("space.leave.awayDetail"), t("space.leave.commit")))) return;
		await attempt(t("space.leave.failed"), async () => {
			if (await space.leave()) toast(t("space.leave.done"));
		});
	};
	return (
		<>
			<Group title={t("space.title")}>
				<Row
					first
					title={t("space.name")}
					detail={detail()}
					icon={state().reach === "locked" ? "lock" : "server"}
					iconTone={there() ? "success" : ["connecting", "unlocking", "locked"].includes(state().reach ?? "") ? "muted" : "destructive"}
					action={<If when={state().reach === "locked" || state().reach === "no-key"}><Button variant="secondary" size="sm" onPress={() => void space.unlock()} testID="space-unlock">{t("space.unlock")}</Button></If>}
					testID="space-state"
				/>
				<If when={state().unsaved}>
					<Row title={t("space.save.title")} detail={t("space.save.row")} icon="triangle-alert" iconTone="warning" chevron onPress={() => void showCode(window)} testID="space-save-code" />
				</If>
			</Group>
			<Group title={t("space.devices")} note={t("space.devicesNote")}>
				<Each of={state().devices} key={(d) => d.id}>
					{(device, i) => (
						<Row
							first={i() === 0}
							title={device().name}
							detail={device().own ? `${platformName(device().platform)} · ${t("space.thisDevice")}` : platformName(device().platform)}
							icon={deviceIcon(device().platform)}
							action={<If when={!device().own && known()}><Button variant="secondary" size="sm" onPress={() => void remove(device())} testID={`space-remove-${device().id}`}>{t("space.remove.button")}</Button></If>}
							testID={`space-device-${device().id}`}
						/>
					)}
				</Each>
				<If when={known()}>
					<Row title={t("space.add.button")} icon="plus" iconTone="primary" onPress={() => adding.set(window)} testID="space-add" />
				</If>
			</Group>
			<Group title={t("space.copy.title")} note={t("space.copy.note")}>
				<Row
					first
					title={t("space.copy.size")}
					detail={bytes(copySize() ?? 0)}
					icon="hard-drive"
					action={<Button variant="secondary" size="sm" onPress={() => void clearCopy()} testID="space-clear-copy">{t("space.copy.clear")}</Button>}
					testID="space-copy"
				/>
			</Group>
			<Group note={known() ? undefined : t("space.needsConnection")}>
				<If when={known()}>
					<Row first title={t("space.newCode.button")} icon="key-round" onPress={() => void newCode()} testID="space-new-code" />
				</If>
				<If when={there()}>
					<Row title={t("space.lock")} detail={t("space.lockDetail")} icon="lock" onPress={() => void attempt(t("space.lockFailed"), space.lock)} testID="space-lock" />
				</If>
				<Row first={!known()} title={t("space.leave.button")} icon="log-out" destructive onPress={() => void leave()} testID="space-leave" />
			</Group>
		</>
	);
}

const Digits = (props: { digits: string; testID: string }) => (
	<Text class="select-text self-center font-mono text-3xl tracking-widest text-foreground" testID={props.testID}>{props.digits}</Text>
);

// ---- joining --------------------------------------------------------------------------------------------------

/** I Have Divergent on Another Device: scan, paste or open its code, compare the six digits, and wait for Add there. A
 * new-device link asks for the recovery code instead. */
export function JoinSpaceSheet() {
	const link = signal("");
	const typed = signal("");
	const error = signal<string | null>(null);
	const joining = () => (spaceLink() === null ? null : spaceStatus().joining);
	const step = () => joining()?.state ?? "link";
	const close = () => {
		spaceLink.set(null);
		void space.joinDone();
		link.set("");
		typed.set("");
		error.set(null);
	};
	const start = (text: string) => {
		if (untracked(step) !== "link") return;
		error.set(null);
		void space.join(text.trim()).catch((e) => error.set(errorText(e)));
	};
	const send = () => void space.code(typed()).catch((e) => error.set(errorText(e)));
	// A link that opened the app starts at once.
	effect(() => {
		const incoming = spaceLink();
		if (incoming) untracked(() => {
			link.set(incoming);
			start(incoming);
		});
	});
	effect(() => {
		if (step() !== "joined") return;
		untracked(() => {
			const unsaved = spaceStatus().unsaved;
			close();
			toast(t("space.join.done"), { description: t("space.join.doneDetail") });
			if (unsaved) void showCode("main");
		});
	});
	const failed = () => {
		const j = joining();
		return j?.state === "failed" ? hostText(j.error) : j?.state === "code" && j.error ? hostText(j.error) : error();
	};
	const description = () => {
		const at = step();
		if (at === "confirm") return t("space.join.confirm");
		if (at === "code") return t("space.join.code");
		if (at === "dialing" || at === "joined") return t("space.join.connecting");
		return at === "failed" ? undefined : t("space.join.detail");
	};
	return (
		<FormSheet
			open={spaceLink() !== null}
			onClose={close}
			title={step() === "code" ? t("space.join.recovery") : t("space.join.title")}
			description={description()}
			commitLabel={step() === "link" ? t("space.join.connect") : step() === "code" ? t("common.continue") : step() === "failed" ? t("common.done") : t("space.join.connect")}
			commitOnly={step() === "failed"}
			disabled={step() === "link" ? !link().trim() : step() === "code" ? !typed().trim() : step() !== "failed"}
			onCommit={() => (step() === "link" ? start(link()) : step() === "code" ? send() : close())}
			testID="join-sheet"
			commitTestID="join-commit"
		>
			<View class="gap-4">
				<If when={step() === "link"}>
					{/* A link that opened the app starts by itself: the camera isn't asked for. */}
					<If when={spaceLink() === ""}><CodeScanner label={t("scanner.label")} onCode={start} onOther={() => error.set(t("space.join.other"))} testID="join-scanner" /></If>
					<TextField label={t("space.join.link")} value={link()} onChange={(v) => { link.set(v); error.set(null); }} placeholder="divergent://pair#…" autoCapitalize="none" autoComplete="off" testID="join-link" />
				</If>
				<If when={step() === "confirm"}>
					<Digits digits={(joining() as { digits?: string } | null)?.digits ?? ""} testID="join-digits" />
				</If>
				<If when={step() === "code"}>
					<TextField label={t("space.save.code")} value={typed()} onChange={(v) => { typed.set(v); error.set(null); }} placeholder="XXXX-XXXX-…" autoCapitalize="none" autoComplete="off" testID="join-code" />
				</If>
				<If when={failed()}>
					<Text class="text-[13px] text-destructive" testID="join-error">{failed() ?? ""}</Text>
				</If>
			</View>
		</FormSheet>
	);
}

// ---- Add a Device… --------------------------------------------------------------------------------------------

/** The sheets Settings opens, once in each window it can show in, named by the window's id. */
export function SpaceSheets(props: { window: string }) {
	return (
		<>
			<AddDeviceSheet window={props.window} />
			<SaveCodeSheet window={props.window} />
		</>
	);
}

/** Authenticates, shows the code until a device comes, then its six digits and Add "<name>". */
function AddDeviceSheet(props: { window: string }) {
	const open = () => adding() === props.window;
	const busy = signal(false);
	const error = signal<string | null>(null);
	const pairing = () => (open() ? spaceStatus().pairing : null);
	const step = () => pairing()?.state ?? "starting";
	const close = () => {
		adding.set(null);
		error.set(null);
		void space.pairCancel();
	};
	// The code is good only while its sheet is open, and the sheet goes with its window.
	cleanup(() => untracked(open) && close());
	effect(() => {
		if (!open()) return;
		untracked(async () => {
			try {
				if (!(await space.pairStart())) close();
			} catch (e) {
				error.set(errorText(e));
			}
		});
	});
	effect(() => {
		const p = pairing();
		if (p?.state !== "added") return;
		untracked(() => {
			close();
			toast(t("space.add.done", { name: p.name }));
		});
	});
	const accept = async () => {
		busy.set(true);
		error.set(null);
		try {
			await space.pairAccept();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const link = () => (pairing() as { link?: string } | null)?.link;
	const qr = resource(link, (text) => (text ? space.qr(text) : Promise.resolve("")));
	const new_ = () => pairing() as { name: string; platform: string; digits: string };
	const confirming = () => step() === "confirm";
	const over = () => step() === "ended" || step() === "failed" || error() !== null;
	return (
		<FormSheet
			open={open()}
			onClose={close}
			title={confirming() ? t("space.add.confirmTitle") : t("space.add.title")}
			description={confirming() ? t("space.add.confirm") : t("space.add.detail")}
			commitLabel={confirming() ? t("space.add.commit", { name: new_().name }) : over() ? t("common.done") : t("common.add")}
			commitOnly={!confirming() && over()}
			disabled={!confirming() && !over()}
			busy={busy()}
			onCommit={() => (confirming() ? void accept() : close())}
			testID="add-sheet"
			commitTestID="add-commit"
		>
			<View class="items-center gap-4">
				<If when={step() === "waiting" && link() && qr()}>
					<Image src={qr() ?? ""} accessibilityLabel={t("space.add.qr")} class="size-64" />
					<Button variant="secondary" size="sm" onPress={() => void Clipboard.writeText(link()!).then(() => toast(t("space.add.copied")))} testID="add-copy">{t("space.add.copy")}</Button>
					<Text class="text-xs text-muted-foreground">{t("space.add.waiting")}</Text>
				</If>
				<If when={confirming()}>
					<Text class="text-[15px] text-foreground">{`${new_()?.name} · ${platformName(new_()?.platform ?? "")}`}</Text>
					<Digits digits={new_()?.digits ?? ""} testID="add-digits" />
				</If>
				<If when={step() === "ended"}>
					<Text class="text-[13px] text-muted-foreground" testID="add-ended">{t("space.add.ended")}</Text>
				</If>
				<If when={step() === "failed" || error()}>
					<Text class="text-[13px] text-destructive" testID="add-error">{error() ?? hostText((pairing() as { error?: string } | null)?.error ?? "")}</Text>
				</If>
			</View>
		</FormSheet>
	);
}

// ---- Save Your Recovery Code ----------------------------------------------------------------------------------

/** The code in four large groups, then a check of two of its parts. */
function SaveCodeSheet(props: { window: string }) {
	const open = () => saving()?.window === props.window;
	const checking = signal<number[] | null>(null);
	const typed = signal<string[]>(["", ""]);
	const wrong = signal(false);
	const parts = () => (open() ? saving()!.code.split("-") : []);
	const close = () => {
		saving.set(null);
		checking.set(null);
		typed.set(["", ""]);
		wrong.set(false);
	};
	cleanup(() => untracked(open) && close());
	const check = () => {
		// One of each half, another each time.
		checking.set([Math.floor(Math.random() * 4), 4 + Math.floor(Math.random() * 4)]);
	};
	const plain = (text: string) => text.toUpperCase().replace(/O/g, "0").replace(/[IL]/g, "1").replace(/[^A-Z0-9]/g, "");
	const finish = () => {
		if (!checking()!.every((at, i) => plain(typed()[i]!) === parts()[at])) return wrong.set(true);
		void attempt(t("space.save.failed"), async () => {
			await space.recoverySaved();
			close();
			toast(t("space.save.done"));
		});
	};
	const toFile = () =>
		attempt(t("space.save.failed"), async () => {
			const path = await FileDialog.saveFile({ fileName: `${t("space.save.fileName")}.txt` });
			if (!path) return;
			await space.saveRecovery(path);
			toast(t("space.save.filed"));
		});
	const type = (i: number, text: string) => {
		wrong.set(false);
		typed.update((all) => all.map((was, at) => (at === i ? text : was)));
	};
	return (
		<FormSheet
			open={open()}
			onClose={close}
			title={t("space.save.title")}
			description={checking() ? t("space.save.check") : t("space.save.detail")}
			commitLabel={checking() ? t("common.done") : t("common.continue")}
			disabled={checking() !== null && typed().some((text) => !text.trim())}
			onCommit={() => (checking() ? finish() : check())}
			testID="save-code"
			commitTestID="save-code-commit"
			cancelTestID="save-code-later"
		>
			<View class="gap-4">
				<If
					when={checking()}
					else={
						<View class="items-center gap-4">
							<View class="gap-1.5" testID="recovery-code">
								<Each of={[0, 2, 4, 6]}>
									{(at) => <Text class={`select-text font-mono tracking-widest text-foreground ${pointer ? "text-xl" : "text-2xl"}`}>{`${parts()[at()] ?? ""}-${parts()[at() + 1] ?? ""}`}</Text>}
								</Each>
							</View>
							<View class="flex-row gap-2">
								<Button variant="secondary" size="sm" onPress={() => void attempt(t("space.save.failed"), async () => { await space.copyRecovery(); toast(t("space.save.copied")); })} testID="save-code-copy">{t("space.save.copy")}</Button>
								<If when={platform.desktop}>
									<Button variant="secondary" size="sm" onPress={() => void toFile()} testID="save-code-file">{t("space.save.file")}</Button>
								</If>
							</View>
							<Text class="text-center text-[13px] text-muted-foreground">{t("space.save.warning")}</Text>
						</View>
					}
				>
					<Each of={checking() ?? []}>
						{(at, i) => <TextField label={t("space.save.part", { number: String(at() + 1) })} value={typed()[i()] ?? ""} onChange={(v) => type(i(), v)} placeholder="XXXX" autoCapitalize="none" autoComplete="off" testID={`save-code-part-${i()}`} />}
					</Each>
					<If when={wrong()}>
						<Text class="text-[13px] text-destructive" testID="save-code-wrong">{t("space.save.wrong")}</Text>
					</If>
					<Button variant="ghost" size="sm" onPress={() => { checking.set(null); typed.set(["", ""]); wrong.set(false); }} class="self-start" testID="save-code-again">{t("space.save.again")}</Button>
				</If>
			</View>
		</FormSheet>
	);
}
