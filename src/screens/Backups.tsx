// Settings → Backups on the Mac (host.md "Backups"): encrypted nightly backups of the vault, datasets and runtime
// store into a folder you choose, sealed with a key shown once as a recovery code, and Restore from a backup file with
// that code, which applies on the next launch.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { backups, currentDevice } from "../agent";
import { errorText, hostText } from "../errors";
import { Page } from "../components/Page";
import { ago } from "../format";
import { Button, Field, Group, pointer, Row, toast, toastError } from "../ui";

type Status = { enabled: boolean; folder: string | null; lastAt: number | null; lastFile: string | null; lastError: string | null; running: boolean; restoreStaged: boolean };

export function BackupsPage() {
	const status = signal<Status>({ enabled: false, folder: null, lastAt: null, lastFile: null, lastError: null, running: false, restoreStaged: false });
	/** In the home folder by default: apart from the vault it copies, and where macOS asks nothing. */
	const usual = () => {
		const home = /^\/Users\/[^/]+/.exec(currentDevice()?.dataDir ?? "")?.[0];
		return home ? `${home}/Divergent Backups` : "";
	};
	const folder = signal("");
	const busy = signal(false);
	const error = signal<string | null>(null);
	/** The recovery code, shown once until the user leaves the page. */
	const code = signal<string | null>(null);
	const refresh = () =>
		void backups.status().then((s) => {
			status.set(s);
			if (!folder()) folder.set(s.folder ?? usual());
		});
	refresh();
	const enable = async () => {
		busy.set(true);
		error.set(null);
		try {
			const result = await backups.enable(folder().trim());
			code.set(result.code);
			refresh();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const now = async () => {
		busy.set(true);
		try {
			await backups.run();
			toast({ title: t("backups.done") });
		} catch (e) {
			toastError(t("backups.failed"), errorText(e));
		} finally {
			busy.set(false);
			refresh();
		}
	};
	const disable = async () => {
		const { action } = await AlertDialog.show({
			title: t("backups.offTitle"),
			description: t("backups.offDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "off", label: t("backups.off"), role: "destructive" },
			],
		});
		if (action !== "off") return;
		await backups.disable();
		refresh();
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={t("settings.category.backups")} grouped>
			<If when={code()}>
				<Group title={t("backups.code")} note={t("backups.codeNote")}>
					<View class={`gap-3 ${pad}`}>
						<Text class="select-text font-mono text-[15px] leading-relaxed text-foreground" testID="backups-code">{code()!}</Text>
						<View class="flex-row gap-2">
							<Button label={t("backups.copyCode")} size="sm" onPress={() => void Clipboard.writeText(code()!).then(() => toast({ title: t("backups.codeCopied") }))} testID="backups-copy" />
							<Button label={t("backups.codeSaved")} variant="primary" size="sm" onPress={() => code.set(null)} testID="backups-saved" />
						</View>
					</View>
				</Group>
			</If>
			<If
				when={status().enabled}
				else={
					<Group title={t("backups.nightly")} note={t("backups.note")}>
						<View class={`gap-3 ${pad}`}>
							<Field label={t("backups.folder")} value={folder()} onChange={(v) => { folder.set(v); error.set(null); }} placeholder="/Users/you/Divergent Backups" autoCapitalize="none" error={error()} testID="backups-folder" />
							<Button label={t("backups.turnOn")} variant="primary" size="sm" loading={busy()} onPress={() => void enable()} class="self-start" testID="backups-enable" />
						</View>
					</Group>
				}
			>
				<Group title={t("backups.nightly")} note={t("backups.onNote")}>
					<Row first title={status().folder ?? ""} detail={t("backups.folder")} icon="folder" />
					<Row
						title={status().lastError ? t("backups.lastFailed") : status().lastAt ? t("backups.last", { ago: ago(status().lastAt!).toLowerCase() }) : t("backups.none")}
						detail={(status().lastError ? hostText(status().lastError!) : null) ?? (status().lastFile?.split("/").pop() ?? t("backups.first"))}
						icon={status().lastError ? "triangle-alert" : "archive"}
						iconTone={status().lastError ? "destructive" : "muted"}
						action={<Button label={t("backups.now")} size="sm" loading={busy() || status().running} onPress={() => void now()} testID="backups-now" />}
					/>
				</Group>
				<View class="items-start">
					<Button label={t("backups.offButton")} variant="danger" size="sm" onPress={() => void disable()} testID="backups-disable" />
				</View>
			</If>
			<Restore staged={status().restoreStaged} onStaged={refresh} />
		</Page>
	);
}

function Restore(props: { staged: boolean; onStaged: () => void }) {
	const file = signal("");
	const code = signal("");
	const vault = signal("");
	const busy = signal(false);
	const error = signal<string | null>(null);
	const restore = async () => {
		if (!file().trim() || !code().trim() || !vault().trim()) return error.set(t("restore.incomplete"));
		const { action } = await AlertDialog.show({
			title: t("restore.confirmTitle"),
			description: t("restore.confirmDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "restore", label: t("restore.title"), role: "destructive" },
			],
		});
		if (action !== "restore") return;
		busy.set(true);
		error.set(null);
		try {
			const result = await backups.restore(file().trim(), code().trim(), vault().trim());
			code.set("");
			toast({ title: t("restore.ready"), description: t("restore.readyDetail", { count: result.vaultFiles }) });
			props.onStaged();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<If
			when={!props.staged}
			else={
				<Group title={t("restore.title")}>
					<Row first title={t("restore.staged")} detail={t("restore.stagedDetail")} icon="archive-restore" iconTone="primary" />
				</Group>
			}
		>
			<Group title={t("restore.title")} note={t("restore.note")}>
				<View class={`gap-3 ${pad}`}>
					<Field label={t("restore.file")} value={file()} onChange={(v) => { file.set(v); error.set(null); }} placeholder="/Volumes/Backup/Divergent 2026-12-20 0300.divergentbackup" autoCapitalize="none" testID="restore-file" />
					<Field label={t("restore.code")} value={code()} onChange={(v) => { code.set(v); error.set(null); }} placeholder="XXXX-XXXX-…" autoCapitalize="none" autoComplete="off" testID="restore-code" />
					<Field label={t("restore.vault")} value={vault()} onChange={(v) => { vault.set(v); error.set(null); }} placeholder={t("restore.vaultPlaceholder")} autoCapitalize="none" error={error()} testID="restore-vault" />
					<Button label={t("restore.button")} size="sm" loading={busy()} onPress={() => void restore()} class="self-start" testID="restore" />
				</View>
			</Group>
		</If>
	);
}
