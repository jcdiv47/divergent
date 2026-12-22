// Settings → Backups on the Mac (host.md "Backups"): encrypted nightly backups of the vault, datasets and runtime
// store into a folder you choose, sealed with a key shown once as a recovery code, and Restore from a backup file with
// that code, which applies on the next launch.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { backups, currentDevice } from "../agent";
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
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const now = async () => {
		busy.set(true);
		try {
			await backups.run();
			toast({ title: "Backed up" });
		} catch (e) {
			toastError("The backup didn't finish", e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
			refresh();
		}
	};
	const disable = async () => {
		const { action } = await AlertDialog.show({
			title: "Turn off backups?",
			description: "Nightly backups stop. Backups already made stay in their folder and can still be restored with your recovery code.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "off", label: "Turn Off", role: "destructive" },
			],
		});
		if (action !== "off") return;
		await backups.disable();
		refresh();
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title="Backups" grouped>
			<If when={code()}>
				<Group title="Recovery Code" note="Save it somewhere apart from the backups, such as a password manager. It's shown only this once, and without it no backup can be opened, on this Mac or another.">
					<View class={`gap-3 ${pad}`}>
						<Text class="select-text font-mono text-[15px] leading-relaxed text-foreground" testID="backups-code">{code()!}</Text>
						<View class="flex-row gap-2">
							<Button label="Copy Code" size="sm" onPress={() => void Clipboard.writeText(code()!).then(() => toast({ title: "Recovery code copied" }))} testID="backups-copy" />
							<Button label="I Saved It" variant="primary" size="sm" onPress={() => code.set(null)} testID="backups-saved" />
						</View>
					</View>
				</Group>
			</If>
			<If
				when={status().enabled}
				else={
					<Group title="Nightly Backups" note="The Mac backs up your vault, datasets and conversation history once a night after 3 AM, encrypted. Keys and tokens stay in the Keychain and are never in a backup. It keeps 7 daily and 4 weekly backups.">
						<View class={`gap-3 ${pad}`}>
							<Field label="Folder" value={folder()} onChange={(v) => { folder.set(v); error.set(null); }} placeholder="/Users/you/Divergent Backups" autoCapitalize="none" error={error()} testID="backups-folder" />
							<Button label="Turn On Backups" variant="primary" size="sm" loading={busy()} onPress={() => void enable()} class="self-start" testID="backups-enable" />
						</View>
					</Group>
				}
			>
				<Group title="Nightly Backups" note="Encrypted copies can go anywhere (Time Machine, an external disk, a synced folder): without the recovery code they can't be read.">
					<Row first title={status().folder ?? ""} detail="Folder" icon="folder" />
					<Row
						title={status().lastError ? "The last backup failed" : status().lastAt ? `Last backup ${ago(status().lastAt!).toLowerCase()}` : "No backup yet"}
						detail={status().lastError ?? (status().lastFile?.split("/").pop() ?? "The first one runs tonight after 3 AM")}
						icon={status().lastError ? "triangle-alert" : "archive"}
						iconTone={status().lastError ? "destructive" : "muted"}
						action={<Button label="Back Up Now" size="sm" loading={busy() || status().running} onPress={() => void now()} testID="backups-now" />}
					/>
				</Group>
				<View class="items-start">
					<Button label="Turn Off Backups…" variant="danger" size="sm" onPress={() => void disable()} testID="backups-disable" />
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
		if (!file().trim() || !code().trim() || !vault().trim()) return error.set("Fill in the backup file, the recovery code and a folder for the restored vault.");
		const { action } = await AlertDialog.show({
			title: "Restore this backup?",
			description: "It takes effect when Divergent starts again. Your current conversation history moves to a private recovery folder. Always Allowed grants are cleared, SSH hosts go back to Ask, MCP servers and webhooks turn off, and local programs need approval again.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "restore", label: "Restore", role: "destructive" },
			],
		});
		if (action !== "restore") return;
		busy.set(true);
		error.set(null);
		try {
			const result = await backups.restore(file().trim(), code().trim(), vault().trim());
			code.set("");
			toast({ title: "Ready to restore", description: `${result.vaultFiles} vault files were written. Quit and reopen Divergent to finish.` });
			props.onStaged();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<If
			when={!props.staged}
			else={
				<Group title="Restore">
					<Row first title="A restore is ready" detail="Quit and reopen Divergent to finish it." icon="archive-restore" iconTone="primary" />
				</Group>
			}
		>
			<Group title="Restore" note="Restore on this Mac or a new one. Keys stay in each Mac's Keychain, so add them again on a new Mac, and review MCP servers and SSH policies afterwards.">
				<View class={`gap-3 ${pad}`}>
					<Field label="Backup file" value={file()} onChange={(v) => { file.set(v); error.set(null); }} placeholder="/Volumes/Backup/Divergent 2026-12-20 0300.divergentbackup" autoCapitalize="none" testID="restore-file" />
					<Field label="Recovery code" value={code()} onChange={(v) => { code.set(v); error.set(null); }} placeholder="XXXX-XXXX-…" autoCapitalize="none" autoComplete="off" testID="restore-code" />
					<Field label="Folder for the restored vault" value={vault()} onChange={(v) => { vault.set(v); error.set(null); }} placeholder="A new or empty folder" autoCapitalize="none" error={error()} testID="restore-vault" />
					<Button label="Restore…" size="sm" loading={busy()} onPress={() => void restore()} class="self-start" testID="restore" />
				</View>
			</Group>
		</If>
	);
}
