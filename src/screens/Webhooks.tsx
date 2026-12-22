// Settings → Webhooks on the Mac (routines.md "Event sources"): a listener on 127.0.0.1 only, turned on with device
// authentication. Enabling makes a new signing key, shown once here to copy into the sender; disabling stops the
// listener and deletes the key.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { webhooks } from "../agent";
import { errorText, hostText } from "../errors";
import { Page } from "../components/Page";
import { Button, Field, Group, pointer, Row, StatusDot, toast, toastError } from "../ui";

type Status = { enabled: boolean; port: number | null; listening: boolean; error: string | null };

export function WebhooksPage() {
	const status = signal<Status>({ enabled: false, port: null, listening: false, error: null });
	const port = signal("8790");
	const busy = signal(false);
	const error = signal<string | null>(null);
	/** The new signing key, shown once until the user leaves the page. */
	const key = signal<string | null>(null);
	const refresh = () =>
		void webhooks.status().then((s) => {
			status.set(s);
			if (s.port) port.set(String(s.port));
		});
	refresh();
	const enable = async () => {
		const n = Number(port().trim());
		if (!Number.isInteger(n) || n < 1024 || n > 65535) return error.set(t("webhooks.portError"));
		busy.set(true);
		error.set(null);
		try {
			const result = await webhooks.enable(n);
			key.set(result.key);
			refresh();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const disable = async () => {
		const { action } = await AlertDialog.show({
			title: t("webhooks.disableTitle"),
			description: t("webhooks.disableDetail"),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "disable", label: t("webhooks.disable"), role: "destructive" },
			],
		});
		if (action !== "disable") return;
		try {
			await webhooks.disable();
			key.set(null);
			refresh();
		} catch (e) {
			toastError(t("webhooks.disableFailed"), errorText(e));
		}
	};
	const copy = async () => {
		if (key() === null) return;
		await Clipboard.writeText(key()!);
		toast({ title: t("webhooks.copied"), description: t("webhooks.copiedDetail") });
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={t("settings.category.webhooks")} grouped>
			<If
				when={status().enabled}
				else={
					<Group title={t("webhooks.listener")} note={t("webhooks.note")}>
						<View class={`gap-3 ${pad}`}>
							<Field label={t("common.port")} value={port()} onChange={(v) => { port.set(v); error.set(null); }} placeholder="8790" error={error()} testID="webhooks-port" />
							<Button label={t("webhooks.enable")} variant="primary" size="sm" loading={busy()} onPress={() => void enable()} class="self-start" testID="webhooks-enable" />
						</View>
					</Group>
				}
			>
				<Group title={t("webhooks.listener")} note={(status().error ? hostText(status().error!) : null) ?? t("webhooks.onNote", { port: status().port ?? "" })}>
					<Row first title={`http://127.0.0.1:${status().port}/hooks/<source>`} detail={status().listening ? t("webhooks.listening") : t("webhooks.notListening")} action={<StatusDot tone={status().listening ? "success" : "warning"} label="" />} icon="link" />
				</Group>
				<If when={key()}>
					<Group title={t("webhooks.key")} note={t("webhooks.keyNote")}>
						<View class={`gap-3 ${pad}`}>
							<Text class="select-text font-mono text-[13px] text-foreground" testID="webhooks-key">{key()!}</Text>
							<Button label={t("webhooks.copy")} size="sm" onPress={() => void copy()} class="self-start" testID="webhooks-copy" />
						</View>
					</Group>
				</If>
				<View class="items-start">
					<Button label={t("webhooks.disableButton")} variant="danger" size="sm" onPress={() => void disable()} testID="webhooks-disable" />
				</View>
			</If>
		</Page>
	);
}
