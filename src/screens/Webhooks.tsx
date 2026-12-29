// Settings → Webhooks (routines.md "Event sources"): turning them on and off, and the address and signing key a program on
// the server needs. The key is here only until the page closes: the server never shows it again.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { confirmedFor, copySecret, SPACE, spaceView } from "../agent";
import { errorText } from "../errors";
import { Button, Group, pointer, toast, toastError } from "../ui";

const status = () => spaceView()?.webhooks ?? null;

export function WebhooksPage() {
	const key = signal<string | null>(null);
	const busy = signal(false);
	const address = () => `http://127.0.0.1:${status()?.port ?? ""}/hooks/${status()?.space ?? ""}/`;
	const mono = `select-text font-mono ${pointer ? "text-[12px]" : "text-[13px]"} leading-snug text-foreground`;
	const set = async (on: boolean) => {
		if (busy()) return;
		if (!on) {
			const { action } = await AlertDialog.show({
				title: t("webhooks.offTitle"),
				description: t("webhooks.offDetail"),
				actions: [
					{ id: "cancel", label: t("common.cancel"), role: "cancel" },
					{ id: "off", label: t("webhooks.offConfirm"), role: "destructive" },
				],
			});
			if (action !== "off") return;
		}
		busy.set(true);
		try {
			const reply = await confirmedFor<{ key?: string } | null>(SPACE, "webhooks-set", { on }, t(on ? "webhooks.onReason" : "webhooks.offReason"));
			if (reply) key.set(reply.result?.key ?? null);
		} catch (error) {
			toastError(t("webhooks.failed"), errorText(error));
		} finally {
			busy.set(false);
		}
	};
	const copyKey = () => copySecret(key()!).then(() => void toast({ title: t("webhooks.keyCopied") }), (error: unknown) => toastError(t("webhooks.copyFailed"), errorText(error)));
	const pad = `gap-3 ${pointer ? "p-3" : "p-4"}`;
	return (
		<If
			when={status()?.on}
			else={
				<Group title={t("settings.category.webhooks")} note={t("webhooks.note")}>
					<View class={pad}>
						<Text class={`${pointer ? "text-[13px]" : "text-[15px]"} leading-snug text-foreground`}>{t("webhooks.about")}</Text>
						<Button label={t("webhooks.on")} variant="primary" size="sm" loading={busy()} onPress={() => void set(true)} class="self-start" testID="webhooks-on" />
					</View>
				</Group>
			}
		>
			<Group title={t("webhooks.address")} note={t("webhooks.addressNote")}>
				<View class={pad}>
					<Text class={mono} testID="webhooks-address">{address()}</Text>
					<Button label={t("webhooks.copyAddress")} size="sm" onPress={() => void Clipboard.writeText(address()).then(() => toast({ title: t("webhooks.addressCopied") }))} class="self-start" testID="webhooks-copy-address" />
				</View>
			</Group>
			<Group title={t("webhooks.key")} note={t(key() ? "webhooks.keyOnce" : "webhooks.keyGone")}>
				<View class={pad}>
					<If when={key()}>
						<Text class={mono} testID="webhooks-key">{key()!}</Text>
						<Button label={t("webhooks.copyKey")} variant="primary" size="sm" onPress={() => void copyKey()} class="self-start" testID="webhooks-copy-key" />
					</If>
					<Button label={t("webhooks.off")} variant="danger" size="sm" loading={busy()} onPress={() => void set(false)} class="self-start" testID="webhooks-off" />
				</View>
			</Group>
		</If>
	);
}
