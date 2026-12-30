// Settings → Webhooks (routines.md "Event sources"): turning them on and off, and the address and signing key a program on
// the server needs. The key is here only until the page closes: the server never shows it again.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { confirmedFor, copySecret, SPACE, spaceView } from "../agent";
import { errorText } from "../errors";
import { Button, toast } from "nsh-ui";
import { Group, pointer, toastError } from "../ui";

const status = () => spaceView()?.webhooks ?? null;

export function WebhooksPage() {
	const key = signal<string | null>(null);
	const busy = signal(false);
	const address = () => `http://127.0.0.1:${status()?.port ?? ""}/hooks/${status()?.space ?? ""}/`;
	const mono = `select-text font-mono ${pointer ? "text-xs" : "text-[13px]"} leading-snug text-foreground`;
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
	const copyKey = () => copySecret(key()!).then(() => void toast(t("webhooks.keyCopied")), (error: unknown) => toastError(t("webhooks.copyFailed"), errorText(error)));
	const pad = `gap-3 p-4`;
	return (
		<If
			when={status()?.on}
			else={
				<Group title={t("settings.category.webhooks")} note={t("webhooks.note")}>
					<View class={pad}>
						<Text class={`${pointer ? "text-sm" : "text-[15px]"} leading-snug text-foreground`}>{t("webhooks.about")}</Text>
						<Button size="sm" loading={busy()} onPress={() => void set(true)} class="self-start" testID="webhooks-on">{t("webhooks.on")}</Button>
					</View>
				</Group>
			}
		>
			<Group title={t("webhooks.address")} note={t("webhooks.addressNote")}>
				<View class={pad}>
					<Text class={mono} testID="webhooks-address">{address()}</Text>
					<Button variant="secondary" size="sm" onPress={() => void Clipboard.writeText(address()).then(() => toast(t("webhooks.addressCopied")))} class="self-start" testID="webhooks-copy-address">{t("webhooks.copyAddress")}</Button>
				</View>
			</Group>
			<Group title={t("webhooks.key")} note={t(key() ? "webhooks.keyOnce" : "webhooks.keyGone")}>
				<View class={pad}>
					<If when={key()}>
						<Text class={mono} testID="webhooks-key">{key()!}</Text>
						<Button size="sm" onPress={() => void copyKey()} class="self-start" testID="webhooks-copy-key">{t("webhooks.copyKey")}</Button>
					</If>
					<Button variant="destructive" size="sm" loading={busy()} onPress={() => void set(false)} class="self-start" testID="webhooks-off">{t("webhooks.off")}</Button>
				</View>
			</Group>
		</If>
	);
}
