// Settings → Webhooks on the Mac (routines.md "Event sources"): a listener on 127.0.0.1 only, turned on with device
// authentication. Enabling makes a new signing key, shown once here to copy into the sender; disabling stops the
// listener and deletes the key.

import { AlertDialog } from "nsh/base";
import { Clipboard, signal, Text, View } from "nsh";
import { webhooks } from "../agent";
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
		if (!Number.isInteger(n) || n < 1024 || n > 65535) return error.set("Choose a port from 1024 to 65535.");
		busy.set(true);
		error.set(null);
		try {
			const result = await webhooks.enable(n);
			key.set(result.key);
			refresh();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const disable = async () => {
		const { action } = await AlertDialog.show({
			title: "Disable webhooks and delete the key?",
			description: "The listener stops and senders using this key are refused. Enabling again makes a new key.",
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "disable", label: "Disable and Delete Key", role: "destructive" },
			],
		});
		if (action !== "disable") return;
		try {
			await webhooks.disable();
			key.set(null);
			refresh();
		} catch (e) {
			toastError("Webhooks weren't disabled", e instanceof Error ? e.message : String(e));
		}
	};
	const copy = async () => {
		if (key() === null) return;
		await Clipboard.writeText(key()!);
		toast({ title: "Signing key copied", description: "Paste it into the sender's settings now; it isn't shown again." });
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title="Webhooks" grouped>
			<If
				when={status().enabled}
				else={
					<Group title="Listener" note="Webhooks start event routines on this Mac. The listener accepts only connections from this Mac (127.0.0.1) and only deliveries signed with its key.">
						<View class={`gap-3 ${pad}`}>
							<Field label="Port" value={port()} onChange={(v) => { port.set(v); error.set(null); }} placeholder="8790" error={error()} testID="webhooks-port" />
							<Button label="Enable Webhooks" variant="primary" size="sm" loading={busy()} onPress={() => void enable()} class="self-start" testID="webhooks-enable" />
						</View>
					</Group>
				}
			>
				<Group title="Listener" note={status().error ?? "Deliveries go to http://127.0.0.1:" + status().port + "/hooks/<source>, signed with HMAC-SHA256 over the source, the delivery ID and the body. Ask your assistant for an event routine, such as “when a ci event has status failed, notify me”."}>
					<Row first title={`http://127.0.0.1:${status().port}/hooks/<source>`} detail={status().listening ? "Listening" : "Not listening"} action={<StatusDot tone={status().listening ? "success" : "warning"} label="" />} icon="link" />
				</Group>
				<If when={key()}>
					<Group title="Signing Key" note="Save it now: it's shown only this once. Use it as displayed, without hex decoding it.">
						<View class={`gap-3 ${pad}`}>
							<Text class="select-text font-mono text-[13px] text-foreground" testID="webhooks-key">{key()!}</Text>
							<Button label="Copy Key" size="sm" onPress={() => void copy()} class="self-start" testID="webhooks-copy" />
						</View>
					</Group>
				</If>
				<View class="items-start">
					<Button label="Disable Webhooks and Delete Key…" variant="danger" size="sm" onPress={() => void disable()} testID="webhooks-disable" />
				</View>
			</If>
		</Page>
	);
}
