// Settings → SSH Hosts on the Mac (capabilities.md "SSH hosts", DESIGN.md "Setup and editing tools"): the hosts, and
// an editor per host. Each editor owns a draft; the assistant owns the saved list. Save asks for device authentication
// and waits for the assistant; the Mac then reaches that host only as saved, with the login's own SSH keys.

import { AlertDialog } from "nsh/base";
import { platform, signal, Text, View } from "nsh";
import { approveSshHost, confirmedFor, DEFAULT_BOT, deviceState, request, type SshHost } from "../agent";
import { Page } from "../components/Page";
import { back, push } from "../nav";
import { Button, Field, Group, pointer, Row, Segmented, StatusDot, toast, toastError } from "../ui";

/** The editor open in the Mac's Settings window, which has no page stack of its own (`{}` for a new host). */
export const sshEditing = signal<{ id?: string } | null>(null);

const hosts = () => deviceState()?.ssh ?? [];

function open(id?: string) {
	if (platform.desktop) sshEditing.set({ id });
	else push({ name: "ssh-host", id });
}

const POLICY_LABEL = { read: "Read Only", allow: "Allow", ask: "Ask", review: "Review" } as const;

/** `sam@studio.local:2222` or `sam@[2001:db8::1]:2222` as separate fields. */
export function splitDestination(text: string): { alias: string; user: string; port: string } | null {
	const m = /^(?:([^@\s]+)@)?(?:\[([0-9A-Fa-f:.%]+)\]|([^:\s@]+))(?::(\d{1,5}))?$/.exec(text.trim());
	if (m === null) return null;
	return { user: m[1] ?? "", alias: m[2] ?? m[3] ?? "", port: m[4] ?? "" };
}

const destination = (h: SshHost) => `${h.user ? `${h.user}@` : ""}${h.alias}${h.port ? `:${h.port}` : ""}`;

export function SshPage() {
	return (
		<If when={platform.desktop && sshEditing()} else={<SshList />}>
			<SshEditor id={sshEditing()?.id} onDone={() => sshEditing.set(null)} />
		</If>
	);
}

function SshList() {
	return (
		<Page title="SSH Hosts" grouped>
			<Group title="Hosts" note="The Mac signs in with your own SSH keys, agent and known hosts; it never asks for a password. Turn a host on for a bot in Settings → Bots.">
				<Each of={hosts()} key={(h) => h.id}>
					{(h, i) => <Row first={i() === 0} title={h().alias} detail={`${destination(h())} · ${POLICY_LABEL[h().policy]}`} icon="server" chevron onPress={() => open(h().id)} testID={`ssh-${h().id}`} />}
				</Each>
				<Row first={hosts().length === 0} title="Add SSH Host" icon="plus" iconTone="primary" onPress={() => open()} testID="add-ssh" />
			</Group>
		</Page>
	);
}

/** One host's editor (a new one without `id`). Back discards the draft. */
export function SshEditor(props: { id?: string; onDone?: () => void }) {
	const initial = hosts().find((h) => h.id === props.id);
	const id = props.id ?? `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`.slice(0, 16);
	const alias = signal(initial?.alias ?? "");
	const user = signal(initial?.user ?? "");
	const port = signal(initial?.port ? String(initial.port) : "");
	const policy = signal<SshHost["policy"]>(initial?.policy ?? "ask");
	const busy = signal(false);
	const error = signal<string | null>(null);
	const testing = signal(false);
	const tested = signal<{ ok: boolean; message: string } | null>(null);
	const done = () => (props.onDone ? props.onDone() : back());
	const saved = () => hosts().find((h) => h.id === id);
	const pasted = () => /[@]|:\d+$|^\[/.test(alias().trim()) && splitDestination(alias()) !== null;
	const split = () => {
		const parts = splitDestination(alias());
		if (parts === null) return;
		alias.set(parts.alias);
		if (parts.user) user.set(parts.user);
		if (parts.port) port.set(parts.port);
	};
	const save = async () => {
		if (busy()) return;
		error.set(null);
		if (pasted()) return error.set("Split the host into SSH fields first, then review them.");
		if (!alias().trim()) return error.set("Enter the host's alias or address.");
		busy.set(true);
		try {
			const host = { id, alias: alias().trim(), user: user().trim(), port: port().trim(), policy: policy() };
			const reply = await confirmedFor<{ id: string }>(DEFAULT_BOT, "ssh-save", { op: initial ? "edit" : "create", host }, initial ? `Change ${initial.alias}` : `Add ${host.alias}`);
			if (reply === undefined) return;
			await approveSshHost(id, { alias: host.alias, ...(host.user ? { user: host.user } : {}), ...(host.port ? { port: Number(host.port) } : {}) });
			toast({ title: `${host.alias} saved`, description: initial ? undefined : "Open it again and choose Test Connection to check the login." });
			done();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const test = async () => {
		testing.set(true);
		tested.set(null);
		const rev = saved()?.rev;
		try {
			const result = await request<{ ok: boolean; message: string; rev: number }>("ssh-test", { id });
			// A result for settings saved since is stale.
			if (result.rev === rev) tested.set(result);
		} catch (e) {
			tested.set({ ok: false, message: e instanceof Error ? e.message : String(e) });
		} finally {
			testing.set(false);
		}
	};
	const remove = async () => {
		if (!initial) return;
		const { action } = await AlertDialog.show({
			title: `Remove ${initial.alias}?`,
			description: `Your bots can no longer reach ${destination(initial)}. Jobs already running there keep running.`,
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "remove", label: "Remove Host", role: "destructive" },
			],
		});
		if (action !== "remove") return;
		busy.set(true);
		try {
			const reply = await confirmedFor(DEFAULT_BOT, "ssh-save", { op: "remove", host: { id } }, `Remove ${initial.alias}`);
			if (reply === undefined) return;
			toast({ title: `${initial.alias} removed` });
			done();
		} catch (e) {
			toastError(`${initial.alias} wasn't removed`, e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={initial ? initial.alias : "New SSH Host"} grouped onBack={props.onDone} testID="ssh-editor">
			<Group title="Host" note="An alias from your SSH configuration, or an address. Host keys must already be trusted on this Mac; Divergent never updates known_hosts.">
				<View class={`gap-3 ${pad}`}>
					<Field label="Host" value={alias()} onChange={(v) => { alias.set(v); error.set(null); }} placeholder="studio.local" autoCapitalize="none" keyboardType="url" autoFocus={!initial} testID="ssh-alias" />
					<If when={pasted()}>
						<Button label="Split into SSH Fields" size="sm" onPress={split} class="self-start" testID="ssh-split" />
					</If>
					<Field label="User" value={user()} onChange={(v) => { user.set(v); error.set(null); }} placeholder="From your SSH configuration" autoCapitalize="none" testID="ssh-user" />
					<Field label="Port" value={port()} onChange={(v) => { port.set(v); error.set(null); }} placeholder="22" autoCapitalize="none" testID="ssh-port" />
				</View>
			</Group>
			<Group title="Policy" note="Read Only runs commands without asking, so choose it only if the account itself can't change anything. Allow runs commands in requests you start; Ask asks each time; Review asks unless a command clearly matches your request. Workspace files and Bash always ask.">
				<View class={pad}>
					<Segmented label="Policy" options={[{ value: "read", label: "Read Only" }, { value: "allow", label: "Allow" }, { value: "ask", label: "Ask" }, { value: "review", label: "Review" }]} value={policy()} onChange={policy.set} />
				</View>
			</Group>
			<If when={saved()}>
				<Group title="Connection">
					<Row
						first
						title="Test Connection"
						detail={tested()?.message ?? "Signs in and runs a fixed printf; no background job"}
						action={testing() ? undefined : tested() ? <StatusDot tone={tested()!.ok ? "success" : "destructive"} label="" /> : undefined}
						icon="plug"
						iconTone="primary"
						onPress={testing() ? undefined : () => void test()}
						testID="ssh-test"
					/>
				</Group>
			</If>
			<If when={error()}>
				<Text class="px-1 text-[13px] text-destructive" testID="ssh-error">{error()}</Text>
			</If>
			<View class="flex-row items-center gap-2">
				<Button label="Save" variant="primary" size="sm" loading={busy()} onPress={() => void save()} testID="ssh-save" />
				<Button label={initial ? "Done" : "Cancel"} size="sm" onPress={done} />
				<View class="flex-1" />
				<If when={initial}>
					<Button label="Remove Host…" variant="danger" size="sm" onPress={() => void remove()} testID="ssh-remove" />
				</If>
			</View>
		</Page>
	);
}
