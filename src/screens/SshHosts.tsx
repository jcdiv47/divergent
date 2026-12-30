// Settings → SSH Hosts (capabilities.md "SSH hosts", DESIGN.md "Setup and editing tools"): the hosts, and an editor per
// host. Each editor owns a draft; the assistant owns the saved list. A new host shows the bots' public key and the
// fingerprint of its own; Save asks for device authentication, and trusts the key with that fingerprint and no other.

import { AlertDialog } from "nsh/base";
import { Clipboard, platform, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { confirmedFor, request, SPACE, spaceView, type SshHost } from "../agent";
import { errorText, hostText } from "../errors";
import { BotsAllowed, onlyFor } from "../components/BotsAllowed";
import { Page } from "../components/Page";
import { back, push } from "../nav";
import { type Said, say } from "../said";
import { Button, toast } from "nsh-ui";
import { Group, pointer, Row, Segmented, StatusDot, TextField, toastError } from "../ui";

/** The editor open in the Mac's Settings window, which has no page stack of its own (`{}` for a new host). */
export const sshEditing = signal<{ id?: string } | null>(null);

const hosts = () => spaceView()?.ssh ?? [];

function open(id?: string) {
	if (platform.desktop) sshEditing.set({ id });
	else push({ name: "ssh-host", id });
}

/** `sam@studio.local:2222` or `sam@[2001:db8::1]:2222` as separate fields. */
export function splitDestination(text: string): { alias: string; user: string; port: string } | null {
	const m = /^(?:([^@\s]+)@)?(?:\[([0-9A-Fa-f:.%]+)\]|([^:\s@]+))(?::(\d{1,5}))?$/.exec(text.trim());
	if (m === null) return null;
	return { user: m[1] ?? "", alias: m[2] ?? m[3] ?? "", port: m[4] ?? "" };
}

const destination = (h: SshHost) => `${h.user}@${h.alias.includes(":") ? `[${h.alias}]` : h.alias}${h.port ? `:${h.port}` : ""}`;

export function SshPage() {
	return (
		<If when={platform.desktop && sshEditing()} else={<SshList />}>
			<SshEditor id={sshEditing()?.id} onDone={() => sshEditing.set(null)} />
		</If>
	);
}

function SshList() {
	return (
		<Page title={t("settings.category.ssh")} grouped>
			<Group title={t("ssh.hosts")} note={t("ssh.hostsNote")}>
				<Each of={hosts()} key={(h) => h.id}>
					{(h, i) => <Row first={i() === 0} title={h().alias} detail={[destination(h()), t(`policy.${h().policy}`), h().shared ? t("ssh.shared") : "", onlyFor(h().bots)].filter(Boolean).join(" · ")} icon="server" chevron onPress={() => open(h().id)} testID={`ssh-${h().id}`} />}
				</Each>
				<Row first={hosts().length === 0} title={t("ssh.add")} icon="plus" iconTone="primary" onPress={() => open()} testID="add-ssh" />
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
	const bots = signal(initial?.bots ?? null);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const testing = signal(false);
	const tested = signal<{ ok: boolean; message: Said } | null>(null);
	/** The bots' public key, as `authorized_keys` takes it. */
	const ours = signal<string | null>(null);
	const looking = signal(false);
	/** What the host showed, and where that was: for another address it doesn't count. */
	const found = signal<{ at: string; hostKey: string; fingerprint: string } | null>(null);
	const at = () => `${alias().trim().toLowerCase()} ${port().trim() || "22"}`;
	const savedAt = initial ? `${initial.alias.toLowerCase()} ${initial.port ?? 22}` : "";
	const shown = () => (found()?.at === at() ? found()!.fingerprint : at() === savedAt ? initial!.fingerprint : null);
	const readKey = async () => {
		try {
			ours.set((await request<{ publicKey: string }>("ssh-look", { host: {} })).publicKey);
		} catch (e) {
			error.set(errorText(e));
		}
	};
	// A shared host has a key of its own, which the administrator put there.
	const shared = initial?.shared ?? null;
	if (!shared) void readKey();
	/** Whether what is typed names a place to go. */
	const complete = () => {
		error.set(null);
		if (pasted()) error.set(t("ssh.error.split"));
		else if (!alias().trim()) error.set(t("ssh.error.alias"));
		else if (!user().trim()) error.set(t("ssh.error.user"));
		else if (port().trim() && !/^[1-9]\d{0,4}$/.test(port().trim())) error.set(t("ssh.error.port"));
		return error() === null;
	};
	const look = async (): Promise<boolean> => {
		if (looking() || !complete()) return false;
		looking.set(true);
		const where = at();
		try {
			const result = await request<{ publicKey: string; hostKey: string; fingerprint: string }>("ssh-look", { host: { alias: alias().trim(), port: port().trim() } });
			ours.set(result.publicKey);
			found.set({ at: where, hostKey: result.hostKey, fingerprint: result.fingerprint });
			return true;
		} catch (e) {
			error.set(errorText(e));
			return false;
		} finally {
			looking.set(false);
		}
	};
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
		if (busy() || !complete()) return;
		// Nobody trusts a key they haven't seen.
		if (shown() === null) {
			if (await look()) error.set(t("ssh.error.compare"));
			return;
		}
		busy.set(true);
		try {
			const hostKey = found()?.at === at() ? { hostKey: found()!.hostKey } : {};
			const host = { id, alias: alias().trim(), user: user().trim(), port: port().trim(), ...hostKey, policy: policy(), bots: bots() };
			const reply = await confirmedFor<{ id: string }>(SPACE, "ssh-save", { op: saved() ? "edit" : "create", host }, initial ? t("auth.change", { name: initial.alias }) : t("auth.add", { name: host.alias }));
			if (reply === undefined) return;
			toast(t("ssh.saved", { name: host.alias }), { description: initial ? undefined : t("ssh.savedDetail") });
			done();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const test = async () => {
		testing.set(true);
		tested.set(null);
		const rev = saved()?.rev;
		try {
			const result = await request<{ ok: boolean; message: Said; rev: number }>("ssh-test", { id });
			// A result for settings saved since is stale.
			if (result.rev === rev) tested.set(result);
		} catch (e) {
			tested.set({ ok: false, message: errorText(e) });
		} finally {
			testing.set(false);
		}
	};
	const remove = async () => {
		if (!initial) return;
		const { action } = await AlertDialog.show({
			title: t("ssh.removeTitle", { name: initial.alias }),
			description: t("ssh.removeDetail", { destination: destination(initial) }),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "remove", label: t("ssh.remove"), role: "destructive" },
			],
		});
		if (action !== "remove") return;
		busy.set(true);
		try {
			const reply = await confirmedFor(SPACE, "ssh-save", { op: "remove", host: { id } }, t("auth.remove", { name: initial.alias }));
			if (reply === undefined) return;
			toast(t("ssh.removed", { name: initial.alias }));
			done();
		} catch (e) {
			toastError(t("ssh.removeFailed", { name: initial.alias }), errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const pad = "p-4";
	return (
		<Page title={initial ? initial.alias : t("ssh.new")} grouped onBack={props.onDone} testID="ssh-editor">
			<If when={!shared} else={
				<Group title={t("ssh.host")} note={t("ssh.sharedNote")}>
					<Row first title={initial!.alias} detail={destination(initial!)} icon="server" testID="ssh-fixed" />
				</Group>
			}>
			<Group title={t("ssh.host")} note={t("ssh.hostNote")}>
				<View class={`gap-3 ${pad}`}>
					<TextField label={t("ssh.host")} value={alias()} onChange={(v) => { alias.set(v); error.set(null); }} placeholder="studio.local" autoCapitalize="none" keyboardType="url" autoFocus={!initial} testID="ssh-alias" />
					<If when={pasted()}>
						<Button variant="secondary" size="sm" onPress={split} class="self-start" testID="ssh-split">{t("ssh.split")}</Button>
					</If>
					<TextField label={t("ssh.user")} value={user()} onChange={(v) => { user.set(v); error.set(null); }} placeholder={t("ssh.userPlaceholder")} autoCapitalize="none" testID="ssh-user" />
					<TextField label={t("common.port")} value={port()} onChange={(v) => { port.set(v); error.set(null); }} placeholder="22" autoCapitalize="none" testID="ssh-port" />
				</View>
			</Group>
			<Group title={t("ssh.key")} note={t("ssh.keyNote")}>
				<View class={`gap-3 ${pad}`}>
					<Text class={`select-text font-mono ${pointer ? "text-xs" : "text-[13px]"} leading-snug text-foreground`} testID="ssh-key">{ours() ?? t("ssh.keyLoading")}</Text>
					<Button variant="secondary" size="sm" disabled={ours() === null} onPress={() => void Clipboard.writeText(ours() ?? "").then(() => toast(t("ssh.copied")))} class="self-start" testID="ssh-copy">{t("ssh.copy")}</Button>
				</View>
			</Group>
			<Group title={t("ssh.fingerprint")} note={t("ssh.fingerprintNote")}>
				<View class={`gap-3 ${pad}`}>
					<Text class={`select-text ${shown() ? "font-mono text-foreground" : "text-muted-foreground"} ${pointer ? "text-xs" : "text-[13px]"} leading-snug`} testID="ssh-fingerprint">{shown() ?? t("ssh.notLooked")}</Text>
					<Button variant="secondary" size="sm" loading={looking()} onPress={() => void look()} class="self-start" testID="ssh-look">{t(shown() ? "ssh.lookAgain" : "ssh.look")}</Button>
				</View>
			</Group>
			</If>
			<Group title={t("ssh.policy")} note={t("ssh.policyNote")}>
				<View class={pad}>
					<Segmented label={t("ssh.policy")} options={[...(shared && !shared.readOnly ? [] : [{ value: "read" as const, label: t("policy.read") }]), { value: "allow", label: t("policy.allow") }, { value: "ask", label: t("policy.ask") }, { value: "review", label: t("policy.review") }]} value={policy()} onChange={policy.set} />
				</View>
			</Group>
			<BotsAllowed value={bots()} onChange={bots.set} />
			<If when={saved()}>
				<Group title={t("ssh.connection")}>
					<Row
						first
						title={t("ssh.test")}
						detail={hostText(say(tested()?.message)) || t("ssh.testDetail")}
						action={testing() ? undefined : tested() ? <StatusDot tone={tested()!.ok ? "success" : "destructive"} /> : undefined}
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
				<Button size="sm" loading={busy()} onPress={() => void save()} testID="ssh-save">{t("common.save")}</Button>
				<Button variant="secondary" size="sm" onPress={done}>{initial ? t("common.done") : t("common.cancel")}</Button>
				<View class="flex-1" />
				<If when={initial && !shared}>
					<Button variant="destructive" size="sm" onPress={() => void remove()} testID="ssh-remove">{t("ssh.removeButton")}</Button>
				</If>
			</View>
		</Page>
	);
}
