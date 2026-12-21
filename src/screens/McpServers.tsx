// Settings → MCP Servers (capabilities.md "MCP servers", DESIGN.md "Setup and editing tools"): the servers, and an
// editor per server. Each editor owns a draft; the assistant owns the saved list. Save asks for device authentication
// and waits for the assistant; a token goes from the native secure field straight to this device's Keychain.

import { AlertDialog } from "nsh/base";
import { platform, signal, Text, View } from "nsh";
import { approveProgram, confirmedFor, currentDevice, DEFAULT_BOT, deviceState, type McpServer, requestFor } from "../agent";
import { Page } from "../components/Page";
import { back, push } from "../nav";
import { Badge, Button, Disclosure, Field, Group, KeyField, type KeyFieldControl, Menu, MenuItem, pointer, Row, Segmented, StatusDot, Switch, TextArea, toast, toastError } from "../ui";

type Editing = { id?: string; kind: "http" | "stdio" };

/** The editor open in the Mac's Settings window, which has no page stack of its own. */
export const mcpEditing = signal<Editing | null>(null);

const servers = () => deviceState()?.mcp ?? [];
const isMac = () => currentDevice()?.kind === "mac";

function open(editing: Editing) {
	if (platform.desktop) mcpEditing.set(editing);
	else push({ name: "mcp-server", ...editing });
}

const tools = (n: number) => `${n} ${n === 1 ? "tool" : "tools"}`;

/** A server's state in a few words, with its tone. */
export function mcpStatus(s: McpServer): { tone: "success" | "warning" | "destructive" | "muted"; label: string } {
	switch (s.status) {
		case "online":
			return { tone: "success", label: `Connected · ${tools(s.toolCount)}` };
		case "connecting":
			return { tone: "muted", label: "Connecting…" };
		case "offline":
			return { tone: "warning", label: s.toolCount > 0 ? `Offline · ${tools(s.toolCount)} saved` : "Offline" };
		case "refused":
			return { tone: "destructive", label: "The server refused the token" };
		case "off":
			return { tone: "muted", label: "Off" };
		case "needs-key":
			return { tone: "warning", label: "Needs the Amap key" };
		case "skipped":
			return { tone: "warning", label: "Tools skipped" };
		case "not-here":
			return { tone: "muted", label: "Runs only on the Mac" };
	}
}

const unavailable = (s: McpServer) => s.enabled && (s.status === "offline" || s.status === "refused" || s.status === "skipped");

/** The page: the list, or on the Mac the editor in its place. */
export function McpPage() {
	return (
		<If when={platform.desktop && mcpEditing()} else={<McpList />}>
			<McpEditor {...mcpEditing()!} onDone={() => mcpEditing.set(null)} />
		</If>
	);
}

function McpList() {
	const reconnecting = signal(false);
	const reconnect = async () => {
		reconnecting.set(true);
		try {
			await requestFor(DEFAULT_BOT, "mcp-reconnect", {});
		} catch (e) {
			toastError("Couldn't reconnect", e instanceof Error ? e.message : String(e));
		} finally {
			reconnecting.set(false);
		}
	};
	const addTrigger = (
		<View role="button" accessibilityLabel="Add MCP Server" testID="add-mcp" class="min-h-10 flex-row items-center gap-3 border-t border-hairline px-3 py-1.5 hover:bg-hover active:bg-pressed">
			<Text class="flex-1 text-[13px] text-primary">Add MCP Server</Text>
		</View>
	);
	return (
		<Page title="MCP Servers" grouped>
			<Group title="Servers" note="Each server's tools go to your bots through its policy. Tokens stay in this device's Keychain; turn a server on for a bot in Settings → Bots.">
				<Each of={servers()} key={(s) => s.id}>
					{(s, i) => (
						<Row
							first={i() === 0}
							title={s().name}
							detail={[s().builtin ? "Built in" : s().kind === "stdio" ? s().command ?? "" : s().url ?? "", mcpStatus(s()).label].filter(Boolean).join(" · ")}
							icon={s().kind === "stdio" ? "terminal" : "plug"}
							iconTone={s().status === "online" ? "success" : "muted"}
							action={unavailable(s()) ? <Badge label={s().status === "refused" ? "Refused" : "Offline"} /> : undefined}
							chevron
							onPress={() => open({ id: s().id, kind: s().kind })}
							testID={`mcp-${s().id}`}
						/>
					)}
				</Each>
				<If
					when={isMac()}
					else={<Row first={servers().length === 0} title="Add MCP Server" icon="plus" iconTone="primary" onPress={() => open({ kind: "http" })} testID="add-mcp" />}
				>
					<Menu align="start" placement="bottom" trigger={addTrigger}>
						<MenuItem label="Remote Server" icon="globe" onSelect={() => open({ kind: "http" })} testID="add-mcp-http" />
						<MenuItem label="Local Program" icon="terminal" onSelect={() => open({ kind: "stdio" })} testID="add-mcp-stdio" />
					</Menu>
				</If>
			</Group>
			<If when={servers().some(unavailable)}>
				<View class="items-start">
					<Button label="Reconnect Unavailable Servers" size="sm" loading={reconnecting()} onPress={() => void reconnect()} testID="mcp-reconnect" />
				</View>
			</If>
		</Page>
	);
}

/** One server's editor (a new one without `id`). Back discards the draft. */
export function McpEditor(props: Editing & { onDone?: () => void }) {
	const saved = () => servers().find((s) => s.id === props.id);
	const initial = saved();
	const id = props.id ?? newId();
	const kind = initial?.kind ?? props.kind;
	const builtin = initial?.builtin !== null && initial?.builtin !== undefined;
	const name = signal(initial?.name ?? "");
	const url = signal(initial?.url ?? "");
	const command = signal(initial?.command ?? "");
	const args = signal((initial?.args ?? []).join("\n"));
	const keys = signal(Object.entries(initial?.env ?? {}).map(([k, v]) => `${k}=${v}`).join("\n"));
	const description = signal(initial?.description ?? "");
	const policy = signal<"allow" | "ask" | "review">(initial?.policy ?? "ask");
	const enabled = signal(initial?.enabled ?? true);
	const busy = signal(false);
	const error = signal<string | null>(null);
	const tokenError = signal<string | null>(null);
	let token: KeyFieldControl | undefined;
	let tokenWait: { resolve: () => void; reject: (e: Error) => void } | undefined;
	const done = () => (props.onDone ? props.onDone() : back());
	const origin = () => {
		try {
			const u = new URL(url().trim());
			return u.protocol === "http:" || u.protocol === "https:" ? `${u.protocol}//${u.host}` : "";
		} catch {
			return "";
		}
	};
	const plainHttp = () => kind === "http" && url().trim().startsWith("http:");
	const program = () => ({
		command: command().trim(),
		args: args().split("\n").map((a) => a.trim()).filter(Boolean),
		env: Object.fromEntries(
			keys()
				.split("\n")
				.map((line) => line.trim())
				.filter(Boolean)
				.map((line) => [line.slice(0, line.indexOf("=") < 0 ? line.length : line.indexOf("=")).trim(), line.indexOf("=") < 0 ? "" : line.slice(line.indexOf("=") + 1).trim()]),
		),
	});
	const save = async () => {
		if (busy()) return;
		error.set(null);
		tokenError.set(null);
		if (!builtin && !name().trim()) return error.set("Give the server a name.");
		if (kind === "http" && !builtin && !origin()) return error.set("Enter the server's full address, starting with https://.");
		if (kind === "stdio" && !command().trim().startsWith("/")) return error.set("Enter the absolute path to the program, starting with /.");
		busy.set(true);
		try {
			const server = builtin
				? { id, policy: policy(), enabled: enabled() }
				: { id, kind, name: name(), description: description(), policy: policy(), enabled: enabled(), ...(kind === "http" ? { url: url() } : program()) };
			const reason = initial ? `Change ${initial.name}` : `Add ${name().trim() || "an MCP server"}`;
			const reply = await confirmedFor<{ id: string }>(DEFAULT_BOT, "mcp-save", { op: initial ? "edit" : "create", server }, reason);
			if (reply === undefined) return;
			// The token, when one was typed, goes from the field to the Keychain, bound to this address.
			if (kind === "http" && !builtin && token?.filled()) {
				await new Promise<void>((resolve, reject) => {
					tokenWait = { resolve, reject };
					token!.save();
				});
			}
			if (kind === "stdio") await approveProgram(id, program());
			toast({ title: initial ? `${name().trim() || initial.name} saved` : `${name().trim()} added`, description: "Its tools are found in a moment." });
			done();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const remove = async () => {
		if (!initial) return;
		const { action } = await AlertDialog.show({
			title: `Remove ${initial.name}?`,
			description: kind === "stdio" ? `${initial.command} stops running as an MCP server, and your bots lose its tools.` : `Your bots lose its tools, and its token is deleted from this device's Keychain.`,
			actions: [
				{ id: "cancel", label: "Cancel", role: "cancel" },
				{ id: "remove", label: "Remove Server", role: "destructive" },
			],
		});
		if (action !== "remove") return;
		busy.set(true);
		try {
			const reply = await confirmedFor(DEFAULT_BOT, "mcp-save", { op: "remove", server: { id } }, `Remove ${initial.name}`);
			if (reply === undefined) return;
			toast({ title: `${initial.name} removed` });
			done();
		} catch (e) {
			toastError(`${initial.name} wasn't removed`, e instanceof Error ? e.message : String(e));
		} finally {
			busy.set(false);
		}
	};
	const title = initial ? initial.name : kind === "stdio" ? "New Local Program" : "New MCP Server";
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={title} grouped onBack={props.onDone} testID="mcp-editor">
			<If when={saved()}>
				<Group title="Status">
					<Row first title={mcpStatus(saved()!).label} detail={saved()!.error ?? undefined} action={<StatusDot tone={mcpStatus(saved()!).tone} label="" />} />
				</Group>
			</If>
			<If
				when={!builtin}
				else={
					<Group title="Server" note="The built-in Amap server uses your Amap key, which the host sends only to Amap's own addresses.">
						<Row first title="Amap" detail="https://mcp.amap.com/mcp" icon="map" />
					</Group>
				}
			>
				<Group title={kind === "stdio" ? "Program" : "Server"} note={kind === "stdio" ? "Approved programs run with your Mac account's permissions. Keep secrets out of arguments; set key references as NAME=pi-host-key:service." : "Keep credentials out of addresses and descriptions."}>
					<View class={`gap-3 ${pad}`}>
						<Field label="Name" value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder={kind === "stdio" ? "Files" : "Home Assistant"} autoCapitalize="sentences" returnKeyType="next" autoFocus={!initial} testID="mcp-name" />
						<If when={kind === "http"}>
							<Field label="Address" value={url()} onChange={(v) => { url.set(v); error.set(null); }} placeholder="https://example.com/mcp" keyboardType="url" autoCapitalize="none" autoComplete="url" returnKeyType="next" help={plainHttp() ? "Plain HTTP: the token travels unencrypted on your network." : undefined} testID="mcp-url" />
						</If>
						<If when={kind === "stdio"}>
							<Field label="Program" value={command()} onChange={(v) => { command.set(v); error.set(null); }} placeholder="/opt/homebrew/bin/mcp-server" autoCapitalize="none" testID="mcp-command" />
							<TextArea label="Arguments, one per line" variant="field" value={args()} onChange={args.set} placeholder="--root\n/Users/me/Projects" testID="mcp-args" />
							<TextArea label="Key references, one per line" variant="field" value={keys()} onChange={keys.set} placeholder="API_KEY=pi-host-key:amap" testID="mcp-keys" />
						</If>
						<Field label="Description" value={description()} onChange={description.set} placeholder="What its tools are for" autoCapitalize="sentences" testID="mcp-description" />
					</View>
				</Group>
				<If when={kind === "http"}>
					<Group title="Authorization" note="A bare token is sent as Bearer <token>; include a scheme yourself (Token …) if the server wants another. It's saved in this device's Keychain and never shown again; to change the address, enter the token again.">
						<View class={pad}>
							<KeyField
								service={`mcp-${id}`}
								origin={origin()}
								label="Token"
								placeholder={saved()?.hasToken ? "Saved. Paste a new token to replace it" : "Paste the server's token, if it needs one"}
								error={tokenError()}
								returnKeyType="done"
								onFilledChange={() => tokenError.set(null)}
								onSubmit={() => void save()}
								onSaved={() => {
									tokenWait?.resolve();
									tokenWait = undefined;
								}}
								onFailed={(message) => {
									tokenError.set(message);
									tokenWait?.reject(new Error(`The server was saved, but not its token: ${message}`));
									tokenWait = undefined;
								}}
								control={(c) => (token = c)}
								testID="mcp-token"
							/>
						</View>
					</Group>
				</If>
			</If>
			<Group title="Write Policy" note="Tools that only read run without asking. For the others: Allow runs them in conversations you start, Ask shows each call for approval, and Review asks unless the call clearly matches your request.">
				<View class={`gap-3 ${pad}`}>
					<Segmented label="Write policy" options={[{ value: "allow", label: "Allow" }, { value: "ask", label: "Ask" }, { value: "review", label: "Review" }]} value={policy()} onChange={policy.set} />
				</View>
				<If when={initial}>
					<Row title="On" detail="Turned off, its tools are unavailable to every bot" action={<Switch hideLabel label="On" checked={enabled()} onChange={enabled.set} testID="mcp-enabled" />} />
				</If>
			</Group>
			<If when={(saved()?.tools.length ?? 0) > 0}>
				<Group>
					<View class={pad}>
						<Disclosure title={tools(saved()!.tools.length)} detail="Read tools run without asking" testID="mcp-tools">
							<View class="gap-1.5 pt-2">
								<Each of={saved()!.tools} key={(t) => t.name}>
									{(t) => (
										<View class="flex-row items-center gap-2">
											<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-[15px]"} text-foreground`}>{t().title ?? t().name}</Text>
											<Badge label={t().readOnly ? "Read" : "Write"} tone={t().readOnly ? "neutral" : "primary"} />
										</View>
									)}
								</Each>
							</View>
						</Disclosure>
					</View>
				</Group>
			</If>
			<If when={error()}>
				<Text class="px-1 text-[13px] text-destructive" testID="mcp-error">{error()}</Text>
			</If>
			<View class="flex-row items-center gap-2">
				<Button label={initial ? "Save" : "Add Server"} variant="primary" size="sm" loading={busy()} onPress={() => void save()} testID="mcp-save" />
				<Button label="Cancel" size="sm" onPress={done} />
				<View class="flex-1" />
				<If when={initial && !builtin}>
					<Button label="Remove Server…" variant="danger" size="sm" onPress={() => void remove()} testID="mcp-remove" />
				</If>
			</View>
		</Page>
	);
}

/** A new server's ID: lowercase letters and digits, unique on this device. */
function newId(): string {
	return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`.slice(0, 16);
}
