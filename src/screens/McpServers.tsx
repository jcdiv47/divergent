// Settings → MCP Servers (capabilities.md "MCP servers", DESIGN.md "Setup and editing tools"): the servers, and an
// editor per server. Each editor owns a draft; the assistant owns the saved list. Save asks for device authentication
// and waits for the assistant; a token goes from the native secure field straight to this device's Keychain.

import { AlertDialog } from "nsh/base";
import { platform, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { approveProgram, confirmedFor, currentDevice, DEVICE, deviceState, keyStoreName, type McpServer, requestFor } from "../agent";
import { errorText, hostText } from "../errors";
import { BotsAllowed, onlyFor } from "../components/BotsAllowed";
import { Page } from "../components/Page";
import { plural } from "../language";
import { back, push } from "../nav";
import { say } from "../said";
import { Badge, Button, Disclosure, Field, Group, KeyField, type KeyFieldControl, Icon, Menu, MenuItem, pointer, Row, Segmented, StatusDot, Switch, TextArea, toast, toastError, transition } from "../ui";

type Editing = { id?: string; kind: "http" | "stdio" };

/** The editor open in the Mac's Settings window, which has no page stack of its own. */
export const mcpEditing = signal<Editing | null>(null);

const servers = () => deviceState()?.mcp ?? [];
const isMac = () => currentDevice()?.kind === "mac";

function open(editing: Editing) {
	if (platform.desktop) mcpEditing.set(editing);
	else push({ name: "mcp-server", ...editing });
}

const tools = (n: number) => t(`mcp.tools.${plural(n)}`, { count: n });

/** A server's state in a few words, with its tone. */
export function mcpStatus(s: McpServer): { tone: "success" | "warning" | "destructive" | "muted"; label: string } {
	switch (s.status) {
		case "online":
			return { tone: "success", label: t("mcp.status.connected", { tools: tools(s.toolCount) }) };
		case "connecting":
			return { tone: "muted", label: t("common.connecting") };
		case "offline":
			return { tone: "warning", label: s.toolCount > 0 ? t("mcp.status.offlineSaved", { tools: tools(s.toolCount) }) : t("mcp.status.offline") };
		case "refused":
			return { tone: "destructive", label: t("mcp.status.refused") };
		case "off":
			return { tone: "muted", label: t("common.off") };
		case "needs-key":
			return { tone: "warning", label: t("mcp.status.needsAmap") };
		case "skipped":
			return { tone: "warning", label: t("mcp.status.skipped") };
		case "not-here":
			return { tone: "muted", label: t("mcp.status.notHere") };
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
			await requestFor(DEVICE, "mcp-reconnect", {});
		} catch (e) {
			toastError(t("mcp.reconnectFailed"), errorText(e));
		} finally {
			reconnecting.set(false);
		}
	};
	const addTrigger = (
		<View role="button" accessibilityLabel={t("mcp.add")} testID="add-mcp" class={`min-h-10 flex-row items-center gap-3 border-t border-hairline px-3 py-1.5 hover:bg-hover active:bg-pressed ${transition.wash}`}>
			<View class="w-5 items-center"><Icon name="plus" size={16} tone="primary" /></View>
			<Text class="flex-1 text-[13px] text-foreground">{t("mcp.add")}</Text>
		</View>
	);
	return (
		<Page title={t("settings.category.mcp")} grouped>
			<Group title={t("mcp.servers")} note={t("mcp.serversNote", { store: keyStoreName() })}>
				<Each of={servers()} key={(s) => s.id}>
					{(s, i) => (
						<Row
							first={i() === 0}
							title={s().name}
							detail={[s().builtin ? t("mcp.builtIn") : s().kind === "stdio" ? s().command ?? "" : s().url ?? "", mcpStatus(s()).label, onlyFor(s().bots)].filter(Boolean).join(" · ")}
							icon={s().kind === "stdio" ? "terminal" : "plug"}
							iconTone={s().status === "online" ? "success" : "muted"}
							action={unavailable(s()) ? <Badge label={s().status === "refused" ? t("mcp.refusedBadge") : t("mcp.status.offline")} /> : undefined}
							chevron
							onPress={() => open({ id: s().id, kind: s().kind })}
							testID={`mcp-${s().id}`}
						/>
					)}
				</Each>
				<If
					when={isMac()}
					else={<Row first={servers().length === 0} title={t("mcp.add")} icon="plus" iconTone="primary" onPress={() => open({ kind: "http" })} testID="add-mcp" />}
				>
					<Menu align="start" placement="bottom" trigger={addTrigger}>
						<MenuItem label={t("mcp.remote")} icon="globe" onSelect={() => open({ kind: "http" })} testID="add-mcp-http" />
						<MenuItem label={t("mcp.local")} icon="terminal" onSelect={() => open({ kind: "stdio" })} testID="add-mcp-stdio" />
					</Menu>
				</If>
			</Group>
			<If when={servers().some(unavailable)}>
				<View class="items-start">
					<Button label={t("mcp.reconnect")} size="sm" loading={reconnecting()} onPress={() => void reconnect()} testID="mcp-reconnect" />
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
	const bots = signal(initial?.bots ?? null);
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
		if (!builtin && !name().trim()) return error.set(t("mcp.error.name"));
		if (kind === "http" && !builtin && !origin()) return error.set(t("mcp.error.address"));
		if (kind === "stdio" && !command().trim().startsWith("/")) return error.set(t("mcp.error.path"));
		busy.set(true);
		try {
			const server = builtin
				? { id, policy: policy(), enabled: enabled(), bots: bots() }
				: { id, kind, name: name(), description: description(), policy: policy(), enabled: enabled(), bots: bots(), ...(kind === "http" ? { url: url() } : program()) };
			const reason = initial ? t("auth.change", { name: initial.name }) : t("auth.add", { name: name().trim() || t("mcp.aServer") });
			const reply = await confirmedFor<{ id: string }>(DEVICE, "mcp-save", { op: initial ? "edit" : "create", server }, reason);
			if (reply === undefined) return;
			// The token, when one was typed, goes from the field to the Keychain, bound to this address.
			if (kind === "http" && !builtin && token?.filled()) {
				await new Promise<void>((resolve, reject) => {
					tokenWait = { resolve, reject };
					token!.save();
				});
			}
			if (kind === "stdio") await approveProgram(id, program());
			toast({ title: initial ? t("mcp.saved", { name: name().trim() || initial.name }) : t("mcp.added", { name: name().trim() }), description: t("mcp.savedDetail") });
			done();
		} catch (e) {
			error.set(errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const remove = async () => {
		if (!initial) return;
		const { action } = await AlertDialog.show({
			title: t("mcp.removeTitle", { name: initial.name }),
			description: kind === "stdio" ? t("mcp.removeLocal", { command: initial.command ?? "" }) : t("mcp.removeRemote", { store: keyStoreName() }),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "remove", label: t("mcp.remove"), role: "destructive" },
			],
		});
		if (action !== "remove") return;
		busy.set(true);
		try {
			const reply = await confirmedFor(DEVICE, "mcp-save", { op: "remove", server: { id } }, t("auth.remove", { name: initial.name }));
			if (reply === undefined) return;
			toast({ title: t("mcp.removed", { name: initial.name }) });
			done();
		} catch (e) {
			toastError(t("mcp.removeFailed", { name: initial.name }), errorText(e));
		} finally {
			busy.set(false);
		}
	};
	const title = () => (initial ? initial.name : kind === "stdio" ? t("mcp.newLocal") : t("mcp.newRemote"));
	const pad = pointer ? "p-3" : "p-4";
	return (
		<Page title={title()} grouped onBack={props.onDone} testID="mcp-editor">
			<If when={saved()}>
				<Group title={t("mcp.statusTitle")}>
					<Row first title={mcpStatus(saved()!).label} detail={hostText(say(saved()!.error)) || undefined} action={<StatusDot tone={mcpStatus(saved()!).tone} label="" />} />
				</Group>
			</If>
			<If
				when={!builtin}
				else={
					<Group title={t("mcp.server")} note={t("mcp.amapNote")}>
						<Row first title="Amap" detail="https://mcp.amap.com/mcp" icon="map" />
					</Group>
				}
			>
				<Group title={kind === "stdio" ? t("mcp.program") : t("mcp.server")} note={kind === "stdio" ? t("mcp.programNote") : t("mcp.serverNote")}>
					<View class={`gap-3 ${pad}`}>
						<Field label={t("common.name")} value={name()} onChange={(v) => { name.set(v); error.set(null); }} placeholder={kind === "stdio" ? t("mcp.filesPlaceholder") : "Home Assistant"} autoCapitalize="sentences" returnKeyType="next" autoFocus={!initial} testID="mcp-name" />
						<If when={kind === "http"}>
							<Field label={t("common.address")} value={url()} onChange={(v) => { url.set(v); error.set(null); }} placeholder="https://example.com/mcp" keyboardType="url" autoCapitalize="none" autoComplete="url" returnKeyType="next" help={plainHttp() ? t("mcp.plainHttp") : undefined} testID="mcp-url" />
						</If>
						<If when={kind === "stdio"}>
							<Field label={t("mcp.program")} value={command()} onChange={(v) => { command.set(v); error.set(null); }} placeholder="/opt/homebrew/bin/mcp-server" autoCapitalize="none" testID="mcp-command" />
							<TextArea label={t("mcp.args")} variant="field" value={args()} onChange={args.set} placeholder="--root\n/Users/me/Projects" testID="mcp-args" />
							<TextArea label={t("mcp.keyRefs")} variant="field" value={keys()} onChange={keys.set} placeholder="API_KEY=pi-host-key:amap" testID="mcp-keys" />
						</If>
						<Field label={t("common.description")} value={description()} onChange={description.set} placeholder={t("mcp.descriptionPlaceholder")} autoCapitalize="sentences" testID="mcp-description" />
					</View>
				</Group>
				<If when={kind === "http"}>
					<Group title={t("mcp.authorization")} note={t("mcp.authorizationNote", { store: keyStoreName() })}>
						<View class={pad}>
							<KeyField
								service={`mcp-${id}`}
								origin={origin()}
								label={t("mcp.token")}
								placeholder={saved()?.hasToken ? t("mcp.tokenSaved") : t("mcp.tokenPlaceholder")}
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
									tokenWait?.reject(new Error(t("mcp.tokenFailed", { message })));
									tokenWait = undefined;
								}}
								control={(c) => (token = c)}
								testID="mcp-token"
							/>
						</View>
					</Group>
				</If>
			</If>
			<Group title={t("mcp.policy")} note={t("mcp.policyNote")}>
				<View class={`gap-3 ${pad}`}>
					<Segmented label={t("mcp.policyLabel")} options={[{ value: "allow", label: t("policy.allow") }, { value: "ask", label: t("policy.ask") }, { value: "review", label: t("policy.review") }]} value={policy()} onChange={policy.set} />
				</View>
				<If when={initial}>
					<Row title={t("mcp.on")} detail={t("mcp.onDetail")} action={<Switch hideLabel label={t("mcp.on")} checked={enabled()} onChange={enabled.set} testID="mcp-enabled" />} />
				</If>
			</Group>
			<BotsAllowed value={bots()} onChange={bots.set} />
			<If when={(saved()?.tools.length ?? 0) > 0}>
				<Group>
					<View class={pad}>
						<Disclosure title={tools(saved()!.tools.length)} detail={t("mcp.readTools")} testID="mcp-tools">
							<View class="gap-1.5 pt-2">
								<Each of={saved()!.tools} key={(t) => t.name}>
									{(tool) => (
										<View class="flex-row items-center gap-2">
											<Text class={`flex-1 ${pointer ? "text-[13px]" : "text-[15px]"} text-foreground`}>{tool().title ?? tool().name}</Text>
											<Badge label={tool().readOnly ? t("mcp.read") : t("mcp.write")} tone={tool().readOnly ? "neutral" : "primary"} />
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
				<Button label={initial ? t("common.save") : t("mcp.addServer")} variant="primary" size="sm" loading={busy()} onPress={() => void save()} testID="mcp-save" />
				<Button label={t("common.cancel")} size="sm" onPress={done} />
				<View class="flex-1" />
				<If when={initial && !builtin}>
					<Button label={t("mcp.removeButton")} variant="danger" size="sm" onPress={() => void remove()} testID="mcp-remove" />
				</If>
			</View>
		</Page>
	);
}

/** A new server's ID: lowercase letters and digits, unique on this device. */
function newId(): string {
	return `${Date.now().toString(36)}${Math.random().toString(36).slice(2, 8)}`.slice(0, 16);
}
