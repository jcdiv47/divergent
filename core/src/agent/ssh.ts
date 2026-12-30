// SSH hosts, reached from the server (capabilities.md "SSH hosts"): the hosts you add in Settings, `ssh_exec` and `ssh_job` as
// detached jobs on the host, and the workspace tools (`ssh_read`, `ssh_edit`, `ssh_bash`, `ssh_worktree`) in an
// existing `~/Divergent` there. A host is reached only as it was saved, and only if it shows the key that was trusted; the
// trust rules for these tools (host policy, always ask, a run you started) are in the gate.

import { defineDoc, defineTool, type ToolRegistration } from "@earendil-works/pi-durable";
import { num, obj, opt, str } from "@earendil-works/pi-schema";
import { native } from "../host/native.ts";
import { env } from "./env.ts";
import { RoleDoc, type RoleState } from "./state.ts";
import { type Choice, isShared, limitedTo, serves, type SharedConnection } from "./connections.ts";
import { fence } from "./tools.ts";
import { shortId } from "./vault.ts";
import { english, refuse, said, saidOf, type Said } from "./said.ts";

export type SshPolicy = "read" | "allow" | "ask" | "review";

export type SshHost = {
	id: string;
	/** Its address, which is also what tools call it. */
	alias: string;
	user: string;
	port?: number;
	/** The key it has to show, `ssh-ed25519 AAAA…`, and that key's fingerprint. */
	hostKey: string;
	fingerprint: string;
	policy: SshPolicy;
	/** The bots that may use it, when it is limited to some; absent: every bot. */
	bots?: string[];
	createdAt: number;
	/** Bumped by every save: a call approved under an earlier revision isn't sent. */
	rev: number;
	/** Shared by the administrator: whether its account can only read, as they say. Not in the person's own list. */
	shared?: { readOnly: boolean };
};

export type SshState = { hosts: SshHost[]; prefixes: Record<string, string>; choices?: Record<string, Choice<SshPolicy>>; [key: string]: any };

export const SshDoc = defineDoc<SshState>({
	kind: "app.ssh",
	version: 1,
	scope: "session",
	initial: () => ({ hosts: [], prefixes: {} }),
	checkpointWhen: () => false,
});

/** The workspace tools: always ask, only in a run the user started (trust.md "Always ask"). */
export const SSH_WORKSPACE = new Set(["ssh_read", "ssh_edit", "ssh_bash", "ssh_worktree"]);
export const SSH_TOOLS = new Set(["ssh_exec", "ssh_job", ...SSH_WORKSPACE]);

const OUTPUT_LIMIT = 16 * 1024;
const FILE_LIMIT = 16 * 1024;

export type SshResult = { code: number | null; stdout: string; stderr: string; timedOut: boolean };

/** The space's public key, and what a host shows. */
export type SshLook = { publicKey: string; hostKey?: string; fingerprint?: string };

const waiting = new Map<number, (result: object) => void>();
let nextHandle = 1;

/** Dispatches `__piHost.sshResult`. */
export function sshResult(handle: number, json: string): void {
	const settle = waiting.get(handle);
	waiting.delete(handle);
	settle?.(JSON.parse(json));
}

function asked<T extends object>(ask: (handle: number) => void): Promise<T> {
	return new Promise((resolve, reject) => {
		const handle = nextHandle++;
		waiting.set(handle, (result) => ("error" in result ? reject(new Error(String(result.error))) : resolve(result as T)));
		ask(handle);
	});
}

type Reached = Pick<SshHost, "alias"> & Partial<Pick<SshHost, "id" | "user" | "port" | "hostKey" | "shared">>;
/** A shared host is reached by its ID: the host knows the rest, and its key. */
const spec = ({ id, alias, user, port, hostKey, shared }: Reached) => JSON.stringify({ alias, user, port, hostKey, ...(shared ? { shared: id } : {}) });

/** Runs `script` with `sh -s` on a host. */
export function runOnHost(host: Reached, script: string, timeoutMs: number): Promise<SshResult> {
	return asked((handle) => native.sshRun(handle, spec(host), script, timeoutMs));
}

/** A line ssh prints when it refuses: the user's next step in words. */
function sshFailure(result: SshResult, alias: string): Said | undefined {
	if (result.timedOut) return said("ssh.timedOut", { host: alias });
	if (result.code !== 255) return undefined;
	const err = result.stderr;
	if (/Host key verification failed|REMOTE HOST IDENTIFICATION HAS CHANGED|No .* host key is known/i.test(err))
		return said("ssh.hostKey", { host: alias });
	if (/Permission denied/i.test(err)) return said("ssh.refused", { host: alias });
	if (/Could not resolve hostname/i.test(err)) return said("ssh.notFound", { host: alias });
	if (/Connection refused|timed out|No route to host|Network is unreachable/i.test(err)) return said("ssh.unreachable", { host: alias, error: err.trim().split("\n").pop() ?? "" });
	return said("ssh.failed", { error: err.trim().split("\n").pop() ?? "unknown error" });
}

/** A here-document delimiter that doesn't occur in `body`. */
function delimiter(body: string): string {
	let d = "";
	do d = `DIVERGENT_${shortId()}${shortId()}`.toUpperCase();
	while (body.includes(d));
	return d;
}

const shellQuote = (text: string) => `'${text.replace(/'/g, `'\\''`)}'`;

/**
 * The detached job: started once (the job's folder is its lock, so a rerun reattaches), then waited on for up to
 * `wait` seconds. Prints `DIVERGENT-JOB done <code>` or `DIVERGENT-JOB running` (or `missing`), then the output's tail.
 */
function jobScript(job: string, command: string | undefined, wait: number, cwd: "home" | "workspace"): string {
	const lines = ["set -u", "umask 077", `d="$HOME/.cache/pi-durable/ssh/${job}"`];
	if (command !== undefined) {
		const eof = delimiter(command);
		const dir = cwd === "workspace" ? `"$HOME/Divergent"` : `"$HOME"`;
		if (cwd === "workspace") lines.push(`[ -d "$HOME/Divergent" ] || { echo "DIVERGENT-ERR There is no ~/Divergent folder on this host."; exit 0; }`);
		lines.push(
			`mkdir -p "$HOME/.cache/pi-durable/ssh" || exit 90`,
			`if mkdir "$d" 2>/dev/null; then`,
			`cat > "$d/cmd" <<'${eof}'`,
			command,
			eof,
			`( cd ${dir} && sh "$d/cmd" > "$d/out" 2>&1 < /dev/null; echo $? > "$d/exit.tmp"; mv "$d/exit.tmp" "$d/exit" ) > /dev/null 2>&1 < /dev/null &`,
			`fi`,
		);
	}
	lines.push(
		`[ -d "$d" ] || { echo "DIVERGENT-JOB missing"; exit 0; }`,
		`i=0`,
		`while [ ! -f "$d/exit" ] && [ "$i" -lt ${Math.max(0, Math.floor(wait))} ]; do sleep 1; i=$((i+1)); done`,
		`if [ -f "$d/exit" ]; then echo "DIVERGENT-JOB done $(cat "$d/exit")"; else echo "DIVERGENT-JOB running"; fi`,
		`tail -c ${OUTPUT_LIMIT} "$d/out" 2>/dev/null`,
	);
	return `${lines.join("\n")}\n`;
}

type JobOutcome = { state: "done" | "running" | "missing" | "error"; code?: number; output: string };

function parseJob(stdout: string): JobOutcome {
	const newline = stdout.indexOf("\n");
	const head = newline < 0 ? stdout : stdout.slice(0, newline);
	const output = newline < 0 ? "" : stdout.slice(newline + 1);
	if (head.startsWith("DIVERGENT-ERR ")) return { state: "error", output: head.slice("DIVERGENT-ERR ".length) };
	const m = /^DIVERGENT-JOB (done|running|missing)(?: (\d+))?/.exec(head);
	if (m === null) return { state: "error", output: stdout.slice(0, 2000) };
	return { state: m[1] as JobOutcome["state"], ...(m[2] !== undefined ? { code: Number(m[2]) } : {}), output };
}

// The remote file helper: isolated Python 3.8+ on POSIX. It walks from ~/Divergent one folder at a time without
// following links and works only on a regular UTF-8 file of the login's, with a single link, of at most 16 KiB. An
// edit replaces one unique passage and saves atomically, keeping the file's permission bits.
const FILE_HELPER = `
import json, os, stat, sys
a = json.loads(sys.stdin.readline())
def out(v):
    sys.stdout.write(json.dumps(v)); sys.exit(0)
try:
    base = os.open(os.path.expanduser("~/Divergent"), os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
except OSError:
    out({"error": "There is no ~/Divergent folder on this host."})
parts = [p for p in a["path"].split("/") if p not in ("", ".")]
if not parts or ".." in parts or a["path"].startswith("/"):
    out({"error": "Use a path inside ~/Divergent, without .. or a leading /."})
fd = base
try:
    for p in parts[:-1]:
        n = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=fd); os.close(fd); fd = n
    name = parts[-1]
    f = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd)
except OSError as e:
    out({"error": "Not found or not allowed: %s" % e.strerror})
st = os.fstat(f)
if not stat.S_ISREG(st.st_mode): out({"error": "That isn't a regular file."})
if st.st_nlink != 1: out({"error": "That file has more than one link."})
if st.st_uid != os.getuid(): out({"error": "That file belongs to another account."})
if st.st_size > ${FILE_LIMIT}: out({"error": "That file is larger than 16 KiB."})
raw = os.read(f, ${FILE_LIMIT} + 1); os.close(f)
try:
    text = raw.decode("utf-8")
except UnicodeDecodeError:
    out({"error": "That file isn't UTF-8 text."})
if a["op"] == "read":
    out({"text": text})
old, new = a["old"], a["new"]
count = text.count(old) if old else 0
if count != 1:
    out({"error": "The passage to replace must occur exactly once; it occurs %d times." % count})
result = text.replace(old, new, 1).encode("utf-8")
if len(result) > ${FILE_LIMIT}: out({"error": "The edited file would be larger than 16 KiB."})
tmp = ".%s.divergent-%d" % (name, os.getpid())
t = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, stat.S_IMODE(st.st_mode), dir_fd=fd)
try:
    os.write(t, result); os.fsync(t); os.close(t)
    os.rename(tmp, name, src_dir_fd=fd, dst_dir_fd=fd)
except OSError as e:
    try: os.unlink(tmp, dir_fd=fd)
    except OSError: pass
    out({"error": "Couldn't save: %s" % e.strerror})
out({"ok": True, "bytes": len(result)})
`;

function fileScript(args: Record<string, unknown>): string {
	const eof = delimiter(FILE_HELPER);
	return `command -v python3 >/dev/null 2>&1 || { echo '{"error":"This host has no python3 (3.8 or later)."}'; exit 0; }\npython3 -I -c "$(cat <<'${eof}'\n${FILE_HELPER}\n${eof}\n)" <<'${eof}_ARGS'\n${JSON.stringify(args)}\n${eof}_ARGS\n`;
}

/** A detached worktree at HEAD of a repository folder in ~/Divergent, with hooks off and transports blocked. */
function worktreeScript(repo: string, folder: string): string {
	return [
		"set -u",
		`W="$HOME/Divergent"; R="$W/"${shellQuote(repo)}; T="$W/"${shellQuote(folder)}`,
		`[ -d "$W" ] || { echo "DIVERGENT-ERR There is no ~/Divergent folder on this host."; exit 0; }`,
		`[ -L "$R" ] && { echo "DIVERGENT-ERR That repository folder is a link; use the folder itself."; exit 0; }`,
		`[ -d "$R" ] || { echo "DIVERGENT-ERR There is no such folder in ~/Divergent."; exit 0; }`,
		`[ -f "$R/.git" ] && { echo "DIVERGENT-ERR That repository's .git is a pointer file; use the original repository."; exit 0; }`,
		`[ -d "$R/.git" ] || { echo "DIVERGENT-ERR That folder isn't a Git repository."; exit 0; }`,
		`G() { env -i HOME="$HOME" PATH=/usr/local/bin:/usr/bin:/bin GIT_CONFIG_NOSYSTEM=1 GIT_CONFIG_GLOBAL=/dev/null git -c core.hooksPath=/dev/null -c protocol.allow=never -C "$R" "$@"; }`,
		`G config --local --get-regexp '^filter\\.' >/dev/null 2>&1 && { echo "DIVERGENT-ERR That repository uses checkout filters, which aren't allowed."; exit 0; }`,
		`G worktree add --detach "$T" HEAD >/dev/null 2>&1 || { echo "DIVERGENT-ERR git couldn't create the worktree."; exit 0; }`,
		`echo "DIVERGENT-OK"`,
	].join("\n");
}

function relative(path: string): string | undefined {
	const trimmed = path.trim();
	if (!trimmed || trimmed.startsWith("/") || trimmed.split("/").includes("..")) return undefined;
	return trimmed;
}

/** Where a host is, as somebody typed it. */
function destination(input: Record<string, unknown>): { alias: string; user: string; port?: number } {
	const alias = String(input.alias ?? "").trim();
	if (!/^[A-Za-z0-9._:-]{1,253}$/.test(alias) || alias.startsWith("-")) throw refuse("ssh.badAlias");
	const user = String(input.user ?? "").trim();
	if (user && (!/^[A-Za-z0-9._-]{1,64}$/.test(user) || user.startsWith("-"))) throw refuse("ssh.badUser");
	const portText = String(input.port ?? "").trim();
	const port = portText ? Number(portText) : undefined;
	if (port !== undefined && (!Number.isInteger(port) || port < 1 || port > 65535)) throw refuse("ssh.badPort");
	return { alias, user, ...(port !== undefined ? { port } : {}) };
}

export class SshHub {
	state: SshState = { hosts: [], prefixes: {} };
	private shared: SshHost[] = [];
	private commit?: (change: (state: SshState) => void) => Promise<void>;
	private changed: () => void = () => {};
	enabled = false;

	attach(options: { platform: string; commit: (change: (state: SshState) => void) => Promise<void>; changed: () => void }): void {
		this.enabled = options.platform === "server";
		this.commit = options.commit;
		this.changed = options.changed;
	}

	/** Takes the hosts the administrator shares now. */
	share(list: SharedConnection[]): void {
		this.shared = list
			.filter((s) => s.kind === "ssh")
			.map((s) => ({ id: s.id, alias: s.alias!, user: s.user!, ...(s.port !== undefined && s.port !== 22 ? { port: s.port } : {}), hostKey: s.hostKey!, fingerprint: s.fingerprint!, policy: s.readOnly ? "read" : "ask", createdAt: 0, rev: s.rev, shared: { readOnly: s.readOnly === true } }));
	}

	/** The person's own hosts, and those the administrator shares. */
	hosts(): SshHost[] {
		const shared = this.shared.map((host) => {
			const { policy, bots, rev = 0 } = this.state.choices?.[host.id] ?? {};
			// "Read" is the administrator's word about the account, and no longer counts once they took it back.
			const chosen = policy === "read" && !host.shared!.readOnly ? undefined : policy;
			return { ...host, ...(chosen ? { policy: chosen } : {}), ...(bots ? { bots } : {}), rev: host.rev * 1_000_000 + rev };
		});
		return [...this.state.hosts, ...shared];
	}

	/** A host by its alias (as tools name it) or ID. */
	host(name: unknown): SshHost | undefined {
		const key = String(name ?? "").trim().toLowerCase();
		return this.hosts().find((h) => h.alias.toLowerCase() === key || h.id === key);
	}

	/** `ssh_exec`'s class follows its host's policy; the other tools' classes are fixed. */
	classOf(tool: string, args: Record<string, unknown>): "read" | "write" | undefined {
		if (!SSH_TOOLS.has(tool)) return undefined;
		if (tool === "ssh_job") return "read";
		if (tool === "ssh_exec") return this.host(args.host)?.policy === "read" ? "read" : "write";
		return "write";
	}

	policy(tool: string, args: Record<string, unknown>): "allow" | "ask" | "review" | undefined {
		if (tool !== "ssh_exec") return undefined;
		const policy = this.host(args.host)?.policy;
		return policy === "read" ? undefined : policy;
	}

	/** The gate's SSH rules, before class decisions: the host exists, the bot may use it, a coder or operator stays on
	 * its task's host, and workspace tools run only in a run the user started (and only `ssh_read` on a read host). */
	check(tool: string, args: Record<string, unknown>, role: RoleState): string | undefined {
		if (!SSH_TOOLS.has(tool)) return undefined;
		if (!this.enabled) return "SSH isn't available here.";
		const host = this.host(args.host);
		if (host === undefined) return `There's no SSH host named ${String(args.host ?? "")}. The user adds hosts in Settings → SSH Hosts.`;
		if (!serves(host, role.botId)) return `The user limited ${host.alias} to other bots. They can change that on its page in Settings → SSH Hosts.`;
		const bound = (role as { host?: string }).host;
		if ((role.role === "coder" || role.role === "operator") && bound !== undefined && this.host(bound)?.id !== host.id)
			return `This task works on ${bound}; it can't switch to another host.`;
		if (role.role === "coder" && bound === undefined) return "This task has no SSH host.";
		if (SSH_WORKSPACE.has(tool)) {
			if (role.origin !== "user") return "Workspace tools work only in a request the user started. It was not done.";
			if (host.policy === "read" && tool !== "ssh_read") return `${host.alias} is a read-only host: only ssh_read works there.`;
		}
		return undefined;
	}

	prefix(botId: string): string | undefined {
		return this.state.prefixes[botId];
	}

	async ensurePrefix(botId: string): Promise<string> {
		const existing = this.state.prefixes[botId];
		if (existing) return existing;
		const fresh = native.sha256Hex(`${shortId()}${shortId()}${Date.now()}`).slice(0, 10);
		await this.commit!((state) => {
			state.prefixes[botId] ??= fresh;
		});
		return this.state.prefixes[botId] ?? fresh;
	}

	view(): unknown[] {
		return this.hosts().map((h) => ({ id: h.id, alias: h.alias, user: h.user, port: h.port ?? null, fingerprint: h.fingerprint, policy: h.policy, bots: h.bots ?? null, rev: h.rev, shared: h.shared ?? null }));
	}

	/** One Settings change: create, edit or remove a host (each needs device authentication). */
	async save(message: Record<string, unknown>, authenticated: boolean): Promise<{ id: string }> {
		if (!this.enabled) throw new Error("SSH isn't available here.");
		if (!authenticated) throw new Error("Changing SSH hosts needs device authentication.");
		const op = String(message.op ?? "");
		const input = (message.host ?? {}) as Record<string, unknown>;
		const id = String(input.id ?? "");
		const existing = this.state.hosts.find((h) => h.id === id);
		const shared = this.shared.find((h) => h.id === id);
		if (shared) {
			// What it is and where, the administrator decides.
			if (op === "remove") throw refuse("ssh.sharedStays");
			const policy = String(input.policy ?? "ask") as SshPolicy;
			if (!["allow", "ask", "review", ...(shared.shared!.readOnly ? ["read"] : [])].includes(policy)) throw refuse("ssh.badPolicy");
			await this.commit!((state) => {
				state.choices = { ...state.choices, [id]: { policy, ...limitedTo(input.bots), rev: (state.choices?.[id]?.rev ?? 0) + 1 } };
			});
			return { id };
		}
		if (op === "remove") {
			if (existing === undefined) throw refuse("ssh.gone");
			await this.commit!((state) => {
				state.hosts = state.hosts.filter((h) => h.id !== id);
			});
			return { id };
		}
		const { alias, user, port } = destination(input);
		if (!user) throw refuse("ssh.needsUser");
		// The person saw its fingerprint, and signed that they trust it.
		const hostKey = String(input.hostKey ?? existing?.hostKey ?? "").trim();
		if (!hostKey) throw refuse("ssh.needsKey");
		// It is that address's: another one shows its own.
		if (input.hostKey === undefined && existing !== undefined && (existing.alias !== alias || (existing.port ?? 22) !== (port ?? 22))) throw refuse("ssh.needsKey");
		const fingerprint = native.sshFingerprint(hostKey);
		const policy = String(input.policy ?? "ask") as SshPolicy;
		if (!["read", "allow", "ask", "review"].includes(policy)) throw refuse("ssh.badPolicy");
		const taken = this.hosts().find((h) => h.id !== id && h.alias.toLowerCase() === alias.toLowerCase());
		if (taken) throw refuse("ssh.taken", { host: alias });
		if (op === "create") {
			if (!/^[a-z0-9]{6,16}$/.test(id) || isShared(id) || existing !== undefined) throw refuse("ssh.badId");
			if (this.state.hosts.length >= 32) throw refuse("ssh.limit");
		} else if (op !== "edit" || existing === undefined) {
			throw refuse("ssh.gone");
		}
		const record: SshHost = { id, alias, user, ...(port !== undefined ? { port } : {}), hostKey, fingerprint, policy, ...limitedTo(input.bots), createdAt: existing?.createdAt ?? Date.now(), rev: (existing?.rev ?? 0) + 1 };
		await this.commit!((state) => {
			const at = state.hosts.findIndex((h) => h.id === id);
			if (at >= 0) state.hosts[at] = record;
			else state.hosts.push(record);
		});
		return { id };
	}

	/** What the page of a host shows before it is saved. */
	look(input: Record<string, unknown>): Promise<SshLook> {
		if (!this.enabled) throw new Error("SSH isn't available here.");
		const host = String(input.alias ?? "").trim() ? destination(input) : { alias: "" };
		return asked((handle) => native.sshLook(handle, spec(host)));
	}

	/** Test Connection: a fixed `printf` through `sh -s`; the exact reply and a clean exit within 15 seconds. */
	async test(id: string): Promise<{ ok: boolean; message: Said; rev: number }> {
		const host = this.hosts().find((h) => h.id === id);
		if (host === undefined) throw refuse("ssh.gone");
		const nonce = shortId();
		try {
			const result = await runOnHost(host, `printf 'divergent-ok %s\\n' '${nonce}'\n`, 15_000);
			const failure = sshFailure(result, host.alias);
			if (failure) return { ok: false, message: failure, rev: host.rev };
			if (result.code === 0 && result.stdout === `divergent-ok ${nonce}\n`) return { ok: true, message: said("ssh.signedIn", { host: host.alias }), rev: host.rev };
			return { ok: false, message: said("ssh.unexpected", { host: host.alias, code: result.code ?? "?" }), rev: host.rev };
		} catch (error) {
			return { ok: false, message: saidOf(error), rev: host.rev };
		}
	}
}

export const sshHub = new SshHub();

const text = (value: string, isError = false) => ({ output: [{ type: "text" as const, text: value }], isError });

async function taint(api: { conversationId: unknown; commit: unknown }, context: unknown): Promise<void> {
	await (api.commit as (fn: (tx: import("@earendil-works/pi-durable").Tx) => Promise<void>, ctx: unknown) => Promise<void>)(async (tx) => {
		(await tx.doc(RoleDoc, api.conversationId as never)).tainted = true;
	}, context);
}

function jobReport(host: SshHost, job: string, outcome: JobOutcome, workspace: boolean): string {
	const output = outcome.output.length > 0 ? `\n${fence(`ssh ${host.alias}`, outcome.output)}` : "";
	if (outcome.state === "done") return `Job ${job} on ${host.alias} finished with exit code ${outcome.code}.${output}`;
	if (outcome.state === "running") return `Job ${job} on ${host.alias} is still running. Wait for it again with ssh_job (host ${host.alias}, job ${job}).${output}`;
	if (outcome.state === "missing") return `There's no job ${job} on ${host.alias}.`;
	return `${workspace ? "The workspace call" : "The job"} failed on ${host.alias}: ${outcome.output}`;
}

const hostParam = str({ description: "The SSH host, by its address in Settings → SSH Hosts" });
const waitParam = opt(num({ description: "Seconds to wait for it to finish, 1 to 120 (default 45); it keeps running after" }));

async function runJob(host: SshHost, script: string, wait: number): Promise<JobOutcome> {
	const result = await runOnHost(host, script, (wait + 30) * 1000);
	const failure = sshFailure(result, host.alias);
	if (failure) return { state: "error", output: english(failure) };
	return parseJob(result.stdout);
}

const sshExec = defineTool({
	name: "ssh_exec",
	description: "Run a shell command on an SSH host as a detached job, and wait for it for a while. Its output comes back; a long job keeps running, and ssh_job waits for it again.",
	parameters: obj({ host: hostParam, command: str({ description: "The command, run by sh in the login's home folder" }), wait_seconds: waitParam }),
	replay: "safe",
	async execute(args, api, context) {
		const host = sshHub.host(args.host);
		if (host === undefined) return text(`There's no SSH host named ${args.host}.`, true);
		const role = await env().role(api.conversationId as number);
		const prefix = await sshHub.ensurePrefix(role.botId);
		// The job's ID comes from this call, the host and the command: a rerun after a restart reattaches.
		const job = `${prefix}-${native.sha256Hex(`${api.taskId}\n${host.alias}\n${args.command}`).slice(0, 16)}`;
		const wait = Math.min(120, Math.max(1, Math.round(args.wait_seconds ?? 45)));
		try {
			const outcome = await runJob(host, jobScript(job, args.command, wait, "home"), wait);
			return text(jobReport(host, job, outcome, false), outcome.state === "error" || (outcome.state === "done" && outcome.code !== 0));
		} catch (error) {
			return text(error instanceof Error ? error.message : String(error), true);
		}
	},
});

const sshJob = defineTool({
	name: "ssh_job",
	description: "Wait again for a job ssh_exec or ssh_bash started on an SSH host, and get its status and output.",
	parameters: obj({ host: hostParam, job: str({ description: "The job ID ssh_exec or ssh_bash returned" }), wait_seconds: waitParam }),
	replay: "safe",
	async execute(args, api) {
		const host = sshHub.host(args.host);
		if (host === undefined) return text(`There's no SSH host named ${args.host}.`, true);
		const role = await env().role(api.conversationId as number);
		const prefix = sshHub.prefix(role.botId);
		if (!/^[a-z0-9]+-[a-f0-9]{16}$/.test(args.job) || prefix === undefined || !args.job.startsWith(`${prefix}-`)) return text("That isn't one of this bot's job IDs.", true);
		const wait = Math.min(120, Math.max(0, Math.round(args.wait_seconds ?? 45)));
		try {
			const outcome = await runJob(host, jobScript(args.job, undefined, wait, "home"), wait);
			return text(jobReport(host, args.job, outcome, false), outcome.state === "error");
		} catch (error) {
			return text(error instanceof Error ? error.message : String(error), true);
		}
	},
});

const sshBash = defineTool({
	name: "ssh_bash",
	description: "Run a Bash command in ~/Divergent on an SSH host (asks the user every time). Waits up to 60 seconds; a longer command keeps running as a job.",
	parameters: obj({ host: hostParam, command: str({ description: "The command, run in ~/Divergent; start it with cd <folder> && to work in a subfolder" }) }),
	async execute(args, api, context) {
		const host = sshHub.host(args.host)!;
		const role = await env().role(api.conversationId as number);
		const prefix = await sshHub.ensurePrefix(role.botId);
		const job = `${prefix}-${native.sha256Hex(`${api.taskId}\n${host.alias}\nworkspace\n${args.command}`).slice(0, 16)}`;
		await taint(api, context);
		try {
			const outcome = await runJob(host, jobScript(job, `exec bash -c ${shellQuote(args.command)}`, 60, "workspace"), 60);
			return text(jobReport(host, job, outcome, true), outcome.state === "error" || (outcome.state === "done" && outcome.code !== 0));
		} catch (error) {
			return text(error instanceof Error ? error.message : String(error), true);
		}
	},
});

async function fileCall(host: SshHost, args: Record<string, unknown>): Promise<{ text?: string; ok?: boolean; error?: string; bytes?: number }> {
	const result = await runOnHost(host, fileScript(args), 30_000);
	const failure = sshFailure(result, host.alias);
	if (failure) return { error: english(failure) };
	try {
		return JSON.parse(result.stdout);
	} catch {
		return { error: `The file helper failed: ${(result.stderr || result.stdout).trim().slice(0, 300)}` };
	}
}

const sshRead = defineTool({
	name: "ssh_read",
	description: "Read a UTF-8 text file (at most 16 KiB) in ~/Divergent on an SSH host (asks the user every time).",
	parameters: obj({ host: hostParam, path: str({ description: "Relative to ~/Divergent" }) }),
	replay: "safe",
	async execute(args, api, context) {
		const host = sshHub.host(args.host)!;
		const path = relative(args.path);
		if (path === undefined) return text("Use a path inside ~/Divergent, without .. or a leading /.", true);
		await taint(api, context);
		const reply = await fileCall(host, { op: "read", path });
		if (reply.error) return text(reply.error, true);
		return text(fence(`${host.alias}:~/Divergent/${path}`, reply.text ?? ""));
	},
});

const sshEdit = defineTool({
	name: "ssh_edit",
	description: "Replace one exact, unique passage in a UTF-8 text file in ~/Divergent on an SSH host (asks the user every time). Read the file first.",
	parameters: obj({ host: hostParam, path: str({ description: "Relative to ~/Divergent" }), old_text: str({ description: "The exact passage; it must occur once" }), new_text: str({ description: "What replaces it" }) }),
	async execute(args, api, context) {
		const host = sshHub.host(args.host)!;
		const path = relative(args.path);
		if (path === undefined) return text("Use a path inside ~/Divergent, without .. or a leading /.", true);
		await taint(api, context);
		const reply = await fileCall(host, { op: "edit", path, old: args.old_text, new: args.new_text });
		if (reply.error) return text(reply.error, true);
		return text(`Saved ${path} on ${host.alias} (${reply.bytes} bytes).`);
	},
});

const sshWorktree = defineTool({
	name: "ssh_worktree",
	description: "Make a fresh detached Git worktree at HEAD of a repository folder in ~/Divergent on an SSH host (asks the user). Returns the new folder; work there.",
	parameters: obj({ host: hostParam, repository: str({ description: "The repository folder, relative to ~/Divergent" }) }),
	async execute(args, api, context) {
		const host = sshHub.host(args.host)!;
		const repo = relative(args.repository);
		if (repo === undefined) return text("Use a folder inside ~/Divergent, without .. or a leading /.", true);
		const folder = await api.memo("ssh.worktree", `worktree-${native.sha256Hex(`${api.taskId}${repo}`).slice(0, 8)}`, context);
		await taint(api, context);
		const result = await runOnHost(host, worktreeScript(repo, folder), 120_000);
		const failure = sshFailure(result, host.alias);
		if (failure) return text(english(failure), true);
		const line = result.stdout.trim().split("\n").pop() ?? "";
		if (line.startsWith("DIVERGENT-ERR ")) return text(line.slice("DIVERGENT-ERR ".length), true);
		if (line !== "DIVERGENT-OK") return text(`git failed on ${host.alias}: ${(result.stderr || result.stdout).trim().slice(0, 300)}`, true);
		return text(`Created the worktree ${folder} (detached at HEAD of ${repo}) in ~/Divergent on ${host.alias}. Prefix paths with ${folder}/ and start commands with cd ${folder} &&.`);
	},
});

export const SSH_TOOL_LIST: ToolRegistration[] = [sshExec, sshJob, sshBash, sshRead, sshEdit, sshWorktree] as unknown as ToolRegistration[];

/** What an approval card says for an SSH call: the host and the exact action. */
export function describeSsh(tool: string, args: Record<string, unknown>): { title: Said; detail: Said } | undefined {
	if (!SSH_TOOLS.has(tool)) return undefined;
	const host = sshHub.host(args.host);
	const where = host ? `${host.user ? `${host.user}@` : ""}${host.alias}${host.port ? `:${host.port}` : ""}` : String(args.host ?? "");
	switch (tool) {
		case "ssh_exec":
			return { title: said("approval.sshRun", { host: where }), detail: String(args.command ?? "") };
		case "ssh_bash":
			return { title: said("approval.sshBash", { host: where }), detail: String(args.command ?? "") };
		case "ssh_read":
			return { title: said("approval.sshRead", { host: where }), detail: `~/Divergent/${args.path ?? ""}` };
		case "ssh_edit":
			return { title: said("approval.sshEdit", { host: where }), detail: said("approval.edit", { path: `~/Divergent/${args.path ?? ""}`, old: String(args.old_text ?? ""), new: String(args.new_text ?? "") }) };
		case "ssh_worktree":
			return { title: said("approval.sshWorktree", { host: where }), detail: said("approval.atHead", { repository: `~/Divergent/${args.repository ?? ""}` }) };
		default:
			return { title: said("approval.sshJob", { host: where }), detail: String(args.job ?? "") };
	}
}
