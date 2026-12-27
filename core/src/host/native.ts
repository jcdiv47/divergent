// The host contract: bindings `divergent-host` (Rust) installs on `globalThis.__native` before the bundle runs
// (docs/architecture/platforms.md "The host contract"). Rust keeps only integer handles; it calls back into JS
// through `globalThis.__piHost`. The Node dev host (dev/node-host.ts) implements the same contract for tests.

export interface NativeBindings {
	log(level: string, message: string): void;
	/** Schedules `__piHost.fireTimer(id)` after `ms`. */
	setTimer(id: number, ms: number): void;
	clearTimer(id: number): void;
	/** Monotonic milliseconds since the host started. */
	now(): number;
	/** Cryptographically secure random bytes (at most 65,536). */
	randomBytes(length: number): Uint8Array;
	utf8Encode(text: string): Uint8Array;
	/** Decodes UTF-8. Invalid sequences become U+FFFD, or return null when `fatal`. */
	utf8Decode(bytes: Uint8Array, fatal?: boolean): string | null;
	/** Starts a request; events arrive through `__piHost.fetchEvent(id, ...)`. Headers are `[name, value][]` as JSON. */
	fetchStart(id: number, url: string, method: string, headersJson: string, body?: Uint8Array): void;
	fetchCancel(id: number): void;
	/** Opens a database inside the tenant's folder (`store/…`), the private dataset folder (`data/…`) or, always
	 * read-only, the vault's `Import` folder (`import/…`). */
	sqliteOpen(path: string, readOnly?: boolean): number;
	/** Runs one query a model wrote on a dataset file: it can only read that file, and stops at a time, row or size cap.
	 * Returns `{ rows, truncated }` as JSON. */
	datasetQuery(path: string, sql: string, maxRows: number, maxBytes: number): string;
	sqliteExec(handle: number, sql: string): void;
	/** Runs a statement with bound parameters; resolves the rows it changed. */
	sqliteRun(handle: number, sql: string, params?: readonly unknown[]): number;
	/** One row as an object, or undefined when none. */
	sqliteGet(handle: number, sql: string, params?: readonly unknown[]): Record<string, unknown> | undefined;
	/** Every row as an array of objects. */
	sqliteAll(handle: number, sql: string, params?: readonly unknown[]): Record<string, unknown>[];
	sqliteClose(handle: number): void;
	/** Vault files, relative to `vault` (the vault folder) or `data` (private datasets). */
	vaultRead(root: "vault" | "data", path: string): string | null;
	/** Writes atomically; returns the new stat as JSON. */
	vaultWrite(root: "vault" | "data", path: string, text: string): string;
	/** A vault file that isn't text, as base64. */
	vaultReadBase64(path: string): string | null;
	vaultWriteBase64(path: string, data: string): void;
	/** Makes a small JPEG of a picture in the vault, its longest side `side` pixels, away from this thread. It arrives
	 * through `__piHost.hostResult(id, ...)` in base64; `null` when the picture can't be read. */
	vaultThumb(id: number, path: string, side: number): void;
	/** The stat as JSON, or "" when missing. */
	vaultStat(root: "vault" | "data", path: string): string;
	/** Entries as JSON: `{ path, dir, size, mtime, link }[]`. */
	vaultList(root: "vault" | "data", path: string, recursive: boolean): string;
	vaultRemove(root: "vault" | "data", path: string): void;
	/** Moves a vault folder or file to the system Trash, or on a server to Recently Deleted: `trash`, `kept` (no usable
	 * Trash) or `gone` (missing). */
	vaultTrash(path: string): "trash" | "kept" | "gone";
	/** Where the root is on disk, for Settings only. */
	vaultLocation(root: "vault" | "data"): string;
	/** Whether the device has a network path now; a model request waits while it has none. */
	networkOnline(): boolean;
	/** Sends one server message (JSON text) to the UI. */
	emit(json: string): void;
	/** Whether this device's Keychain holds a key for `service` (or an MCP server's token, `mcp-<id>`). Keys never
	 * cross into JS. */
	hasSecret(service: string): boolean;
	/** Drops an MCP server's token (`mcp-<id>`) when the server is removed or its address changes. */
	forgetSecret(service: string): void;
	/** SHA-256 of the UTF-8 text, as lowercase hex. */
	sha256Hex(text: string): string;
	/** Starts the local MCP program approved for server `id` (Mac only); events arrive through
	 * `__piHost.programEvent(handle, ...)`. Throws when it isn't approved or doesn't start. */
	programOpen(handle: number, id: string): void;
	programWrite(handle: number, bytes: Uint8Array): void;
	programCloseStdin(handle: number): void;
	/** Ends the program and what it started. */
	programKill(handle: number): void;
	/** Withdraws a program's approval (its server was removed). */
	programForget(id: string): void;
	/** Runs `script` with `sh -s` on a host, `{ alias, user, port, hostKey }` as JSON, with the space's own key; the
	 * outcome arrives through `__piHost.sshResult(handle, json)`. */
	sshRun(handle: number, host: string, script: string, timeoutMs: number): void;
	/** Answers the same way with `{ publicKey, hostKey, fingerprint }`: the space's public key, made if there was none,
	 * and what the host shows; without an alias, only the first. */
	sshLook(handle: number, host: string): void;
	/** A host key's fingerprint. Throws for what isn't one. */
	sshFingerprint(hostKey: string): string;
	/** The local shell: `{ enabled, user, revision }` as JSON (Mac only). */
	shellStatus(): string;
	/** Sends one request to the local shell's helper; the reply arrives through `__piHost.shellResult(handle, json)`. */
	shellRequest(handle: number, json: string): void;
	/** Answers a webhook delivery: `{ status, body }` as JSON. */
	webhookReply(handle: number, json: string): void;
	/** Minutes east of UTC for an IANA zone ("" for the device's) at an instant. */
	zoneOffset(zone: string, epochMs: number): number;
	/** The device's IANA time zone. */
	localTimeZone(): string;
	/** Runs a pure program (artifact logic) in a fresh, limited QuickJS runtime; returns its JSON text result. */
	logicRun(program: string): string;
	/** Starts a codemode script in a fresh native QuickJS runtime on its own thread; its messages arrive through
	 * `__piHost.sandboxEvent(id, json)`. */
	sandboxStart(id: number, dataJson: string, prelude: string): void;
	/** Hands a running script a result (JSON of Pi's `HostToWorkerMessage`). */
	sandboxDeliver(id: number, json: string): void;
	sandboxStop(id: number): void;
	/** Calls a device service; the answer arrives through `__piHost.hostResult(id, ...)`. */
	hostCall(id: number, name: string, json: string): void;
}

export interface HostCallbacks {
	fireTimer(id: number): void;
	fetchEvent(id: number, type: "response" | "chunk" | "end" | "error", payload: unknown): void;
	/** Settles a `hostCall` or a `vaultThumb`: `json` is the handler's JSON result, or its error message when `ok` is false. */
	hostResult(id: number, ok: boolean, json: string): void;
	sandboxEvent(id: number, json: string): void;
	programEvent(handle: number, type: "stdout" | "stderr" | "exit" | "error", payload: unknown): void;
	sshResult(handle: number, json: string): void;
	shellResult(handle: number, json: string): void;
	webhookEvent(handle: number, json: string): void;
}

declare global {
	// eslint-disable-next-line no-var
	var __native: NativeBindings;
	// eslint-disable-next-line no-var
	var __piHost: HostCallbacks;
	// eslint-disable-next-line no-var
	var __hostBoot: string;
}

export const native: NativeBindings = globalThis.__native;
