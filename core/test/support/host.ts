// The host bindings the vault layer uses, over a temporary folder and `bun:sqlite`, for tests that run without
// divergent-host. `bunfig.toml` preloads it, since the core reads the bindings when it loads.
import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import { existsSync, lstatSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, realpathSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const base = mkdtempSync(join(tmpdir(), "divergent-core-"));
export const roots = { vault: join(base, "vault"), data: join(base, "data") };
for (const root of [...Object.values(roots), join(base, "store")]) mkdirSync(root, { recursive: true });
process.on("exit", () => rmSync(base, { recursive: true, force: true }));

/** Empties the vault, the dataset folder and the runtime store: test files share this one host. */
export function clean(): void {
	for (const root of [...Object.values(roots), join(base, "store")]) {
		rmSync(root, { recursive: true, force: true });
		mkdirSync(root, { recursive: true });
	}
}

type Root = keyof typeof roots;
const at = (root: Root, path: string) => join(roots[root], path);

function stat(root: Root, path: string): string {
	if (!existsSync(at(root, path))) return "";
	const s = statSync(at(root, path));
	return JSON.stringify({ path, dir: s.isDirectory(), size: s.size, mtime: s.mtimeMs, link: lstatSync(at(root, path)).isSymbolicLink() });
}

function list(root: Root, path: string, recursive: boolean): unknown[] {
	const dir = at(root, path);
	if (!existsSync(dir)) return [];
	return readdirSync(dir).flatMap((name) => {
		const child = path === "." ? name : `${path}/${name}`;
		const entry = JSON.parse(stat(root, child)) as { dir: boolean; link: boolean };
		return recursive && entry.dir && !entry.link && !name.startsWith(".") ? [entry, ...list(root, child, true)] : [entry];
	});
}

/** Writes a file the way another app would, behind the vault layer's back. */
export function outside(root: Root, path: string, text: string): void {
	mkdirSync(dirname(at(root, path)), { recursive: true });
	writeFileSync(at(root, path), text);
}

export function file(root: Root, path: string): string | null {
	return existsSync(at(root, path)) ? readFileSync(at(root, path), "utf8") : null;
}

/** What the agent sent the UI, and the services with a key. */
export const emitted: { type: string; [key: string]: any }[] = [];
export const keyed = new Set<string>();
/** What the senders of webhooks were told. */
export const replied: { status: number; body: unknown }[] = [];

/** How often the vault layer looked through a folder, and read a file. */
export const asked = { lists: 0, reads: 0 };

const open = new Map<number, Database>();
let next = 1;

globalThis.__hostBoot = JSON.stringify({ device: { platform: "server" } });
globalThis.__native = {
	log: (level: string, message: string) => void (level === "error" && console.error(message)),
	emit: (json: string) => void emitted.push(JSON.parse(json)),
	hasSecret: (service: string) => keyed.has(service),
	webhookReply: (_handle: number, json: string) => void replied.push(JSON.parse(json)),
	networkOnline: () => true,
	logicRun: () => '{"timed":false,"value":null}',
	sshFingerprint: (key: string) => `SHA256:${key.split(" ")[1]}`,
	shellStatus: () => JSON.stringify({ enabled: false, user: null, revision: null }),
	now: () => performance.now(),
	randomBytes: (n: number) => crypto.getRandomValues(new Uint8Array(n)),
	localTimeZone: () => "UTC",
	zoneOffset: (zone: string) => (zone === "Asia/Singapore" ? 480 : 0),
	sha256Hex: (text: string) => createHash("sha256").update(text).digest("hex"),
	vaultRead: (root: Root, path: string) => {
		asked.reads++;
		return file(root, path);
	},
	vaultWrite: (root: Root, path: string, text: string) => {
		outside(root, path, text);
		return stat(root, path);
	},
	vaultReadBase64: (path: string) => (existsSync(at("vault", path)) ? readFileSync(at("vault", path)).toString("base64") : null),
	vaultWriteBase64: (path: string, data: string) => {
		mkdirSync(dirname(at("vault", path)), { recursive: true });
		writeFileSync(at("vault", path), Buffer.from(data, "base64"));
	},
	// Imported when it is called: it reads these bindings when it loads.
	vaultThumb: (id: number, path: string) => void import("../../src/host/hostcall.ts").then(({ settleHostCall }) => settleHostCall(id, true, JSON.stringify(existsSync(at("vault", path)) ? "dGh1bWI=" : null))),
	utf8Encode: (text: string) => new TextEncoder().encode(text),
	utf8Decode: (bytes: Uint8Array, fatal = false) => {
		try {
			return new TextDecoder("utf-8", { fatal, ignoreBOM: true }).decode(bytes);
		} catch {
			return null;
		}
	},
	vaultStat: (root: Root, path: string) => {
		if (existsSync(at(root, path)) && !`${realpathSync(at(root, path))}/`.startsWith(`${realpathSync(roots[root])}/`)) throw new Error(`Path leaves the vault: ${path}`);
		return stat(root, path);
	},
	vaultList: (root: Root, path: string, recursive: boolean) => {
		asked.lists++;
		return JSON.stringify(list(root, path, recursive));
	},
	vaultRemove: (root: Root, path: string) => rmSync(at(root, path), { force: true }),
	vaultLocation: (root: Root) => roots[root],
	sqliteOpen: (path: string, readOnly = false) => {
		const file = path.startsWith("data/") ? at("data", path.slice(5)) : path.startsWith("import/") ? at("vault", `Import/${path.slice(7)}`) : join(base, path);
		open.set(next, readOnly || path.startsWith("import/") ? new Database(file, { readonly: true }) : new Database(file, { create: true }));
		return next++;
	},
	datasetQuery: (path: string, sql: string, maxRows: number) => {
		const db = new Database(at("data", path), { readonly: true });
		const rows = db.query(sql).all();
		db.close();
		return JSON.stringify({ rows: rows.slice(0, maxRows), truncated: rows.length > maxRows });
	},
	sqliteExec: (handle: number, sql: string) => void open.get(handle)!.exec(sql),
	sqliteRun: (handle: number, sql: string, params?: readonly unknown[]) => open.get(handle)!.query(sql).run(...((params ?? []).map((v) => (typeof v === "boolean" ? (v ? 1 : 0) : v === undefined ? null : v)) as never[])).changes,
	sqliteAll: (handle: number, sql: string, params?: readonly unknown[]) => open.get(handle)!.query(sql).all(...((params ?? []).map((v) => (typeof v === "boolean" ? (v ? 1 : 0) : v === undefined ? null : v)) as never[])) as Record<string, unknown>[],
	sqliteGet: (handle: number, sql: string, params?: readonly unknown[]) => {
		const row = open.get(handle)!.query(sql).get(...((params ?? []).map((v) => (typeof v === "boolean" ? (v ? 1 : 0) : v === undefined ? null : v)) as never[]));
		return row === null ? undefined : (row as Record<string, unknown>);
	},
	sqliteClose: (handle: number) => {
		open.get(handle)?.close();
		open.delete(handle);
	},
} as never;
