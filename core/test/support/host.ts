// The host bindings the vault layer uses, over a temporary folder and `bun:sqlite`, for tests that run without
// divergent-host. `bunfig.toml` preloads it, since the core reads the bindings when it loads.
import { Database } from "bun:sqlite";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";

const base = mkdtempSync(join(tmpdir(), "divergent-core-"));
export const roots = { vault: join(base, "vault"), data: join(base, "data") };
for (const root of Object.values(roots)) mkdirSync(root, { recursive: true });
process.on("exit", () => rmSync(base, { recursive: true, force: true }));

type Root = keyof typeof roots;
const at = (root: Root, path: string) => join(roots[root], path);

function stat(root: Root, path: string): string {
	if (!existsSync(at(root, path))) return "";
	const s = statSync(at(root, path));
	return JSON.stringify({ path, dir: s.isDirectory(), size: s.size, mtime: s.mtimeMs, link: false });
}

function list(root: Root, path: string, recursive: boolean): unknown[] {
	const dir = at(root, path);
	if (!existsSync(dir)) return [];
	return readdirSync(dir).flatMap((name) => {
		const child = path === "." ? name : `${path}/${name}`;
		const entry = JSON.parse(stat(root, child)) as { dir: boolean };
		return recursive && entry.dir ? [entry, ...list(root, child, true)] : [entry];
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

const open = new Map<number, Database>();
let next = 1;

globalThis.__hostBoot = JSON.stringify({ device: { platform: "macos" } });
globalThis.__native = {
	log: () => {},
	emit: () => {},
	hasSecret: () => false,
	localTimeZone: () => "UTC",
	zoneOffset: () => 0,
	sha256Hex: (text: string) => createHash("sha256").update(text).digest("hex"),
	vaultRead: file,
	vaultWrite: (root: Root, path: string, text: string) => {
		outside(root, path, text);
		return stat(root, path);
	},
	vaultStat: stat,
	vaultList: (root: Root, path: string, recursive: boolean) => JSON.stringify(list(root, path, recursive)),
	vaultRemove: (root: Root, path: string) => rmSync(at(root, path), { force: true }),
	vaultLocation: (root: Root) => roots[root],
	sqliteOpen: (path: string, readOnly = false) => {
		const file = path.startsWith("data/") ? at("data", path.slice(5)) : path.startsWith("import/") ? at("vault", `Import/${path.slice(7)}`) : join(base, path);
		open.set(next, readOnly || path.startsWith("import/") ? new Database(file, { readonly: true }) : new Database(file, { create: true }));
		return next++;
	},
	sqliteExec: (handle: number, sql: string) => void open.get(handle)!.exec(sql),
	sqliteRun: (handle: number, sql: string, params: string) => open.get(handle)!.query(sql).run(...(params ? JSON.parse(params) : [])).changes,
	sqliteAll: (handle: number, sql: string, params: string) => JSON.stringify(open.get(handle)!.query(sql).all(...(params ? JSON.parse(params) : []))),
	sqliteGet: (handle: number, sql: string, params: string) => {
		const row = open.get(handle)!.query(sql).get(...(params ? JSON.parse(params) : []));
		return row === null ? "" : JSON.stringify(row);
	},
	sqliteClose: (handle: number) => {
		open.get(handle)?.close();
		open.delete(handle);
	},
} as never;
