import "../../../../core/src/host/polyfills.ts";
import { SqliteStorage } from "@earendil-works/pi-durable/storage/sqlite";
import * as T from "@earendil-works/pi-durable/testing";
import { openHostSqliteDatabase } from "../../../../core/src/host/sqlite.ts";
import { native } from "../../../../core/src/host/native.ts";
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
const show = (v: unknown) => JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? `${x}n` : x instanceof Uint8Array ? { bytes: [...x] } : x));
const same = (a: any, b: any, partial = false): boolean => {
	if (Object.is(a, b)) return true;
	if (typeof a !== "object" || typeof b !== "object" || !a || !b) return false;
	if (a instanceof Uint8Array && b instanceof Uint8Array) return a.length === b.length && a.every((x, i) => x === b[i]);
	if (Array.isArray(a) !== Array.isArray(b) || (Array.isArray(a) && a.length !== b.length)) return false;
	const keys = (o: object) => Object.keys(o).filter((k) => (o as any)[k] !== undefined);
	return keys(b).every((k) => same(a[k], b[k], partial)) && (partial || keys(a).every((k) => keys(b).includes(k)));
};
const fail = (what: string, a?: unknown, b?: unknown) => { throw new Error(`${what}: ${show(a)?.slice(0, 300)} / ${show(b)?.slice(0, 300)}`); };
const assertions = {
	ok: (v: unknown, m?: string) => { if (!v) fail(m ?? "not ok", v); },
	strictEqual: (a: unknown, b: unknown) => { if (!Object.is(a, b)) fail("strictEqual", a, b); },
	deepEqual: (a: unknown, b: unknown) => { if (!same(a, b)) fail("deepEqual", a, b); },
	partialDeepEqual: (a: unknown, b: unknown) => { if (!same(a, b, true)) fail("partialDeepEqual", a, b); },
	greaterThan: (a: number, b: number) => { if (!(a > b)) fail("greaterThan", a, b); },
	rejects: async (p: Promise<unknown>, m: string) => { try { await p; } catch (e) { if (!String(e).includes(m)) fail("rejects with", String(e), m); return; } fail("didn't reject", m); },
};
let n = 0;
async function fresh<R>(use: (s: any) => Promise<R>): Promise<R> {
	const s = await SqliteStorage.open(openHostSqliteDatabase(`store/${native.now().toFixed(0)}-${n++}.sqlite`), { prefix: "pi_" });
	try { return await use(s); } finally { await (s as any).close?.(context); }
}
const median = (a: number[]) => +a.sort((x, y) => x - y)[a.length >> 1]!.toFixed(3);
const ops: Record<string, (m: any) => Promise<unknown>> = {
	async conformance() {
		const failed: string[] = []; let passed = 0;
		for (const c of T.createStorageConformance({ assertions, withStorage: (use) => fresh(use) as any })) try { await c.run(); passed++; } catch (e) { failed.push(`${c.name}: ${e}`.slice(0, 400)); }
		return { passed, failed };
	},
	async bench(m) {
		const reads: Record<string, number> = {}, writes: Record<string, number> = {};
		let seed = 0;
		await fresh(async (s) => {
			let t = native.now(); const data = await T.seedStorageBenchmark(s, T.TIMING_SCALE); seed = Math.round(native.now() - t);
			for (const b of T.STORAGE_READ_BENCHMARKS) { const times: number[] = []; const until = native.now() + m.ms; do { t = native.now(); await b.run(s, data); times.push(native.now() - t); } while (native.now() < until || times.length < 5); reads[b.name] = median(times); }
		});
		for (const b of T.STORAGE_WRITE_BENCHMARKS) { const times: number[] = []; for (let i = 0; i < 7; i++) await fresh(async (s) => { await T.seedStorageWriteBenchmark(s); const t = native.now(); await b.run(s); times.push(native.now() - t); }); writes[b.name] = median(times); }
		return { scale: T.TIMING_SCALE, seed, reads, writes };
	},
};
(globalThis as any).__divergent = { client(json: string) { const m = JSON.parse(json); ops[m.op]!(m).then((value) => native.emit(JSON.stringify({ type: "probe", op: m.op, value })), (e) => native.emit(JSON.stringify({ type: "probe", op: m.op, error: `${e?.message}\n${e?.stack}` }))); } };
native.emit(JSON.stringify({ type: "ready" }));
