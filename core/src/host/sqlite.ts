// chord's async `SqliteDatabase` facade over the host's SQLite connection.
//
// The host runs each statement synchronously on the JS queue (as node:sqlite does), so the facade only adds
// what the contract asks for: promise results, one transaction at a time, unrelated operations queued
// behind a running transaction, rollback on callback rejection, and expired transaction handles.
// The queue mirrors chord's NodeSqliteDatabase.

import type { SqliteDatabase, SqliteExecutor, SqliteValue } from "@earendil-works/chord/sqlite";
import { native } from "./native.ts";

/** Parameters as the host takes them: JSON, with blobs as `{"$b": base64}` and big integers as `{"$i": digits}`. */
export function encodeParams(params: readonly SqliteValue[]): string {
	if (params.length === 0) return "";
	return JSON.stringify(
		params.map((value) => {
			if (value instanceof Uint8Array) return { $b: bytesToBase64(value) };
			if (typeof value === "bigint") return { $i: value.toString() };
			if (typeof value === "boolean") return value ? 1 : 0;
			if (value === undefined) return null;
			return value;
		}),
	);
}

function reviveRow(row: Record<string, unknown>): Record<string, unknown> {
	for (const key in row) {
		const value = row[key];
		if (value !== null && typeof value === "object") {
			const tagged = value as { $b?: string; $i?: string };
			if (tagged.$b !== undefined) row[key] = base64ToBytes(tagged.$b);
			else if (tagged.$i !== undefined) row[key] = BigInt(tagged.$i);
		}
	}
	return row;
}

export function decodeRow(json: string): Record<string, unknown> | undefined {
	return json === "" ? undefined : reviveRow(JSON.parse(json) as Record<string, unknown>);
}

export function decodeRows(json: string): Record<string, unknown>[] {
	return (JSON.parse(json) as Record<string, unknown>[]).map(reviveRow);
}

const B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
function bytesToBase64(bytes: Uint8Array): string {
	let out = "";
	for (let i = 0; i < bytes.length; i += 3) {
		const a = bytes[i]!, b = bytes[i + 1], c = bytes[i + 2];
		out += B64[a >> 2]! + B64[((a & 3) << 4) | ((b ?? 0) >> 4)]!;
		out += b === undefined ? "=" : B64[((b & 15) << 2) | ((c ?? 0) >> 6)]!;
		out += c === undefined ? "=" : B64[c & 63]!;
	}
	return out;
}
/** What each ASCII character stands for; -1 for one base64 doesn't have. */
const SIX_BITS = new Int8Array(128).fill(-1);
for (let i = 0; i < B64.length; i++) SIX_BITS[B64.charCodeAt(i)] = i;
/** Padding at the end is left out. A character base64 doesn't have sets every bit read so far. */
function base64ToBytes(text: string): Uint8Array {
	let end = text.length;
	while (end > 0 && text.charCodeAt(end - 1) === 61) end--;
	const out = new Uint8Array(Math.floor((end * 3) / 4));
	let bits = 0, value = 0, index = 0;
	for (let i = 0; i < end; i++) {
		const code = text.charCodeAt(i);
		// A character of two units is one.
		if (code >= 0xd800 && code < 0xdc00 && i + 1 < end && (text.charCodeAt(i + 1) & 0xfc00) === 0xdc00) i++;
		value = (value << 6) | (code < 128 ? SIX_BITS[code]! : -1);
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out[index++] = (value >> bits) & 0xff;
		}
	}
	return out;
}

const ignore = () => {};

/** Runs operations in call order; an async operation holds the queue until it settles. */
class SerialOperationQueue {
	#tail: Promise<unknown> = Promise.resolve();
	#pending = 0;

	run<T>(operation: () => T): Promise<T> {
		if (this.#pending > 0) return this.#enqueue(operation);
		try {
			return Promise.resolve(operation());
		} catch (error) {
			return Promise.reject(error);
		}
	}

	runAsync<T>(operation: () => Promise<T>): Promise<T> {
		if (this.#pending > 0) return this.#enqueue(operation);
		this.#pending++;
		// Publish the barrier before the operation starts, so calls it makes synchronously wait behind it.
		const { promise: barrier, resolve: releaseBarrier } = Promise.withResolvers<void>();
		this.#tail = barrier;
		let started: Promise<T>;
		try {
			started = operation();
		} catch (error) {
			started = Promise.reject(error);
		}
		return started.finally(() => {
			this.#pending--;
			releaseBarrier();
		});
	}

	#enqueue<T>(operation: () => T | Promise<T>): Promise<T> {
		this.#pending++;
		const settled = this.#tail.then(operation).finally(() => {
			this.#pending--;
		});
		this.#tail = settled.then(ignore, ignore);
		return settled;
	}
}

abstract class HostSqliteExecutor implements SqliteExecutor {
	constructor(protected readonly handle: number) {}

	protected abstract runOperation<T>(operation: () => T): Promise<T>;

	exec(sql: string): Promise<void> {
		return this.runOperation(() => native.sqliteExec(this.handle, sql));
	}
	run(sql: string, ...params: SqliteValue[]): Promise<void> {
		return this.runOperation(() => {
			native.sqliteRun(this.handle, sql, params);
		});
	}
	runCounted(sql: string, ...params: SqliteValue[]): Promise<number> {
		return this.runOperation(() => native.sqliteRun(this.handle, sql, params));
	}
	get<T extends object>(sql: string, ...params: SqliteValue[]): Promise<T | undefined> {
		return this.runOperation(() => native.sqliteGet(this.handle, sql, params) as T | undefined);
	}
	all<T extends object>(sql: string, ...params: SqliteValue[]): Promise<T[]> {
		return this.runOperation(() => native.sqliteAll(this.handle, sql, params) as T[]);
	}
}

class HostSqliteTransaction extends HostSqliteExecutor {
	constructor(
		handle: number,
		private readonly scope: { active: boolean },
	) {
		super(handle);
	}
	protected runOperation<T>(operation: () => T): Promise<T> {
		if (!this.scope.active) return Promise.reject(new Error("SQLite transaction handle is no longer active"));
		try {
			return Promise.resolve(operation());
		} catch (error) {
			return Promise.reject(error);
		}
	}
}

export class HostSqliteDatabase extends HostSqliteExecutor implements SqliteDatabase {
	readonly #access = new SerialOperationQueue();
	#closed = false;

	transaction<T>(callback: (transaction: SqliteExecutor) => Promise<T>): Promise<T> {
		return this.#access.runAsync(async () => {
			this.#check();
			native.sqliteExec(this.handle, "BEGIN IMMEDIATE");
			const scope = { active: true };
			try {
				const result = await callback(new HostSqliteTransaction(this.handle, scope));
				scope.active = false;
				native.sqliteExec(this.handle, "COMMIT");
				return result;
			} catch (error) {
				scope.active = false;
				try {
					native.sqliteExec(this.handle, "ROLLBACK");
				} catch (rollbackError) {
					throw new AggregateError([error, rollbackError], "SQLite transaction failed and rollback failed");
				}
				throw error;
			}
		});
	}

	close(): Promise<void> {
		return this.#access.run(() => {
			if (this.#closed) return;
			this.#closed = true;
			native.sqliteClose(this.handle);
		});
	}

	protected runOperation<T>(operation: () => T): Promise<T> {
		return this.#access.run(() => {
			this.#check();
			return operation();
		});
	}

	#check(): void {
		if (this.#closed) throw new Error("SQLite database is closed");
	}
}

/** Opens (creating if needed) a database file; the host sets WAL and `synchronous = NORMAL`. */
export function openHostSqliteDatabase(path: string): HostSqliteDatabase {
	return new HostSqliteDatabase(native.sqliteOpen(path));
}
