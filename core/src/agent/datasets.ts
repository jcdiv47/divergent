// Datasets (docs/architecture/vault.md "Datasets"): SQLite files in the vault's private `data/` folder, each declared
// by the Markdown file beside it. This module parses declarations, checks rows and changes against them, reads files
// dropped into `Import/`, and applies the outbox's dataset entries. A model never writes SQL here: it names tables,
// columns and values, and everything is checked before it is queued and again before it is written.

import { native } from "../host/native.ts";
import { decodeRows, encodeParams } from "../host/sqlite.ts";
import { looksSecret } from "./vault.ts";
import { said, type Said } from "./said.ts";

export type ColumnType = "text" | "integer" | "real" | "date" | "datetime" | "boolean";
export type Column = { type: ColumnType; nullable: boolean };
export type Tables = Record<string, Record<string, Column>>;
export type Declaration = { id: string; title: string; tables: Tables; description: string };

/** Copies one table of a file in `Import/`: `columns` maps a dataset column (or `id`) to the file's column. */
export type ImportSpec = { file: string; from?: string; table: string; columns: Record<string, string> };

/** An import as you confirmed it: the file's content and the ids of the rows it replaces, both hashed. */
export type ConfirmedImport = ImportSpec & { hash: string; replaces: string };

export type Row = Record<string, string | number | null>;

/** An outbox entry for a dataset, applied in order with the others. Applying one twice changes nothing. */
export type DatasetWrite = { id: string; dataset: string; botId: string; at: number } & (
	| { kind: "define"; declaration: string; /** The declaration it changes, hashed; null for a new dataset. */ before: string | null; import?: ConfirmedImport }
	| { kind: "put"; table: string; rows: Row[]; source: string }
	| { kind: "remove"; table: string; ids: string[]; /** The rows as you confirmed them, hashed. */ rows: string }
);

/** Something about the request or the files that trying again won't change. */
export class DatasetError extends Error {}

export const ROWS_LIMIT = 500;
/** An import runs on the agent's own thread, so it is kept to a few seconds of work. */
const IMPORT_BYTES = 10 * 1024 * 1024;
const IMPORT_ROWS = 50_000;
const TABLES_LIMIT = 32;
const COLUMNS_LIMIT = 64;
const QUERY_ROWS = 500;
const QUERY_BYTES = 24_000;

const NAME = /^[a-z][a-z0-9_-]{0,47}$/;
const IDENTIFIER = /^[a-z][a-z0-9_]{0,47}$/;
/** Columns the vault layer manages in every table. */
const MANAGED = ["id", "source", "updated_at"];
const SQL_TYPE: Record<ColumnType, string> = { text: "TEXT", integer: "INTEGER", real: "REAL", date: "TEXT", datetime: "TEXT", boolean: "INTEGER" };

const own = <T>(record: Record<string, T>, key: string): T | undefined => (Object.hasOwn(record, key) ? record[key] : undefined);
const quote = (name: string) => `"${name.replace(/"/g, '""')}"`;

// ---- declarations -----------------------------------------------------------

function parseType(text: unknown): Column | undefined {
	const m = /^(text|integer|real|date|datetime|boolean)(\?)?$/.exec(String(text).trim());
	return m === null ? undefined : { type: m[1] as ColumnType, nullable: m[2] === "?" };
}

const typeText = (c: Column) => `${c.type}${c.nullable ? "?" : ""}`;

function scalar(text: string): string {
	const t = text.trim();
	if (t.startsWith('"')) {
		try {
			return String(JSON.parse(t));
		} catch {}
	}
	return t.replace(/^'(.*)'$/, "$1");
}

/** Reads a declaration's frontmatter: nested maps of plain values, which is all of YAML a declaration uses. */
export function parseDeclaration(text: string): Declaration {
	const match = /^---\n([\s\S]*?)\n---\n?/.exec(text.replace(/\r\n/g, "\n"));
	if (match === null) throw new DatasetError("the declaration has no frontmatter");
	type Tree = Map<string, string | Tree>;
	const root: Tree = new Map();
	const stack: { indent: number; map: Tree }[] = [{ indent: -1, map: root }];
	for (const line of match[1]!.split("\n")) {
		if (!line.trim() || line.trim().startsWith("#")) continue;
		const m = /^( *)([^\s:][^:]*):(?: (.*))?$/.exec(line);
		if (m === null) throw new DatasetError(`the declaration has a line that doesn't parse: ${line.trim().slice(0, 80)}`);
		const indent = m[1]!.length;
		while (stack[stack.length - 1]!.indent >= indent) stack.pop();
		const parent = stack[stack.length - 1]!.map;
		if (m[3] !== undefined && m[3].trim() !== "") parent.set(m[2]!.trim(), scalar(m[3]));
		else {
			const map: Tree = new Map();
			parent.set(m[2]!.trim(), map);
			stack.push({ indent, map });
		}
	}
	const tables: Tables = {};
	const declared = root.get("tables");
	for (const [name, table] of declared instanceof Map ? declared : []) {
		const columns = table instanceof Map ? table.get("columns") : undefined;
		if (!(columns instanceof Map)) throw new DatasetError(`the table ${name} declares no columns`);
		tables[name] = parseColumns(name, Object.fromEntries(columns));
	}
	const title = root.get("title");
	const id = root.get("id");
	return { id: typeof id === "string" ? id : "", title: typeof title === "string" ? title : "", tables, description: text.replace(/\r\n/g, "\n").slice(match[0].length).trim() };
}

function parseColumns(table: string, columns: Record<string, unknown>): Record<string, Column> {
	if (!IDENTIFIER.test(table)) throw new DatasetError(`${table} can't be a table name: use lowercase letters, digits and underscores`);
	const out: Record<string, Column> = {};
	for (const [name, type] of Object.entries(columns)) {
		if (MANAGED.includes(name)) throw new DatasetError(`every table has ${name} already; leave it out of ${table}`);
		if (!IDENTIFIER.test(name)) throw new DatasetError(`${table}.${name} can't be a column name: use lowercase letters, digits and underscores`);
		const column = parseType(type);
		if (column === undefined) throw new DatasetError(`${table}.${name} has the type ${JSON.stringify(type)}; use text, integer, real, date, datetime or boolean, with ? when it may be empty`);
		out[name] = column;
	}
	const count = Object.keys(out).length;
	if (count === 0) throw new DatasetError(`the table ${table} needs at least one column`);
	if (count > COLUMNS_LIMIT) throw new DatasetError(`the table ${table} has ${count} columns; the most is ${COLUMNS_LIMIT}`);
	return out;
}

export function declarationText(d: Declaration): string {
	const value = (text: string) => (/^[\w][\w .,()'-]*$/.test(text) ? text : JSON.stringify(text));
	const tables = Object.entries(d.tables).map(([name, columns]) => `  ${name}:\n    columns:\n${Object.entries(columns).map(([c, t]) => `      ${c}: ${typeText(t)}`).join("\n")}`);
	return `---\nid: ${d.id}\ntitle: ${value(d.title)}\ntables:\n${tables.join("\n")}\n---\n${d.description.trim()}\n`;
}

// ---- values -----------------------------------------------------------------

function validDay(y: string, m: string, d: string): boolean {
	const date = new Date(Date.UTC(Number(y), Number(m) - 1, Number(d)));
	return date.getUTCMonth() === Number(m) - 1 && date.getUTCDate() === Number(d);
}

/** A value as its column stores it, or undefined when it doesn't fit. `lenient` reads a file's text ("80", "yes",
 * "2026/12/1") as the value it plainly is; the assistant's own rows must already have the right type. */
function fit(value: unknown, type: ColumnType, lenient: boolean): string | number | undefined {
	const text = typeof value === "string" ? value.trim() : undefined;
	switch (type) {
		case "text":
			if (typeof value === "string") return value;
			if (!lenient || value === null || value === undefined) return undefined;
			return typeof value === "object" ? JSON.stringify(value) : String(value);
		case "integer":
		case "real": {
			const n = typeof value === "number" ? value : lenient && text !== undefined && /^[+-]?(\d+\.?\d*|\.\d+)(e[+-]?\d+)?$/i.test(text) ? Number(text) : Number.NaN;
			return (type === "integer" ? Number.isSafeInteger(n) : Number.isFinite(n)) ? n : undefined;
		}
		case "boolean":
			if (typeof value === "boolean") return value ? 1 : 0;
			if (!lenient) return undefined;
			if (value === 1 || value === 0) return value;
			return text === undefined ? undefined : /^(true|yes|1)$/i.test(text) ? 1 : /^(false|no|0)$/i.test(text) ? 0 : undefined;
		case "date": {
			const m = (lenient ? /^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$/ : /^(\d{4})-(\d{2})-(\d{2})$/).exec(text ?? "");
			return m !== null && validDay(m[1]!, m[2]!, m[3]!) ? `${m[1]}-${m[2]!.padStart(2, "0")}-${m[3]!.padStart(2, "0")}` : undefined;
		}
		case "datetime": {
			const m = /^(\d{4})-(\d{2})-(\d{2})[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?(Z|[+-]\d{2}:?\d{2})?$/.exec(text ?? "");
			return m !== null && validDay(m[1]!, m[2]!, m[3]!) && Number.isFinite(Date.parse(text!.replace(" ", "T"))) ? text : undefined;
		}
	}
}

const EXPECTS: Record<ColumnType, string> = { text: "text", integer: "a whole number", real: "a number", date: "a date like 2026-12-01", datetime: "a time like 2026-12-01T09:30:00+08:00", boolean: "true or false" };

function cell(value: unknown, name: string, column: Column, where: string, lenient: boolean): string | number | null {
	const empty = value === null || value === undefined || (lenient && typeof value === "string" && value.trim() === "");
	if (empty) {
		if (!column.nullable) throw new DatasetError(`${where}: ${name} is empty, and it must have a value`);
		return null;
	}
	const fitted = fit(value, column.type, lenient);
	if (fitted === undefined) throw new DatasetError(`${where}: ${name} should be ${EXPECTS[column.type]}, not ${JSON.stringify(value)?.slice(0, 60)}`);
	if (typeof fitted === "string" && looksSecret(fitted)) throw new DatasetError(`${where}: ${name} looks like it contains a password or key; the vault never stores those`);
	return fitted;
}

/** Checks the assistant's rows against the declaration, naming the first field that doesn't fit. A nullable column left
 * out stays as it is in a row that exists, and is empty in a new one. `newId` names a row without an `id`. */
export function checkRows(d: Declaration, table: string, rows: readonly Record<string, unknown>[], newId: (index: number) => string): Row[] {
	const columns = tableOf(d, table);
	if (rows.length === 0) throw new DatasetError("there are no rows");
	if (rows.length > ROWS_LIMIT) throw new DatasetError(`${rows.length} rows are too many at once; the most is ${ROWS_LIMIT}`);
	const seen = new Set<string>();
	return rows.map((row, i) => {
		const where = `row ${i + 1}`;
		if (row === null || typeof row !== "object" || Array.isArray(row)) throw new DatasetError(`${where} isn't an object`);
		const id = row.id === undefined ? newId(i) : row.id;
		if (typeof id !== "string" || !id.trim() || id.length > 200 || looksSecret(id)) throw new DatasetError(`${where}: id should be a short text`);
		if (seen.has(id)) throw new DatasetError(`${where}: the id ${id} is used twice`);
		seen.add(id);
		const out: Row = { id };
		for (const key of Object.keys(row)) if (key !== "id" && own(columns, key) === undefined) throw new DatasetError(`${where}: ${table} has no column ${key}`);
		for (const [name, column] of Object.entries(columns)) {
			if (row[name] === undefined && column.nullable) continue;
			out[name] = cell(row[name], name, column, where, false);
		}
		return out;
	});
}

function tableOf(d: Declaration, table: string): Record<string, Column> {
	const columns = own(d.tables, table);
	if (columns === undefined) throw new DatasetError(`there is no table ${table}; the tables are ${Object.keys(d.tables).join(", ")}`);
	return columns;
}

// ---- files in Import/ ---------------------------------------------------------

/** CSV as spreadsheets write it: quoted fields, doubled quotes, line breaks inside quotes; the delimiter is the one the
 * header uses most. */
export function parseCsv(text: string): string[][] {
	const body = text.replace(/^\uFEFF/, "");
	const header = body.slice(0, body.search(/\r|\n|$/));
	const delimiter = [",", ";", "\t"].map((d) => [d, header.split(d).length] as const).sort((a, b) => b[1] - a[1])[0]![0];
	const rows: string[][] = [];
	let row: string[] = [];
	let field = "";
	let quoted = false;
	const endRow = () => {
		row.push(field);
		field = "";
		if (row.length > 1 || row[0] !== "") rows.push(row);
		row = [];
	};
	for (let i = 0; i < body.length; i++) {
		const ch = body[i]!;
		if (quoted) {
			if (ch !== '"') field += ch;
			else if (body[i + 1] === '"') field += body[++i];
			else quoted = false;
		} else if (ch === '"' && field === "") quoted = true;
		else if (ch === delimiter) {
			row.push(field);
			field = "";
		} else if (ch === "\n" || ch === "\r") {
			if (ch === "\r" && body[i + 1] === "\n") i++;
			endRow();
		} else field += ch;
	}
	if (quoted) throw new DatasetError("a quote in the file is never closed");
	if (field !== "" || row.length > 0) endRow();
	return rows;
}

export type ImportFile = { file: string; tables: string[]; from?: string; headers: string[]; rows: unknown[][]; hash: string };

/** Reads a file directly in `Import/`. A SQLite file with several tables needs `from`; without it only `tables` is
 * filled. The hash covers what would be imported, so a file changed after you confirmed is noticed. */
export function readImport(file: string, from?: string): ImportFile {
	const name = file.replace(/^Import\//, "");
	const kind = /^[^./\\][^/\\]*\.(csv|tsv|json|sqlite|sqlite3|db)$/i.exec(name)?.[1]?.toLowerCase();
	if (kind === undefined) throw new DatasetError(`${file} isn't a CSV, JSON or SQLite file in the vault's Import folder`);
	const stat = native.vaultStat("vault", `Import/${name}`);
	if (stat === "") throw new DatasetError(`there is no ${name} in the vault's Import folder`);
	if ((JSON.parse(stat) as { size: number }).size > IMPORT_BYTES) throw new DatasetError(`${name} is over ${IMPORT_BYTES / 1024 / 1024} MB, the most an import takes`);
	let tables: string[] = [];
	let headers: string[] = [];
	let rows: unknown[][] = [];
	if (kind === "csv" || kind === "tsv") {
		const [first, ...rest] = parseCsv(native.vaultRead("vault", `Import/${name}`) ?? "");
		headers = (first ?? []).map((h) => h.trim());
		rows = rest;
	} else if (kind === "json") {
		let parsed: unknown;
		try {
			parsed = JSON.parse((native.vaultRead("vault", `Import/${name}`) ?? "").replace(/^\uFEFF/, ""));
		} catch {
			throw new DatasetError(`${name} isn't valid JSON`);
		}
		if (!Array.isArray(parsed) || parsed.some((r) => r === null || typeof r !== "object" || Array.isArray(r))) throw new DatasetError(`${name} should hold a list of objects, one per row`);
		const objects = parsed as Record<string, unknown>[];
		headers = [...new Set(objects.flatMap((r) => Object.keys(r)))];
		rows = objects.map((r) => headers.map((h) => own(r, h)));
	} else {
		const handle = native.sqliteOpen(`import/${name}`, true);
		try {
			const all = (sql: string) => decodeRows(native.sqliteAll(handle, sql, ""));
			tables = all("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' ESCAPE '\\' ORDER BY name").map((r) => String(r.name));
			if (from === undefined && tables.length === 1) from = tables[0];
			if (from === undefined) return { file: name, tables, headers, rows, hash: "" };
			if (!tables.includes(from)) throw new DatasetError(`${name} has no table ${from}; it has ${tables.join(", ") || "none"}`);
			headers = all(`PRAGMA table_info(${quote(from)})`).map((r) => String(r.name));
			const read = all(`SELECT * FROM ${quote(from)} LIMIT ${IMPORT_ROWS + 1}`);
			rows = read.map((r) => headers.map((h) => (typeof r[h] === "bigint" ? String(r[h]) : r[h] instanceof Uint8Array ? null : r[h])));
		} finally {
			native.sqliteClose(handle);
		}
	}
	if (rows.length > IMPORT_ROWS) throw new DatasetError(`${name} has over ${IMPORT_ROWS.toLocaleString("en-US")} rows, the most an import takes`);
	const repeated = headers.find((h, i) => headers.indexOf(h) !== i);
	if (repeated !== undefined) throw new DatasetError(`${name} has two columns named ${JSON.stringify(repeated)}`);
	return { file: name, tables, ...(from !== undefined ? { from } : {}), headers, rows, hash: native.sha256Hex(JSON.stringify([from ?? "", headers, rows])) };
}

/** Every row of an import as the table stores it. Rows are named after the file's content, so importing the same file
 * twice changes nothing; a mapped `id` names them by the file's own key. */
export function importRows(d: Declaration, spec: ImportSpec, source: ImportFile): Row[] {
	const columns = tableOf(d, spec.table);
	const at = new Map<string, number>();
	for (const [name, header] of Object.entries(spec.columns)) {
		if (name !== "id" && own(columns, name) === undefined) throw new DatasetError(`${spec.table} has no column ${name} to import into`);
		const index = source.headers.indexOf(String(header));
		if (index < 0) throw new DatasetError(`${source.file} has no column ${JSON.stringify(header)}; it has ${source.headers.join(", ")}`);
		at.set(name, index);
	}
	const missing = Object.entries(columns).find(([name, c]) => !c.nullable && !at.has(name));
	if (missing !== undefined) throw new DatasetError(`${spec.table}.${missing[0]} must have a value, so map a column of ${source.file} to it`);
	const seen = new Set<string>();
	return source.rows.map((row, i) => {
		// The header is line 1 of a CSV, as a spreadsheet numbers it.
		const where = `${source.file} row ${i + 2}`;
		const key = at.has("id") ? row[at.get("id")!] : undefined;
		const id = at.has("id") ? (key === null || key === undefined ? "" : String(key).trim()) : `i${source.hash.slice(0, 12)}-${i + 1}`;
		if (!id || id.length > 200 || looksSecret(id)) throw new DatasetError(`${where}: id should be a short text`);
		if (seen.has(id)) throw new DatasetError(`${where}: the id ${id} is used twice`);
		seen.add(id);
		const out: Row = { id };
		for (const [name, column] of Object.entries(columns)) if (at.has(name)) out[name] = cell(row[at.get(name)!], name, column, where, true);
		return out;
	});
}

// ---- the files ----------------------------------------------------------------

type Db = { exec(sql: string): void; run(sql: string, params: readonly (string | number | null)[]): number; all(sql: string, params?: readonly (string | number | null)[]): Record<string, unknown>[] };

function withDb<T>(name: string, readOnly: boolean, use: (db: Db) => T): T {
	const handle = native.sqliteOpen(`data/${name}.sqlite`, readOnly);
	try {
		return use({
			exec: (sql) => native.sqliteExec(handle, sql),
			run: (sql, params) => native.sqliteRun(handle, sql, encodeParams(params)),
			all: (sql, params = []) => decodeRows(native.sqliteAll(handle, sql, encodeParams(params))),
		});
	} finally {
		native.sqliteClose(handle);
	}
}

const exists = (name: string) => native.vaultStat("data", `${name}.sqlite`) !== "";

const digest = (value: unknown) => native.sha256Hex(JSON.stringify(value));
const hasTable = (db: Db, table: string) => db.all("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", [table]).length > 0;

/** The ids of the rows already in a table that an import would replace, in order. */
function replacedIds(db: Db, table: string, rows: readonly Row[]): string[] {
	const there = new Set(db.all(`SELECT id FROM ${quote(table)}`).map((r) => String(r.id)));
	return rows.map((r) => String(r.id)).filter((id) => there.has(id)).sort();
}

function rowsById(db: Db, table: string, ids: readonly string[]): Record<string, unknown>[] {
	return db.all(`SELECT * FROM ${quote(table)} WHERE id IN (${ids.map(() => "?").join(", ")}) ORDER BY id`, ids);
}

/** What of a table's file doesn't match its declaration, in words; undefined when it matches. */
function mismatch(db: Db, table: string, columns: Record<string, Column>): string | undefined {
	const actual = new Map(db.all(`PRAGMA table_info(${quote(table)})`).map((r) => [String(r.name), r]));
	if (actual.size === 0) return `the table ${table} is missing`;
	for (const name of MANAGED) if (!actual.has(name)) return `${table} has no ${name} column`;
	if (Number(actual.get("id")!.pk) !== 1 || [...actual.values()].filter((r) => Number(r.pk) > 0).length !== 1) return `${table}.id isn't its key`;
	for (const [name, column] of Object.entries(columns)) {
		const found = actual.get(name);
		if (found === undefined) return `${table} has no ${name} column`;
		if (String(found.type).toUpperCase() !== SQL_TYPE[column.type]) return `${table}.${name} holds ${String(found.type) || "untyped values"}, not ${column.type}`;
	}
	const extra = [...actual.keys()].find((name) => !MANAGED.includes(name) && own(columns, name) === undefined);
	return extra === undefined ? undefined : `${table} has the column ${extra}, which isn't declared`;
}

/** A declared dataset, or an error that says what there is. */
export function dataset(name: string): Declaration {
	const text = NAME.test(name) ? native.vaultRead("data", `${name}.md`) : null;
	if (text === null || text === undefined || !exists(name)) throw new DatasetError(`there is no dataset ${name}; the datasets are ${names().join(", ") || "none yet"}`);
	return parseDeclaration(text);
}

export function names(): string[] {
	const listing = JSON.parse(native.vaultList("data", ".", false) || "[]") as { path: string; dir: boolean }[];
	return listing.filter((e) => !e.dir && e.path.endsWith(".md") && NAME.test(e.path.slice(0, -3)) && exists(e.path.slice(0, -3))).map((e) => e.path.slice(0, -3)).sort();
}

export type DatasetInfo = { name: string; title: string; rows: number; bytes: number; tables: { name: string; rows: number }[]; problem?: string };

/** Every dataset as Settings lists it. */
export function listDatasets(): DatasetInfo[] {
	return names().map((name) => {
		const bytes = (JSON.parse(native.vaultStat("data", `${name}.sqlite`)) as { size: number }).size;
		try {
			const d = dataset(name);
			return withDb(name, true, (db) => {
				let problem: string | undefined;
				const tables = Object.entries(d.tables).map(([table, columns]) => {
					const wrong = mismatch(db, table, columns);
					problem ??= wrong;
					return { name: table, rows: hasTable(db, table) ? Number(db.all(`SELECT count(*) AS n FROM ${quote(table)}`)[0]!.n) : 0 };
				});
				return { name, title: d.title || name, rows: tables.reduce((n, t) => n + t.rows, 0), bytes, tables, ...(problem !== undefined ? { problem } : {}) };
			});
		} catch (error) {
			return { name, title: name, rows: 0, bytes, tables: [], problem: error instanceof Error ? error.message : String(error) };
		}
	});
}

/** The datasets a prompt lists: one line each, with the columns a query can use. */
export function datasetIndex(): string {
	return names()
		.flatMap((name) => {
			try {
				const d = dataset(name);
				const about = d.description.replace(/\s+/g, " ").slice(0, 160);
				return [`- ${name} (${d.title})${about ? `: ${about}` : ""}\n${Object.entries(d.tables).map(([t, c]) => `  ${t}(id, ${Object.entries(c).map(([n, k]) => `${n} ${typeText(k)}`).join(", ")}, source, updated_at)`).join("\n")}`];
			} catch {
				return [];
			}
		})
		.join("\n");
}

/** `vault_query`: one read-only query. The host lets it read this file only, and stops it when it runs long. */
export function queryDataset(name: string, sql: string): string {
	dataset(name);
	return native.datasetQuery(`${name}.sqlite`, sql, QUERY_ROWS, QUERY_BYTES);
}

/** The files waiting in `Import/`. */
export function importFiles(): string[] {
	const listing = JSON.parse(native.vaultList("vault", "Import", false) || "[]") as { path: string; dir: boolean }[];
	return listing.filter((e) => !e.dir && /^Import\/[^./][^/]*\.(csv|tsv|json|sqlite|sqlite3|db)$/i.test(e.path)).map((e) => e.path).sort();
}

const short = (value: unknown) => (value === null || value === undefined ? "–" : String(value).replace(/\s+/g, " ").slice(0, 40));

/** What a file in `Import/` holds: its columns and first rows. */
export function previewImport(file: string, from?: string): string {
	const source = readImport(file, from);
	if (source.tables.length > 1 && source.from === undefined) return `${source.file} is a SQLite file with these tables: ${source.tables.join(", ")}. Open one as Import/${source.file}#<table>.`;
	const sample = source.rows.slice(0, 5).map((r) => r.map(short).join(" | "));
	return `${source.rows.length} rows. Columns: ${source.headers.join(" | ")}\nFirst rows:\n${sample.join("\n")}`;
}

// ---- changes --------------------------------------------------------------------

export type DefineArgs = { dataset: string; title?: string; tables?: Record<string, unknown>; description?: string; import?: { file: string; from?: string; table: string; columns: Record<string, unknown> } };

export type Plan = { title: Said; detail: Said; /** What the approval covers beyond the arguments. */ stamp: string };

/** Checks a `vault_define` against what exists: a new dataset, or an existing one that gains tables and nullable
 * columns. What the call leaves out stays, so nothing is ever dropped here. */
export function planDefine(args: DefineArgs): Plan & { declaration: Declaration; before: string | null; import?: ConfirmedImport } {
	const name = String(args.dataset ?? "");
	if (!NAME.test(name)) throw new DatasetError(`${name || "that"} can't be a dataset name: use a short lowercase name like spending`);
	const known = native.vaultRead("data", `${name}.md`) ?? null;
	const before = known === null ? undefined : parseDeclaration(known);
	const tables: Tables = Object.fromEntries(Object.entries(before?.tables ?? {}).map(([t, c]) => [t, { ...c }]));
	const lines: Said[] = [];
	for (const [table, value] of Object.entries(args.tables ?? {})) {
		if (value === null || typeof value !== "object" || Array.isArray(value)) throw new DatasetError(`give ${table} as an object of column names and types`);
		// The declaration file nests columns under `columns`; accept that shape too.
		const inner = (value as { columns?: unknown }).columns;
		const columns = parseColumns(table, (inner !== null && typeof inner === "object" ? inner : value) as Record<string, unknown>);
		const old = own(tables, table);
		if (old === undefined) {
			tables[table] = columns;
			lines.push(said(before === undefined ? "dataset.table" : "dataset.newTable", { table, columns: { list: Object.entries(columns).map(([c, t]) => said(t.nullable ? "dataset.columnOptional" : "dataset.column", { name: c, type: t.type })) } }));
			continue;
		}
		for (const [c, column] of Object.entries(columns)) {
			const was = own(old, c);
			if (was === undefined) {
				if (!column.nullable) throw new DatasetError(`${table}.${c} would be empty in the rows already there; add it as ${column.type}?`);
				old[c] = column;
				lines.push(said("dataset.newColumn", { table, column: c, type: column.type }));
			} else if (typeText(was) !== typeText(column)) throw new DatasetError(`${table}.${c} is ${typeText(was)}; a column's type can't be changed here`);
		}
	}
	if (Object.keys(tables).length === 0) throw new DatasetError("give at least one table with its columns");
	if (Object.keys(tables).length > TABLES_LIMIT) throw new DatasetError(`a dataset holds up to ${TABLES_LIMIT} tables`);
	const title = (args.title ?? before?.title ?? "").trim().replace(/\s+/g, " ").slice(0, 80);
	if (!title) throw new DatasetError("give the dataset a title");
	const description = (args.description ?? before?.description ?? "").trim().slice(0, 2000);
	if (looksSecret(`${title}\n${description}`)) throw new DatasetError("the description looks like it contains a password or key; the vault never stores those");
	if (before !== undefined && title !== before.title) lines.push(said("dataset.newTitle", { title }));
	if (description !== (before?.description ?? "")) lines.push(description);
	const declaration: Declaration = { id: before?.id || `ds-${name}`, title, tables, description };
	if (exists(name))
		withDb(name, true, (db) => {
			for (const [table, columns] of Object.entries(before?.tables ?? tables)) {
				const wrong = before !== undefined || hasTable(db, table) ? mismatch(db, table, columns) : undefined;
				if (wrong !== undefined) throw new DatasetError(`the dataset's file doesn't match its declaration: ${wrong}`);
			}
		});
	let spec: ConfirmedImport | undefined;
	if (args.import !== undefined) {
		const { file, from, table, columns } = args.import;
		const source = readImport(String(file ?? ""), from);
		if (source.hash === "") throw new DatasetError(`${source.file} has several tables (${source.tables.join(", ")}); name one with import.from`);
		spec = { file: source.file, ...(source.from !== undefined ? { from: source.from } : {}), table: String(table ?? ""), columns: Object.fromEntries(Object.entries(columns ?? {}).map(([k, v]) => [k, String(v)])), hash: source.hash, replaces: digest([]) };
		const rows = importRows(declaration, spec, source);
		if (rows.length === 0) throw new DatasetError(`${source.file} has no rows`);
		const mapped = Object.keys(spec.columns);
		const target = spec.table;
		if (exists(name)) {
			// The file's own tables count, not the declared ones: it may not be declared yet.
			const updated = withDb(name, true, (db) => (hasTable(db, target) ? replacedIds(db, target, rows) : []));
			spec.replaces = digest(updated);
			if (updated.length > 0) lines.push(said("dataset.replaces", { count: updated.length.toLocaleString("en-US") }));
		}
		lines.push(said(rows.length === 1 ? "dataset.import.one" : "dataset.import.other", { count: rows.length.toLocaleString("en-US"), file: `${source.file}${source.from ? ` (${source.from})` : ""}`, table: spec.table }));
		lines.push(mapped.map((c) => `${c} ← ${spec!.columns[c]}`).join(", "));
		const unused = source.headers.filter((h) => !Object.values(spec!.columns).includes(h));
		if (unused.length) lines.push(said("dataset.leftOut", { columns: unused.join(", ") }));
		lines.push(...rows.slice(0, 3).map((r) => mapped.map((c) => short(r[c])).join(" · ")));
	}
	if (lines.length === 0) throw new DatasetError("that changes nothing");
	// The approval covers the change the card shows: what is declared now, what will be, and what an import replaces.
	const stamp = digest([known, declarationText(declaration), spec?.hash ?? null, spec?.replaces ?? null]);
	return { title: said(before === undefined ? "dataset.create" : "dataset.change", { title }), detail: { lines }, stamp, declaration, before: known === null ? null : digest(known), ...(spec !== undefined ? { import: spec } : {}) };
}

/** Checks a `vault_remove_rows` and shows the rows it would delete. */
export function planRemove(args: { dataset: string; table: string; ids: string[] }): Plan & { ids: string[] } {
	const d = dataset(args.dataset);
	const columns = Object.keys(tableOf(d, args.table));
	const ids = [...new Set((args.ids ?? []).map(String))];
	if (ids.length === 0) throw new DatasetError("give the ids of the rows to delete");
	if (ids.length > ROWS_LIMIT) throw new DatasetError(`${ids.length} rows are too many at once; the most is ${ROWS_LIMIT}`);
	return withDb(args.dataset, true, (db) => {
		const wrong = mismatch(db, args.table, tableOf(d, args.table));
		if (wrong !== undefined) throw new DatasetError(`the dataset's file doesn't match its declaration: ${wrong}`);
		const rows = rowsById(db, args.table, ids);
		if (rows.length === 0) throw new DatasetError(`${args.table} has none of those rows`);
		const shown = rows.slice(0, 10).map((r) => columns.map((c) => short(r[c])).join(" · "));
		const more = rows.length > 10 ? [said("dataset.more", { count: rows.length - 10 })] : [];
		// The card shows these rows as they are: one edited while it waits is a different question.
		return { title: said(rows.length === 1 ? "dataset.delete.one" : "dataset.delete.other", { count: rows.length, title: d.title, table: args.table }), detail: { lines: [...shown, ...more] }, stamp: digest(rows), ids: rows.map((r) => String(r.id)) };
	});
}

/** The tools whose calls ask first with a card drawn from the data. */
export const PLANNED_TOOLS = new Set(["vault_define", "vault_remove_rows"]);

/** The memo the gate keeps a call's stamp in; the tool, the same task, acts only on a plan that still has it. */
export const PLAN_STAMP = "data.stamp";

/** The card and the stamp for a dataset call that asks first; undefined for any other tool. */
export function planDataset(tool: string, args: Record<string, unknown>): Plan | undefined {
	if (tool === "vault_define") return planDefine(args as DefineArgs);
	if (tool === "vault_remove_rows") return planRemove(args as { dataset: string; table: string; ids: string[] });
	return undefined;
}

// ---- the materializer ---------------------------------------------------------------

function put(db: Db, table: string, rows: readonly Row[], source: string, at: string): void {
	for (const row of rows) {
		const names = Object.keys(row);
		const all = [...names, "source", "updated_at"];
		db.run(
			`INSERT INTO ${quote(table)} (${all.map(quote).join(", ")}) VALUES (${all.map(() => "?").join(", ")}) ON CONFLICT (id) DO UPDATE SET ${all.filter((n) => n !== "id").map((n) => `${quote(n)} = excluded.${quote(n)}`).join(", ")}`,
			[...names.map((n) => row[n]!), source, at],
		);
	}
}

/** Applies one outbox entry in one transaction on the dataset's file. */
export function applyWrite(entry: DatasetWrite): void {
	const at = new Date(entry.at).toISOString();
	const transaction = (name: string, change: (db: Db) => void) =>
		withDb(name, false, (db) => {
			db.exec("BEGIN IMMEDIATE");
			try {
				change(db);
				db.exec("COMMIT");
			} catch (error) {
				try {
					db.exec("ROLLBACK");
				} catch {}
				throw error;
			}
		});
	if (entry.kind === "define") {
		const d = parseDeclaration(entry.declaration);
		// The file is as it was when you confirmed, or a run before a crash already wrote it.
		const current = native.vaultRead("data", `${entry.dataset}.md`) ?? null;
		if (current !== entry.declaration && (current === null ? null : digest(current)) !== entry.before) throw new DatasetError("the dataset changed after you confirmed this");
		const { import: spec } = entry;
		const source = spec && `import:${spec.file}`;
		// Rows go in in one transaction, so one of them says all are there.
		const imported = (db: Db) => hasTable(db, spec!.table) && db.all(`SELECT 1 FROM ${quote(spec!.table)} WHERE "source" = ? AND "updated_at" = ? LIMIT 1`, [source!, at]).length > 0;
		const done = spec !== undefined && exists(entry.dataset) && withDb(entry.dataset, true, imported);
		let rows: Row[] = [];
		if (entry.import !== undefined && !done) {
			const source = readImport(entry.import.file, entry.import.from);
			if (source.hash !== entry.import.hash) throw new DatasetError(`${source.file} changed after you confirmed the import`);
			rows = importRows(d, entry.import, source);
		}
		transaction(entry.dataset, (db) => {
			for (const [table, columns] of Object.entries(d.tables)) {
				const column = ([name, c]: [string, Column]) => `${quote(name)} ${SQL_TYPE[c.type]}${c.nullable ? "" : " NOT NULL"}`;
				db.exec(`CREATE TABLE IF NOT EXISTS ${quote(table)} ("id" TEXT PRIMARY KEY NOT NULL, ${Object.entries(columns).map(column).join(", ")}, "source" TEXT NOT NULL, "updated_at" TEXT NOT NULL)`);
				const there = new Set(db.all(`PRAGMA table_info(${quote(table)})`).map((r) => String(r.name)));
				for (const [name, c] of Object.entries(columns)) if (!there.has(name) && c.nullable) db.exec(`ALTER TABLE ${quote(table)} ADD COLUMN ${column([name, c])}`);
				const wrong = mismatch(db, table, columns);
				if (wrong !== undefined) throw new DatasetError(`the dataset's file doesn't match its declaration: ${wrong}`);
			}
			if (spec !== undefined && !done) {
				if (digest(replacedIds(db, spec.table, rows)) !== spec.replaces) throw new DatasetError("rows with the same ids were added or removed after you confirmed the import");
				put(db, spec.table, rows, source!, at);
			}
		});
		native.vaultWrite("data", `${entry.dataset}.md`, entry.declaration);
		return;
	}
	const columns = tableOf(dataset(entry.dataset), entry.table);
	transaction(entry.dataset, (db) => {
		const wrong = mismatch(db, entry.table, columns);
		if (wrong !== undefined) throw new DatasetError(`the dataset's file doesn't match its declaration: ${wrong}`);
		if (entry.kind === "put") put(db, entry.table, entry.rows, entry.source, at);
		else {
			// None left: a run before a crash already deleted them.
			const there = rowsById(db, entry.table, entry.ids);
			if (there.length > 0 && digest(there) !== entry.rows) throw new DatasetError("those rows changed after you confirmed deleting them");
			for (const id of entry.ids) db.run(`DELETE FROM ${quote(entry.table)} WHERE id = ?`, [id]);
		}
	});
}

/** Whether a failed write may succeed later (the file is busy, the disk is full), so its entry waits. */
export function transient(error: unknown): boolean {
	return !(error instanceof DatasetError) && /locked|busy|disk|full|I\/O|readonly/i.test(error instanceof Error ? error.message : String(error));
}
