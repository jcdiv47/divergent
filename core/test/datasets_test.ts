// Datasets (vault.md "Datasets"): declarations round-trip, rows and imports are checked against them, nothing is ever
// dropped by a change, and applying an outbox entry twice changes nothing.
import { Database } from "bun:sqlite";
import { mkdirSync, rmSync } from "node:fs";
import { beforeEach, expect, test } from "bun:test";
import { clean, file, outside, roots } from "./support/host.ts";
import {
	applyWrite,
	checkRows,
	dataset,
	datasetIndex,
	type DatasetWrite,
	declarationText,
	type DefineArgs,
	importFiles,
	listDatasets,
	parseCsv,
	parseDeclaration,
	planDefine,
	planRemove,
	previewImport,
	queryDataset,
	transient,
} from "../src/agent/datasets.ts";
import { english } from "../src/agent/said.ts";

beforeEach(() => {
	clean();
	mkdirSync(`${roots.vault}/Import`);
});

const base = { id: "w1", botId: "jarvis", at: Date.UTC(2026, 11, 22) };
const SPENDING: DefineArgs = { dataset: "spending", title: "Spending", description: "What I spend, one row per purchase.", tables: { expenses: { date: "date", amount: "real", currency: "text", note: "text?" } } };

function define(args: DefineArgs): DatasetWrite {
	const plan = planDefine(args);
	const entry: DatasetWrite = { ...base, kind: "define", dataset: args.dataset, declaration: declarationText(plan.declaration), before: plan.before, ...(plan.import ? { import: plan.import } : {}) };
	applyWrite(entry);
	return entry;
}
const put = (rows: Record<string, unknown>[], source = "assistant"): DatasetWrite => ({ ...base, kind: "put", dataset: "spending", table: "expenses", rows: checkRows(dataset("spending"), "expenses", rows, (i) => `n${i}`), source });
const rows = (sql = "SELECT * FROM expenses ORDER BY id") => (JSON.parse(queryDataset("spending", sql)) as { rows: Record<string, unknown>[] }).rows;

test("the spec's declaration parses, and a written one reads back the same", () => {
	const spec = `---\nid: ds-spending\ntitle: Spending\ntables:\n  expenses:\n    columns:\n      date: date\n      amount: real\n      currency: text\n      category: text?\n      note: text?\n---\nWhat I spend, one row per purchase. Amounts are in the purchase currency.\n`;
	const parsed = parseDeclaration(spec);
	expect(parsed.id).toBe("ds-spending");
	expect(parsed.tables.expenses!.category).toEqual({ type: "text", nullable: true });
	expect(Object.keys(parsed.tables.expenses!)).toEqual(["date", "amount", "currency", "category", "note"]);
	expect(declarationText(parsed)).toBe(spec);
	const odd = { ...parsed, title: 'Money: "in" & out', description: "a\n---\nb" };
	expect(parseDeclaration(declarationText(odd))).toEqual(odd);
	expect(() => parseDeclaration("no frontmatter")).toThrow("frontmatter");
	expect(() => parseDeclaration("---\ntables:\n  t:\n    columns:\n      a: blob\n---\n")).toThrow("t.a has the type");
});

test("rows are checked against the declaration, naming the first bad field", () => {
	define(SPENDING);
	const d = dataset("spending");
	const good = { date: "2026-12-22", amount: 80, currency: "CNY" };
	const refuse = (row: Record<string, unknown>, message: string) => expect(() => checkRows(d, "expenses", [good, row], (i) => `n${i}`)).toThrow(message);
	refuse({ ...good, amount: "80" }, 'row 2: amount should be a number, not "80"');
	refuse({ ...good, date: "2026-02-30" }, "row 2: date should be a date");
	refuse({ date: "2026-12-22", amount: 1 }, "row 2: currency is empty");
	refuse({ ...good, currency: null }, "row 2: currency is empty");
	refuse({ ...good, shop: "x" }, "row 2: expenses has no column shop");
	refuse({ ...good, constructor: "x" }, "row 2: expenses has no column constructor");
	refuse({ ...good, source: "collector:health" }, "row 2: expenses has no column source");
	refuse({ ...good, id: "n0" }, "used twice");
	refuse({ ...good, note: `sk-${"a".repeat(30)}` }, "password or key");
	expect(() => checkRows(d, "constructor", [good], () => "x")).toThrow("no table constructor");
	expect(() => checkRows(d, "expenses", Array(501).fill(good), (i) => `n${i}`)).toThrow("too many");
	expect(() => dataset("../spending")).toThrow("no dataset");
});

test("adding, updating and deleting rows, each safe to apply twice", () => {
	define(SPENDING);
	const add = put([{ date: "2026-12-22", amount: 80, currency: "CNY", note: "lunch" }, { date: "2026-12-21", amount: 12.5, currency: "CNY" }]);
	applyWrite(add);
	applyWrite(add);
	expect(rows()).toEqual([
		{ id: "n0", date: "2026-12-22", amount: 80, currency: "CNY", note: "lunch", source: "assistant", updated_at: "2026-12-22T00:00:00.000Z" },
		{ id: "n1", date: "2026-12-21", amount: 12.5, currency: "CNY", note: null, source: "assistant", updated_at: "2026-12-22T00:00:00.000Z" },
	]);
	// An update that leaves an optional column out keeps it; one that empties it does.
	applyWrite(put([{ id: "n0", date: "2026-12-22", amount: 85, currency: "CNY" }]));
	expect(rows()[0]).toMatchObject({ amount: 85, note: "lunch" });
	applyWrite(put([{ id: "n0", date: "2026-12-22", amount: 85, currency: "CNY", note: null }]));
	expect(rows()[0]!.note).toBeNull();

	const plan = planRemove({ dataset: "spending", table: "expenses", ids: ["n1", "gone", "n1"] });
	expect(english(plan.title)).toBe("Delete 1 row from “Spending” (expenses)");
	expect(english(plan.detail)).toBe("2026-12-21 · 12.5 · CNY · –");
	expect(plan.ids).toEqual(["n1"]);
	// The approval covers the row as shown.
	applyWrite(put([{ id: "n1", date: "2026-12-21", amount: 99, currency: "CNY" }]));
	expect(planRemove({ dataset: "spending", table: "expenses", ids: ["n1"] }).stamp).not.toBe(plan.stamp);
	const remove: DatasetWrite = { ...base, kind: "remove", dataset: "spending", table: "expenses", ids: plan.ids, rows: plan.stamp };
	expect(() => applyWrite(remove)).toThrow("changed after you confirmed");
	expect(rows().length).toBe(2);
	const now = { ...remove, rows: planRemove({ dataset: "spending", table: "expenses", ids: ["n1"] }).stamp };
	applyWrite(now);
	applyWrite(now);
	expect(rows().map((r) => r.id)).toEqual(["n0"]);
	expect(() => planRemove({ dataset: "spending", table: "expenses", ids: ["n1"] })).toThrow("none of those rows");
});

test("a change only ever adds tables and optional columns", () => {
	define(SPENDING);
	applyWrite(put([{ date: "2026-12-22", amount: 80, currency: "CNY" }]));
	const change = (tables: Record<string, unknown>): DefineArgs => ({ dataset: "spending", tables });
	expect(() => planDefine(change({ expenses: { shop: "text" } }))).toThrow("add it as text?");
	expect(() => planDefine(change({ expenses: { amount: "text" } }))).toThrow("can't be changed");
	expect(() => planDefine(change({ expenses: { amount: "real" } }))).toThrow("changes nothing");
	expect(() => planDefine(change({ expenses: { source: "text?" } }))).toThrow("has source already");
	expect(() => planDefine(change({ 'x"; DROP TABLE expenses; --': { a: "text" } }))).toThrow("can't be a table name");
	const plan = planDefine(change({ expenses: { shop: "text?" }, budgets: { month: "text", limit_cny: "real" } }));
	expect(english(plan.title)).toBe("Change the dataset “Spending”");
	expect(english(plan.detail)).toBe("New column expenses.shop (text, optional)\nNew table budgets: month (text), limit_cny (real)");
	const entry = define(change({ expenses: { shop: "text?" }, budgets: { month: "text", limit_cny: "real" } }));
	applyWrite(entry);
	expect(Object.keys(dataset("spending").tables)).toEqual(["expenses", "budgets"]);
	expect(rows()[0]).toMatchObject({ amount: 80, shop: null });
	expect(listDatasets()).toMatchObject([{ name: "spending", title: "Spending", rows: 1, tables: [{ name: "expenses", rows: 1 }, { name: "budgets", rows: 0 }] }]);
	expect(datasetIndex()).toContain("  budgets(id, month text, limit_cny real, source, updated_at)");
});

test("CSV reads as a spreadsheet writes it", () => {
	expect(parseCsv('\uFEFFa,b\r\n"x, ""y""","line\nbreak"\r\n\r\n1,\n')).toEqual([["a", "b"], ['x, "y"', "line\nbreak"], ["1", ""]]);
	expect(parseCsv("a;b\n1,5;2")).toEqual([["a", "b"], ["1,5", "2"]]);
	expect(() => parseCsv('a\n"open')).toThrow("never closed");
});

test("importing a file: shown first, every row or none, once", () => {
	outside("vault", "Import/bank.csv", 'Date,Amount (CNY),Memo\n2026/12/1,80,lunch\n2026-12-02,"12.50",\n');
	expect(importFiles()).toEqual(["Import/bank.csv"]);
	expect(previewImport("Import/bank.csv")).toBe("2 rows. Columns: Date | Amount (CNY) | Memo\nFirst rows:\n2026/12/1 | 80 | lunch\n2026-12-02 | 12.50 | ");
	const args: DefineArgs = { dataset: "spending", title: "Spending", tables: { expenses: { date: "date", amount: "real", note: "text?" } }, import: { file: "bank.csv", table: "expenses", columns: { date: "Date", amount: "Amount (CNY)" } } };
	const plan = planDefine(args);
	expect(english(plan.detail)).toBe("expenses: date (date), amount (real), note (text, optional)\nImport 2 rows from bank.csv into expenses\ndate ← Date, amount ← Amount (CNY)\nLeft out: Memo\n2026-12-01 · 80\n2026-12-02 · 12.5");
	const entry = define(args);
	applyWrite(entry);
	expect(rows().map((r) => [r.date, r.amount, r.source])).toEqual([["2026-12-01", 80, "import:bank.csv"], ["2026-12-02", 12.5, "import:bank.csv"]]);
	// The same file again only replaces its own rows, and the card says so.
	expect(english(planDefine({ dataset: "spending", import: args.import! }).detail)).toContain("2 of them replace rows already there");
	expect(file("vault", "Import/bank.csv")).toContain("lunch");

	// Changed after it was confirmed: not imported.
	outside("vault", "Import/bank.csv", "Date,Amount (CNY),Memo\n2026-12-03,1,\n");
	expect(planDefine({ dataset: "spending", import: args.import! }).stamp).not.toBe(plan.stamp);
	// Replaying the import that already went in needs the file no more.
	applyWrite(entry);
	expect(rows().length).toBe(2);
	expect(() => applyWrite({ ...entry, at: entry.at + 1 } as DatasetWrite)).toThrow("changed after you confirmed");
	expect(rows().length).toBe(2);

	outside("vault", "Import/bank.csv", "Date,Amount (CNY),Memo\n2026-12-03,1,\n2026-12-04,lots,\n");
	expect(() => planDefine({ dataset: "spending", import: args.import! })).toThrow('bank.csv row 3: amount should be a number, not "lots"');
	expect(() => planDefine({ ...args, dataset: "other", import: { ...args.import!, columns: { date: "Date" } } })).toThrow("expenses.amount must have a value");
	expect(() => planDefine({ ...args, dataset: "other", import: { ...args.import!, columns: { date: "Day" } } })).toThrow('no column "Day"');
	for (const path of ["../Jarvis/Facts.md", "../secrets.csv", "sub/x.csv", ".hidden.csv", "missing.csv"]) expect(() => previewImport(path)).toThrow();
});

test("JSON and SQLite files import too, by their own key when one is mapped", () => {
	outside("vault", "Import/log.json", JSON.stringify([{ n: 7, day: "2026-12-01", ok: true }, { n: 8, day: "2026-12-02" }]));
	define({ dataset: "log", title: "Log", tables: { days: { day: "date", ok: "boolean?" } }, import: { file: "log.json", table: "days", columns: { id: "n", day: "day", ok: "ok" } } });
	expect(JSON.parse(queryDataset("log", "SELECT id, day, ok FROM days ORDER BY id")).rows).toEqual([{ id: "7", day: "2026-12-01", ok: 1 }, { id: "8", day: "2026-12-02", ok: null }]);

	const db = new Database(`${roots.vault}/Import/old.sqlite`, { create: true });
	db.exec("CREATE TABLE weights (day TEXT, kg REAL); INSERT INTO weights VALUES ('2026-12-01', 70.5); CREATE TABLE other (x);");
	db.close();
	expect(previewImport("Import/old.sqlite")).toContain("these tables: other, weights");
	expect(previewImport("Import/old.sqlite", "weights")).toContain("Columns: day | kg");
	const args: DefineArgs = { dataset: "weight", title: "Weight", tables: { weights: { day: "date", kg: "real" } }, import: { file: "old.sqlite", table: "weights", columns: { day: "day", kg: "kg" } } };
	expect(() => planDefine(args)).toThrow("name one with import.from");
	define({ ...args, import: { ...args.import!, from: "weights" } });
	expect(JSON.parse(queryDataset("weight", "SELECT kg FROM weights")).rows).toEqual([{ kg: 70.5 }]);
});

test("a confirmed change is only made to what was confirmed", () => {
	outside("vault", "Import/bank.csv", "Key,Date,Amount\nk1,2026-12-01,80\n");
	define({ dataset: "spending", title: "Spending", tables: { expenses: { date: "date", amount: "real" } } });
	const args: DefineArgs = { dataset: "spending", import: { file: "bank.csv", table: "expenses", columns: { id: "Key", date: "Date", amount: "Amount" } } };
	const plan = planDefine(args);
	const entry: DatasetWrite = { ...base, kind: "define", dataset: "spending", declaration: declarationText(plan.declaration), before: plan.before, import: plan.import! };
	expect(english(plan.detail)).not.toContain("replace");
	// A row with the import's id arrives while the card waits.
	applyWrite({ ...base, at: base.at + 5, kind: "put", dataset: "spending", table: "expenses", rows: [{ id: "k1", date: "2026-12-05", amount: 7 }], source: "assistant" });
	expect(planDefine(args).stamp).not.toBe(plan.stamp);
	expect(() => applyWrite(entry)).toThrow("same ids were added");
	expect(rows()[0]).toMatchObject({ id: "k1", amount: 7 });

	// Two changes made from the same declaration: the second would undo the first, so it isn't made.
	const [a, b] = ["shop", "city"].map((column): DatasetWrite => {
		const p = planDefine({ dataset: "spending", tables: { expenses: { [column]: "text?" } } });
		return { ...base, kind: "define", dataset: "spending", declaration: declarationText(p.declaration), before: p.before };
	});
	const stamp = planDefine({ dataset: "spending", tables: { expenses: { city: "text?" } } }).stamp;
	applyWrite(a!);
	applyWrite(a!);
	expect(planDefine({ dataset: "spending", tables: { expenses: { city: "text?" } } }).stamp).not.toBe(stamp);
	expect(() => applyWrite(b!)).toThrow("changed after you confirmed");
	expect(Object.keys(dataset("spending").tables.expenses!)).toEqual(["date", "amount", "shop"]);
});

test("importing into a table whose file isn't declared yet says which rows it replaces", () => {
	outside("vault", "Import/bank.csv", "Key,Date,Amount\nk1,2026-12-01,80\n");
	define({ dataset: "spending", title: "Spending", tables: { expenses: { date: "date", amount: "real" } } });
	applyWrite({ ...base, at: base.at - 5, kind: "put", dataset: "spending", table: "expenses", rows: [{ id: "k1", date: "2026-12-05", amount: 7 }], source: "assistant" });
	rmSync(`${roots.data}/spending.md`);
	const args: DefineArgs = { dataset: "spending", title: "Spending", tables: { expenses: { date: "date", amount: "real" } }, import: { file: "bank.csv", table: "expenses", columns: { id: "Key", date: "Date", amount: "Amount" } } };
	expect(english(planDefine(args).detail)).toContain("1 of them replace rows already there");
	define(args);
	expect(rows()).toMatchObject([{ id: "k1", amount: 80 }]);
});

test("a file that no longer matches its declaration is reported and not written", () => {
	define(SPENDING);
	const add = put([{ date: "2026-12-22", amount: 80, currency: "CNY" }]);
	const db = new Database(`${roots.data}/spending.sqlite`);
	db.exec("ALTER TABLE expenses RENAME COLUMN note TO remark");
	db.close();
	expect(listDatasets()[0]!.problem).toBe("expenses has no note column");
	let failure: unknown;
	try {
		applyWrite(add);
	} catch (error) {
		failure = error;
	}
	expect(String(failure)).toContain("doesn't match its declaration");
	expect(transient(failure)).toBe(false);
	expect(transient(new Error("database is locked"))).toBe(true);
	expect(() => planDefine({ dataset: "spending", tables: { expenses: { shop: "text?" } } })).toThrow("doesn't match its declaration");
});
