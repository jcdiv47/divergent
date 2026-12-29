// The real core on the real host, with Pi's scripted model in place of the providers. For tests and measurements only.
import "../../../core/src/host/polyfills.ts";
import { fauxAssistantMessage, fauxProvider, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import { App } from "../../../core/src/agent/app.ts";
import { pendingApprovals } from "../../../core/src/agent/approvals.ts";
import { queryDataset } from "../../../core/src/agent/datasets.ts";
import { native } from "../../../core/src/host/native.ts";
const opts = JSON.parse(globalThis.__hostBoot).options as { tps?: number };
const app = new App();
const ref = { provider: "faux", modelId: "m" };
const faux = fauxProvider({ provider: "faux", models: [{ id: "m", contextWindow: 200_000 }], ...(opts.tps ? { tokensPerSecond: opts.tps, tokenSize: { min: 3, max: 5 } } : {}) } as never);
app.models.models.setProvider(faux.provider);
app.models.resolve = (() => ref) as never;
app.models.thinking = (() => "off") as never;
const WORDS = "harbour lantern copper meadow violin orchard granite saffron timber glacier compass velvet thunder pepper canyon whisper amber falcon mosaic river 京都旅行 天气预报 会议记录".split(" ");
let seed = 7;
const word = () => WORDS[(seed = (Math.imul(seed, 1103515245) + 12345) >>> 0) % 65521 % WORDS.length]!;
const prose = (n: number) => Array.from({ length: n }, word).join(" ");
const textOf = (m: any): string => (typeof m?.content === "string" ? m.content : (m?.content ?? []).map((c: any) => c.text ?? "").join(""));
const answer: any = (request: any) => {
	faux.appendResponses([answer]);
	// The core adds a turn note at the end: what counts is the newest tool result or input of yours.
	const back = [...request.messages].reverse();
	const last = back.find((m: any) => m.role === "toolResult" || /TOOL \w+ \{|LONG \d|number\d|Look at/.test(textOf(m)));
	const said = textOf(last);
	if (last?.role === "toolResult") return fauxAssistantMessage(`Tool said: ${said.slice(0, 200)}`);
	const tool = /TOOL (\w+) (\{.*\}) END/.exec(said);
	if (tool) return fauxAssistantMessage([fauxToolCall(tool[1]!, JSON.parse(tool[2]!))], { stopReason: "toolUse" });
	const long = /LONG (\d+)/.exec(said);
	return fauxAssistantMessage(long ? `begin ${prose(Number(long[1]))} finished` : prose(170));
};
faux.setResponses([answer]);
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
let n = 0;
const run = Math.floor(Math.random() * 1e9);
const replies = new Map<string, any>();
const emit = native.emit;
native.emit = (json: string) => { const m = JSON.parse(json); if (m.type === "reply") replies.set(m.requestId, m); emit(json); };
const client = async (m: object): Promise<any> => {
	const requestId = `p${run}-${++n}`;
	await app.client({ requestId, botId: "jarvis", ...m } as never);
	for (let i = 0; i < 400 && !replies.has(requestId); i++) await sleep(i < 50 ? 0 : 5);
	const reply = replies.get(requestId);
	replies.delete(requestId);
	if (reply?.ok === false) throw new Error(`${(m as any).type}: ${JSON.stringify(reply)}`);
	return reply?.value ?? reply?.result ?? reply?.data;
};
async function idle() { for (let i = 0; i < 60000 && app.isBusy("jarvis"); i++) await sleep(i < 50 ? 0 : 5); }
const step = (s: string) => native.log("warn", `step ${s} @${Math.round(native.now())}`);
async function turn(text: string, more: object = {}) { await client({ type: "submit", text, ...more }); await sleep(0); await idle(); }
const conv = () => (app as any).prefsCache.bots[0].conversationId as number;
async function allow() { for (let i = 0; i < 2000 && pendingApprovals.size === 0; i++) await sleep(2); for (const id of [...pendingApprovals.keys()]) await client({ type: "approval", id, allow: true, authenticated: true }); await idle(); }
const pct = (a: number[], p: number) => +(a.sort((x, y) => x - y)[Math.floor(a.length * p)]!).toFixed(2);
const ops: Record<string, (m: any) => Promise<unknown>> = {
	async turns(m) {
		const times: number[] = [];
		for (let i = 0; i < m.n; i++) { const t = native.now(); await turn(`${prose(40)} number${i}`); times.push(native.now() - t); }
		return { n: m.n, p50: pct(times, 0.5), p95: pct(times, 0.95), total: Math.round(times.reduce((a, b) => a + b, 0)) };
	},
	/** Where the time of a turn goes: each host call and SQL statement, per turn. */
	async profile(m) {
		const seen = new Map<string, { calls: number; ms: number; chars: number }>();
		const n: any = native;
		const plain: Record<string, any> = {};
		for (const name of Object.keys(n)) {
			if (typeof n[name] !== "function" || ["now", "log"].includes(name)) continue;
			plain[name] = n[name];
			n[name] = (...a: any[]) => {
				const t = plain.now?.() ?? n.now();
				const r = plain[name](...a);
				const key = name.startsWith("sqlite") && name !== "sqliteClose" ? `${name} ${String(a[1]).replace(/\s+/g, " ").slice(0, m.width ?? 160)}` : name;
				const s = seen.get(key) ?? { calls: 0, ms: 0, chars: 0 };
				s.calls++; s.ms += n.now() - t; s.chars += typeof r === "string" ? r.length : name === "emit" ? a[0].length : 0;
				seen.set(key, s);
				return r;
			};
		}
		const start = n.now();
		for (let i = 0; i < m.n; i++) await turn(`${prose(40)} profile${i}`);
		const total = n.now() - start;
		for (const name of Object.keys(plain)) n[name] = plain[name];
		const rows = [...seen].map(([what, s]) => ({ what, calls: +(s.calls / m.n).toFixed(1), ms: +(s.ms / m.n).toFixed(3), chars: Math.round(s.chars / m.n) })).sort((a, b) => b.ms - a.ms);
		return { msPerTurn: +(total / m.n).toFixed(1), inHost: +(rows.reduce((a, r) => a + r.ms, 0)).toFixed(1), top: rows.slice(0, 14) };
	},
	async search(m) {
		await (app as any).indexRecall(conv());
		const time = async (f: () => unknown) => { const t: number[] = []; let r: any; for (let i = 0; i < m.n; i++) { const s = native.now(); r = await f(); t.push(native.now() - s); } return { ms: pct(t, 0.5), hits: r.length }; };
		const recall = (app as any).recall;
		return { fts: await time(() => recall.holding(conv(), "falcon mosaic", 30)), cjk: await time(() => recall.holding(conv(), "天气预报", 30)), thread: await time(() => client({ type: "search", query: "number7" })) };
	},
	async files(m) {
		const out: Record<string, unknown> = {};
		for (let i = 0; i < 20; i++) await client({ type: "note-save", draftId: `note${i}`, title: `Trip ${i} 京都`, body: `Body ${i}\n${"line\n".repeat(i * 20)}`, tags: ["trip"] });
		await client({ type: "note-delete", id: "note3" });
		await client({ type: "note-save", id: "note4", title: "Trip 4 京都", body: "changed" });
		await client({ type: "memory-edit", op: "add", id: "fact01", text: "Likes window seats" });
		await client({ type: "skill-save", name: "packing", description: "How to pack", body: "Roll, don't fold." });
		step("notes done"); for (const [id, name, data] of [["ph1", "photo.png", m.png], ["doc1", "list.txt", btoa("eggs and milk")]]) await client({ type: "attach", id, name, part: 0, parts: 1, data });
		await turn("Look at these", { attachments: ["ph1", "doc1"] });
		step("turn done"); native.vaultWrite("vault", "Import/bank.csv", "Date,Amount\n2026-12-01,80\n2026-12-02,20.5\n");
		native.vaultWriteBase64("Import/old.sqlite", m.sqlite);
		const define = (dataset: string, file: string) => `TOOL vault_define ${JSON.stringify({ dataset, title: dataset, tables: { expenses: { date: "date", amount: "real" } }, import: { file, table: "expenses", columns: { date: "Date", amount: "Amount" } } })} END`;
		for (const [d, f] of [["spending", "bank.csv"], ["older", "old.sqlite"]]) { await client({ type: "submit", text: define(d!, f!) }); await allow(); step(`${d} done`); }
		await client({ type: "submit", text: `TOOL vault_append ${JSON.stringify({ dataset: "spending", table: "expenses", rows: [{ date: "2026-12-22", amount: 12 }] })} END` });
		await sleep(50); if (pendingApprovals.size) await allow(); await idle();
		step("appended"); await app.materialize();
		return { ...out, ...(await ops.look!({})) as object };
	},
	async look() {
		const notes = (await client({ type: "notes" })) as any[];
		const library = (await client({ type: "library" })) as any;
		const vault = await client({ type: "vault" });
		const guard = (sql: string) => { try { return queryDataset("spending", sql); } catch (e) { return String(e); } };
		return {
			notes: notes.map((x) => [x.id, x.title, x.version]).sort(),
			facts: (await client({ type: "memory" })).facts.map((f: any) => [f.id, f.text]),
			skills: await client({ type: "skills" }),
			files: library.files.map((f: any) => [f.name, f.kind, f.size]).sort(),
			thumbs: (await Promise.all(library.files.filter((f: any) => f.kind === "photo").map((f: any) => client({ type: "asset", id: f.id, part: 0, thumb: true })))).map((t: any) => JSON.stringify(t).length > 200),
			datasets: vault.datasetList.map(({ bytes, ...d }: any) => d),
			rows: ["spending", "older"].map((d) => queryDataset(d, "SELECT date, amount, source FROM expenses ORDER BY date")),
			guards: ["DELETE FROM expenses", "ATTACH DATABASE '/tmp/x' AS o", "PRAGMA key = 'x'", "PRAGMA cipher_version", "SELECT * FROM pragma_database_list", "SELECT sqlcipher_export('main')"].map(guard),
			escapes: ["../x", "/etc/passwd", "a/../../x"].map((p) => { try { native.vaultRead("vault", p); return "read"; } catch (e) { return String(e); } }),
			tree: (JSON.parse(native.vaultList("vault", ".", true)) as any[]).map((e) => [e.path.replace(/20\d\d-\d\d(-\d\d)?/g, "DATE"), e.dir]).sort(),
		};
	},
	async slow(m) { void turn(`LONG ${m.words}`); return "asked"; },
	async settle() {
		await idle();
		const c: any = await app.harness.conversation(conv() as never, {} as never).catch(() => undefined);
		const items = ((await client({ type: "thread-history", around: 1e6 }).catch((e) => String(e))) as any);
		return Array.isArray(items) ? items.map((i: any) => [i.kind, String(i.text ?? "").length, String(i.text ?? "").startsWith("begin"), String(i.text ?? "").endsWith("finished")]) : [items, !!c];
	},
	async mark() { return native.vaultRead("vault", "Import/README.md")?.length; },
};
const queue: string[] = [];
let ready = false, working = false;
async function drain() {
	if (!ready || working) return;
	working = true;
	while (queue.length) {
		const m = JSON.parse(queue.shift()!);
		const t = native.now();
		try { native.emit(JSON.stringify({ type: "probe", op: m.op, ms: 0, value: await ops[m.op]!(m), took: Math.round(native.now() - t) })); }
		catch (e: any) { native.emit(JSON.stringify({ type: "probe", op: m.op, error: `${e?.message}\n${e?.stack}` })); }
	}
	working = false;
}
(globalThis as any).__divergent = { client(json: string) { queue.push(json); void drain(); } };
app.open().then(() => { ready = true; native.emit(JSON.stringify({ type: "ready" })); void app.client({ type: "hello" } as never); void drain(); }, (e) => native.emit(JSON.stringify({ type: "fatal", message: `${e?.message}\n${e?.stack}` })));
