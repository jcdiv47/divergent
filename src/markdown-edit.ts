// Formatting Markdown source as it is written: a text, what is selected in it and a command give one replaced range and
// the selection after it. Positions are UTF-16 units, as an input's are. Nothing here draws or touches an input.

export type Selection = { start: number; end: number };

/** Puts `insert` in place of `from..to`, then selects `start..end` of the new text. */
export type Edit = Selection & { from: number; to: number; insert: string };

export type Command = "heading" | "bold" | "italic" | "strikethrough" | "bulleted" | "numbered" | "checklist" | "outdent" | "indent" | "link" | "quote" | "code";

type Mark = "bold" | "italic" | "strikethrough" | "code" | "link";
type ListKind = "bulleted" | "numbered" | "checklist";

export const applied = (text: string, edit: Edit) => text.slice(0, edit.from) + edit.insert + text.slice(edit.to);

// ---- lines --------------------------------------------------------------------

type Line = {
	from: number;
	to: number;
	/** The `>`s it starts with, and how deep its text is indented after them, in columns. */
	quote: string;
	column: number;
	/** What its marker makes it. */
	kind: ListKind | "heading" | null;
	/** A heading's level, or a numbered item's number. */
	number: number;
	/** The marker as a next item repeats it: `-`, `*`, `+`, or what follows the number. */
	sign: string;
	/** Where the marker starts, and where the text after it does. */
	marker: number;
	text: number;
	/** Nothing after the marker. */
	empty: boolean;
};

const PREFIX = /^((?: {0,3}>[ \t]?)*)([ \t]*)(?:([-*+])(?:[ \t]+|$)(\[[ xX]\](?:[ \t]+|$))?|(\d{1,9})([.)])(?:[ \t]+|$)|(#{1,6})(?:[ \t]+|$))?/;
const RULE = /^[ \t]*([-*_])(?:[ \t]*\1){2,}[ \t]*$/;

const columns = (space: string) => [...space].reduce((n, c) => (c === "\t" ? n + 4 - (n % 4) : n + 1), 0);

/** The line `at` is in. */
function lineAt(text: string, at: number): Line {
	const from = at === 0 ? 0 : text.lastIndexOf("\n", at - 1) + 1;
	const end = text.indexOf("\n", at);
	const to = end < 0 ? text.length : end;
	const source = text.slice(from, to);
	const [whole, quote = "", space = "", bullet, box, number, dot, hashes] = PREFIX.exec(source)!;
	const marked = !RULE.test(source.slice(quote.length));
	const kind = !marked ? null : bullet ? (box ? "checklist" : "bulleted") : number ? "numbered" : hashes ? "heading" : null;
	const marker = from + quote.length + space.length;
	const start = kind ? from + whole.length : marker;
	return { from, to, quote, column: columns(space), kind, number: number ? Number(number) : (hashes?.length ?? 0), sign: bullet ?? dot ?? "", marker, text: start, empty: text.slice(start, to).trim() === "" };
}

const above = (text: string, line: Line) => (line.from === 0 ? null : lineAt(text, line.from - 1));
const below = (text: string, line: Line) => (line.to === text.length ? null : lineAt(text, line.to + 1));

const isItem = (line: Line) => line.kind !== null && line.kind !== "heading";
const isBlank = (line: Line) => line.empty && line.kind === null;

/** The lines a selection is on. One that ends as a line starts isn't on that line. */
function linesOf(text: string, { start, end }: Selection): Line[] {
	const lines = [lineAt(text, start)];
	for (let next = below(text, lines[0]!); next && next.from < end; next = below(text, next)) lines.push(next);
	return lines;
}

/** The lines a command writes to: those with text, or all of them where none has any. */
function written(lines: Line[]): Line[] {
	const some = lines.filter((line) => !isBlank(line));
	return some.length > 0 ? some : lines;
}

/** The item of the same list before `line`, were it `column` deep. */
function siblingAbove(text: string, line: Line, column: number): Line | null {
	for (let up = above(text, line); up; up = above(text, up)) {
		if (isBlank(up) || up.column > column) continue;
		return isItem(up) && up.column === column ? up : null;
	}
	return null;
}

/** The number an item gets `column` deep under what is above it. */
function numberAt(text: string, line: Line, column: number): number {
	const before = siblingAbove(text, line, column);
	return before?.kind === "numbered" ? before.number + 1 : 1;
}

// ---- changes ------------------------------------------------------------------

/** A position where a change starts goes after what is put in, or stays before it (`before`: a closing mark). */
type Change = { from: number; to: number; insert: string; before?: boolean };

/** One edit of several changes, the selection keeping its place among them. */
function settle(text: string, { start, end }: Selection, changes: Change[]): Edit {
	if (changes.length === 0) return { from: start, to: start, insert: "", start, end };
	const sorted = changes.map((change, i) => ({ change, i })).sort((a, b) => a.change.from - b.change.from || a.i - b.i).map(({ change }) => change);
	const moved = (position: number) => {
		let at = position;
		let shift = 0;
		for (const { from, to, insert, before } of sorted) {
			if (at < from || (before && at === from)) break;
			at = Math.max(at, to);
			shift += insert.length - (to - from);
		}
		return at + shift;
	};
	const from = sorted[0]!.from;
	let insert = "";
	let to = from;
	for (const change of sorted) {
		insert += text.slice(to, change.from) + change.insert;
		to = Math.max(to, change.to);
	}
	return { from, to, insert, start: moved(start), end: moved(end) };
}

const caret = (edit: Edit, at: number): Edit => ({ ...edit, start: at, end: at });

// ---- headings, lists and quotes -------------------------------------------------

/** Plain, then three levels, then plain again. */
function heading(text: string, selection: Selection): Edit {
	const lines = written(linesOf(text, selection));
	const level = lines[0]!.kind === "heading" ? lines[0]!.number : 0;
	const mark = level < 3 ? `${"#".repeat(level + 1)} ` : "";
	return settle(text, selection, lines.map((line) => ({ from: line.from + line.quote.length, to: line.text, insert: mark })));
}

function list(text: string, selection: Selection, kind: ListKind): Edit {
	const lines = written(linesOf(text, selection));
	if (lines.every((line) => line.kind === kind)) return settle(text, selection, lines.map((line) => ({ from: line.from + line.quote.length, to: line.text, insert: "" })));
	/** The last number given at each depth. */
	const numbers = new Map<number, number>();
	const changes = lines.map((line): Change => {
		for (const depth of [...numbers.keys()]) if (depth > line.column) numbers.delete(depth);
		const given = numbers.get(line.column);
		const number = given === undefined ? numberAt(text, line, line.column) : given + 1;
		numbers.set(line.column, number);
		return { from: line.marker, to: line.text, insert: kind === "numbered" ? `${number}. ` : kind === "checklist" ? "- [ ] " : "- " };
	});
	return settle(text, selection, changes);
}

function quote(text: string, selection: Selection): Edit {
	const lines = linesOf(text, selection);
	if (written(lines).every((line) => line.quote)) {
		return settle(text, selection, lines.filter((line) => line.quote).map((line) => ({ from: line.from, to: line.from + /^ {0,3}>[ \t]?/.exec(line.quote)![0].length, insert: "" })));
	}
	// The blank lines between keep the paragraphs in one quote.
	return settle(text, selection, lines.map((line) => ({ from: line.from, to: line.from, insert: lines.length > 1 && isBlank(line) ? ">" : "> " })));
}

/** Moves list items a level in, under the item above them, or out, with what is under them. */
function shift(text: string, selection: Selection, inward: boolean): Edit | null {
	const lines = linesOf(text, selection);
	const first = lines[0]!;
	if (!isItem(first)) return null;
	let depth = 0;
	if (inward) {
		const parent = siblingAbove(text, first, first.column);
		// The first item of a list has nothing to go under.
		if (!parent) return null;
		depth = parent.column + (parent.kind === "numbered" ? String(parent.number).length + 2 : 2);
	} else {
		if (first.column === 0) return null;
		for (let up = above(text, first); up; up = above(text, up)) {
			if (isBlank(up) || up.column >= first.column) continue;
			depth = isItem(up) ? up.column : 0;
			break;
		}
	}
	for (let next = below(text, lines[lines.length - 1]!); next && !isBlank(next) && next.column > first.column; next = below(text, next)) lines.push(next);
	let number = numberAt(text, first, depth);
	const changes = lines.filter((line) => !isBlank(line)).map((line): Change => {
		const from = line.from + line.quote.length;
		const space = " ".repeat(Math.max(0, line.column + depth - first.column));
		// A nested list can only start at 1, and one moved out goes on from the item before it.
		return line.kind === "numbered" && line.column === first.column ? { from, to: line.text, insert: `${space}${number++}${line.sign} ` } : { from, to: line.marker, insert: space };
	});
	return settle(text, selection, changes);
}

// ---- code blocks ----------------------------------------------------------------

/** The code block a position is in: its opening line, and its closing one if it has it. */
function blockAt(text: string, at: number): { open: Selection; close: Selection | null } | null {
	if (!text.includes("```") && !text.includes("~~~")) return null;
	let open: { fence: string; line: Selection } | null = null;
	for (let from = 0; from <= text.length; ) {
		const end = text.indexOf("\n", from);
		const to = end < 0 ? text.length : end;
		const fence = /^ {0,3}(`{3,}|~{3,})([^\n]*)$/.exec(text.slice(from, to));
		if (!open) {
			if (from > at) return null;
			// Backticks after the first ones make it code in a line.
			if (fence && !(fence[1]![0] === "`" && fence[2]!.includes("`"))) open = { fence: fence[1]!, line: { start: from, end: to } };
		} else if (fence && fence[1]![0] === open.fence[0] && fence[1]!.length >= open.fence.length && !fence[2]!.trim()) {
			if (at <= to) return { open: open.line, close: { start: from, end: to } };
			open = null;
		}
		from = to + 1;
	}
	return open && at >= open.line.start ? { open: open.line, close: null } : null;
}

function codeBlock(text: string, selection: Selection): Edit {
	const lines = linesOf(text, selection);
	const from = lines[0]!.from;
	const to = lines[lines.length - 1]!.to;
	const fence = text.slice(from, to).includes("```") ? "````" : "```";
	return settle(text, selection, [
		{ from, to: from, insert: `${fence}\n` },
		{ from: to, to, insert: `\n${fence}`, before: true },
	]);
}

function withoutBlock(text: string, selection: Selection, { open, close }: NonNullable<ReturnType<typeof blockAt>>): Edit {
	const body = Math.min(open.end + 1, text.length);
	return settle(text, selection, [
		{ from: open.start, to: body, insert: "" },
		...(close ? [{ from: Math.max(close.start - 1, body), to: close.end, insert: "" }] : []),
	]);
}

// ---- marks in a line --------------------------------------------------------------

/** Marked text: its marks are `from..open` and `close..to`. */
type Span = { mark: Mark; from: number; open: number; close: number; to: number };

const SIGNS = { bold: "**", italic: "*", strikethrough: "~~", code: "`" } as const;
const LINK = /\[((?:\\.|[^[\]\\\n])*)\]\(((?:[^()\s]|\([^()\s]*\))*)\)/y;
const WORD = /[\p{L}\p{N}]/u;
const ADDRESS = /^(?:https?:\/\/|mailto:)\S+$/i;

/** The marks in a line, as the reader takes them. */
function spansOf(text: string, line: Line): Span[] {
	const spans: Span[] = [];
	/** Runs of signs that can still open: what is left of each is `from..to`. */
	let openers: { sign: string; from: number; to: number }[] = [];
	/** Past a link's address, once its words are read. */
	const jumps = new Map<number, number>();
	const runAt = (at: number) => {
		let to = at + 1;
		while (to < line.to && text[to] === text[at]) to++;
		return to;
	};
	for (let at = line.text; at < line.to; ) {
		const jump = jumps.get(at);
		if (jump !== undefined) {
			at = jump;
			continue;
		}
		const sign = text[at]!;
		if (sign === "\\") at += 2;
		else if (sign === "`") {
			const open = runAt(at);
			let close = text.indexOf("`", open);
			while (close >= 0 && close < line.to && runAt(close) - close !== open - at) close = text.indexOf("`", runAt(close));
			if (close < 0 || close >= line.to) {
				at = open;
				continue;
			}
			const to = close + open - at;
			const padded = close - open > 2 && text[open] === " " && text[close - 1] === " " ? 1 : 0;
			spans.push({ mark: "code", from: at, open: open + padded, close: close - padded, to });
			at = to;
		} else if (sign === "[") {
			LINK.lastIndex = at;
			const link = LINK.exec(text);
			if (!link) at++;
			else if (text[at - 1] === "!") at += link[0].length;
			else {
				const close = at + 1 + link[1]!.length;
				spans.push({ mark: "link", from: at, open: at + 1, close, to: at + link[0].length });
				jumps.set(close, at + link[0].length);
				at++;
			}
		} else if (sign === "*" || sign === "_" || sign === "~") {
			const to = runAt(at);
			const before = at > line.text ? text[at - 1]! : " ";
			const after = to < line.to ? text[to]! : " ";
			const inWord = sign === "_" && WORD.test(before) && WORD.test(after);
			let left = at;
			if (/\S/.test(before) && !inWord && (sign !== "~" || to - at === 2)) {
				while (left < to) {
					const index = openers.findLastIndex((opener) => opener.sign === sign);
					const opener = openers[index];
					if (!opener) break;
					const size = Math.min(to - left, opener.to - opener.from) >= 2 ? 2 : 1;
					spans.push({ mark: sign === "~" ? "strikethrough" : size === 2 ? "bold" : "italic", from: opener.to - size, open: opener.to, close: left, to: left + size });
					opener.to -= size;
					left += size;
					openers = openers.slice(0, opener.to > opener.from ? index + 1 : index);
				}
			}
			if (left < to && /\S/.test(after) && !inWord && (sign !== "~" || to - left === 2)) openers.push({ sign, from: left, to });
			at = to;
		} else at++;
	}
	return spans;
}

/** The marks of a pair with nothing in it yet, around the caret. */
function emptyPair(text: string, at: number, mark: Exclude<Mark, "link">): Span | null {
	const sign = SIGNS[mark][0]!;
	let size = 0;
	while (text[at - 1 - size] === sign && text[at + size] === sign) size++;
	const has = mark === "bold" ? size === 2 || size === 3 : mark === "italic" ? size === 1 || size === 3 : size === SIGNS[mark].length;
	const width = SIGNS[mark].length;
	return has ? { mark, from: at - width, open: at, close: at, to: at + width } : null;
}

const unmark = (spans: Iterable<Span>): Change[] => [...spans].flatMap(({ from, open, close, to }) => [{ from, to: open, insert: "" }, { from: close, to, insert: "", before: true }]);

/** The marked text the caret is in, the innermost. */
const around = (spans: Span[], mark: Mark, at: number) =>
	spans.filter((span) => span.mark === mark && (mark === "link" ? span.from < at && at < span.to : span.open <= at && at <= span.close)).sort((a, b) => a.to - a.from - (b.to - b.from))[0];

type Part = Selection & { spans: Span[] };

/** What is selected of each line's words, without the spaces at its ends: marks hug their words. */
function partsOf(text: string, selection: Selection): Part[] {
	return linesOf(text, selection).flatMap((line) => {
		let start = Math.max(line.text, selection.start);
		let end = Math.min(line.to, selection.end);
		while (start < end && /\s/.test(text[start]!)) start++;
		while (end > start && /\s/.test(text[end - 1]!)) end--;
		return start < end ? [{ start, end, spans: spansOf(text, line) }] : [];
	});
}

const marked = (part: Part, mark: Mark) => part.spans.find((span) => span.mark === mark && span.from <= part.start && part.end <= span.to);

/** The part, made wider where its marks would cross others or land among them. */
function widened(part: Part, mark: Mark): Selection {
	let { start, end } = part;
	for (let again = true; again; ) {
		again = false;
		for (const { mark: other, from, open, close, to } of part.spans) {
			if (to <= start || from >= end || (from >= start && to <= end)) continue;
			const amongMarks = (at: number) => (from < at && at < open) || (close < at && at < to);
			const crosses = from < start !== end < to;
			// Code shows what is in it as it is written, so other marks go around all of it.
			if (!crosses && !amongMarks(start) && !amongMarks(end) && (other !== "code" || mark === "code")) continue;
			start = Math.min(start, from);
			end = Math.max(end, to);
			again = true;
		}
	}
	return { start, end };
}

function marks(text: string, selection: Selection, mark: Mark): Edit | null {
	if (selection.start === selection.end) return markAtCaret(text, selection, mark);
	const parts = partsOf(text, selection);
	if (parts.length === 0) return null;
	const has = parts.map((part) => marked(part, mark));
	if (has.every((span) => span !== undefined)) return settle(text, selection, unmark(new Set(has as Span[])));
	const changes: Change[] = [];
	let address: number | undefined;
	for (const part of parts.filter((_, i) => !has[i])) {
		const { start, end } = widened(part, mark);
		const inside = part.spans.filter((span) => span.mark === mark && span.from >= start && span.to <= end);
		const words = text.slice(start, end);
		let [open, close] = ["[", "]()"];
		if (mark === "code") {
			const longest = Math.max(0, ...(words.match(/`+/g) ?? []).map((run) => run.length));
			const fence = "`".repeat(inside.length > 0 ? 1 : longest + 1);
			const pad = fence.length > 1 ? " " : "";
			[open, close] = [fence + pad, pad + fence];
		} else if (mark !== "link") [open, close] = [SIGNS[mark], SIGNS[mark]];
		else if (ADDRESS.test(words)) [open, close] = ["[](", ")"];
		// Its address is what a link still lacks, or its words where the address was selected.
		if (mark === "link" && address === undefined) address = open === "[" ? end + open.length + 2 - inside.reduce((n, span) => n + span.open - span.from + span.to - span.close, 0) : start + 1;
		changes.push({ from: start, to: start, insert: open }, ...unmark(inside), { from: end, to: end, insert: close, before: true });
	}
	const edit = settle(text, selection, changes);
	return address === undefined ? edit : caret(edit, address);
}

function markAtCaret(text: string, selection: Selection, mark: Mark): Edit {
	const at = selection.start;
	const stay = settle(text, selection, []);
	const empty = mark === "link" ? null : emptyPair(text, at, mark);
	if (empty) return settle(text, selection, unmark([empty]));
	const line = lineAt(text, at);
	const span = around(spansOf(text, line), mark, at);
	if (span && mark === "link") {
		const address = span.close + 2;
		const hasAddress = span.to - 1 > address;
		// Its words are written: on to its address, and from there out of it.
		if (at === span.close && at > span.open && !hasAddress) return caret(stay, address);
		if (at === span.to - 1 && hasAddress) return caret(stay, span.to);
	} else if (span && at === span.close) return caret(stay, span.to);
	if (span) return settle(text, selection, unmark([span]));
	// A caret in a line's marker writes after it.
	const place = Math.max(at, line.text);
	const [open, close] = mark === "link" ? ["[", "]()"] : [SIGNS[mark], SIGNS[mark]];
	return { from: place, to: place, insert: open + close, start: place + open.length, end: place + open.length };
}

// ---- what the editor calls ----------------------------------------------------------

/** What a command does to a text. Text that has it loses it. Nothing where the command has nothing to work on. */
export function format(text: string, selection: Selection, command: Command): Edit | null {
	const block = blockAt(text, selection.start);
	if (block) return command === "code" ? withoutBlock(text, selection, block) : null;
	switch (command) {
		case "heading":
			return heading(text, selection);
		case "bulleted":
		case "numbered":
		case "checklist":
			return list(text, selection, command);
		case "quote":
			return quote(text, selection);
		case "indent":
		case "outdent":
			return shift(text, selection, command === "indent");
		case "code":
			return linesOf(text, selection).length > 1 ? codeBlock(text, selection) : marks(text, selection, "code");
		default:
			return marks(text, selection, command);
	}
}

/** What Return does in a list or a quote: goes on with it, or ends it from an empty line of it. Nothing elsewhere, where
 * Return only breaks the line. */
export function newline(text: string, selection: Selection): Edit | null {
	const line = lineAt(text, selection.start);
	if ((!isItem(line) && !line.quote) || selection.start < line.text || blockAt(text, selection.start)) return null;
	const quoteEnd = line.from + line.quote.length;
	if (line.empty && selection.end <= line.to) {
		const rest = isItem(line) ? line.quote : "";
		const before = above(text, line);
		// Without a blank line between them, Markdown takes the next words into the item above.
		const insert = before && !isBlank(before) ? `${rest.trimEnd()}\n${rest}` : rest;
		return { from: line.from, to: line.to, insert, start: line.from + insert.length, end: line.from + insert.length };
	}
	const space = text.slice(quoteEnd, line.marker);
	const changes: Change[] = [];
	let mark = "";
	if (line.kind === "numbered") {
		const same = siblingAbove(text, line, line.column)?.number === line.number;
		let number = same ? line.number : line.number + 1;
		mark = `${number}${line.sign} `;
		// The items after it that counted on from this one still do.
		for (let next = below(text, lineAt(text, selection.end)); !same && next && !isBlank(next); next = below(text, next)) {
			if (next.column > line.column) continue;
			if (next.kind !== "numbered" || next.column < line.column || next.number !== number) break;
			number++;
			changes.push({ from: next.marker, to: next.marker + String(next.number).length, insert: String(number) });
		}
	} else if (isItem(line)) mark = line.kind === "checklist" ? `${line.sign} [ ] ` : `${line.sign} `;
	const insert = `\n${line.quote}${space}${mark}`;
	const edit = settle(text, selection, [{ from: selection.start, to: selection.end, insert }, ...changes]);
	return caret(edit, selection.start + insert.length);
}

/** What turns `before` into `after`, for an input that already holds a part of an edit. */
export function difference(before: string, after: string): Pick<Edit, "from" | "to" | "insert"> {
	const shorter = Math.min(before.length, after.length);
	const low = (text: string, at: number) => (text.charCodeAt(at) & 0xfc00) === 0xdc00;
	let from = 0;
	while (from < shorter && before[from] === after[from]) from++;
	let tail = 0;
	while (tail < shorter - from && before[before.length - 1 - tail] === after[after.length - 1 - tail]) tail++;
	// Never between the two halves of an emoji.
	if (from > 0 && (low(before, from) || low(after, from))) from--;
	if (tail > 0 && (low(before, before.length - tail) || low(after, after.length - tail))) tail--;
	return { from, to: before.length - tail, insert: after.slice(from, after.length - tail) };
}

/** What the text at a selection has, and what can be done there. */
export type Formatting = {
	has: ReadonlySet<Command>;
	/** In a list item, which moves in and out. */
	list: boolean;
	/** In a code block, whose text is shown as it is written. */
	block: boolean;
	/** Return goes on with a list or a quote, or ends it. */
	continues: boolean;
};

export function formattingAt(text: string, selection: Selection): Formatting {
	if (blockAt(text, selection.start)) return { has: new Set(["code"]), list: false, block: true, continues: false };
	const has = new Set<Command>();
	const lines = written(linesOf(text, selection));
	const kind = lines[0]!.kind;
	if (kind && lines.every((line) => line.kind === kind)) has.add(kind);
	if (lines.every((line) => line.quote)) has.add("quote");
	const single = selection.start === selection.end;
	const parts = single ? [] : partsOf(text, selection);
	const spans = single ? spansOf(text, lines[0]!) : [];
	for (const mark of ["bold", "italic", "strikethrough", "code", "link"] as const) {
		if (single ? around(spans, mark, selection.start) || (mark !== "link" && emptyPair(text, selection.start, mark)) : parts.length > 0 && parts.every((part) => marked(part, mark))) has.add(mark);
	}
	return { has, list: isItem(lineAt(text, selection.start)), block: false, continues: newline(text, selection) !== null };
}
