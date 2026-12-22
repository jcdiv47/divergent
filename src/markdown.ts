// The selected part of an answer as Markdown. A platform reports a selection as plain text; this finds it in the
// answer's document and writes that part back out. Nothing here draws anything.

import { TextView, type TextViewBlock, type TextViewDocument, type TextViewInline } from "nsh/base";

export type Range = { start: number; end: number };

/** Every character that isn't whitespace, and where it was. */
function packed(text: string): { text: string; at: number[] } {
	let out = "";
	const at: number[] = [];
	for (let i = 0; i < text.length; i++) {
		if (/\s/.test(text[i]!)) continue;
		out += text[i];
		at.push(i);
	}
	return { text: out, at };
}

/** A copy carries its list items' markers, which the document's own text leaves out. */
const withoutMarkers = (text: string) => text.replace(/^[ \t]*(?:[•◦▪☐☑]|\d+\.)[ \t]+/gm, "");

/** Where a copied text is in `plain`: they differ only in whitespace and list markers. `near` (where the selection
 * starts, as the platform counts) tells repeated text apart. */
export function locate(plain: string, copied: string, near = 0): Range | undefined {
	const whole = packed(plain);
	for (const candidate of [copied, withoutMarkers(copied)]) {
		const part = packed(candidate).text;
		if (!part) continue;
		let best: Range | undefined;
		for (let i = whole.text.indexOf(part); i >= 0; i = whole.text.indexOf(part, i + 1)) {
			const range = { start: whole.at[i]!, end: whole.at[i + part.length - 1]! + 1 };
			if (best === undefined || Math.abs(range.start - near) < Math.abs(best.start - near)) best = range;
		}
		if (best) return best;
	}
	return undefined;
}

export const plainText = (markdown: string) => TextView.plainText(TextView.parse(markdown));

/** The passage of `markdown` a selection covers, as Markdown; all of it is the source as written. Text the document
 * doesn't hold comes back as it was copied. */
export function selectionMarkdown(markdown: string, copied: string, near = 0): string {
	const doc = TextView.parse(markdown);
	const plain = TextView.plainText(doc);
	const range = locate(plain, copied, near);
	if (!range) return copied;
	if (!plain.slice(0, range.start).trim() && !plain.slice(range.end).trim()) return markdown.trim();
	const writer = new Writer(range, !/[\n\t]/.test(plain.slice(range.start, range.end)));
	const out = writer.document(doc);
	// The walk has to read the same text NSH does, or the range means something else.
	return writer.read === plain.length ? out : copied;
}

const MARKS: Record<string, string> = { strong: "**", emphasis: "*", strikethrough: "~~", highlight: "==" };

/** Writes the part of a document inside a range of its plain text, reading that text in `TextView.plainText`'s order. */
class Writer {
	read = 0;
	/** `within`: the range is part of one line, so its block's own mark (a bullet, a heading's) stays out. */
	constructor(
		private readonly range: Range,
		private readonly within: boolean,
	) {}

	/** Reads `text` and returns the part of it inside the range. */
	private take(text: string): string {
		const from = this.read;
		this.read += text.length;
		return text.slice(Math.max(0, this.range.start - from), Math.max(0, this.range.end - from));
	}

	document(doc: TextViewDocument): string {
		return this.blocks(doc.blocks, "\n\n");
	}

	private blocks(blocks: readonly TextViewBlock[], separator: string): string {
		const out: string[] = [];
		blocks.forEach((block, i) => {
			if (i > 0) this.take(separator);
			const text = this.block(block);
			if (text) out.push(text);
		});
		return out.join("\n\n");
	}

	private block(block: TextViewBlock): string {
		switch (block.type) {
			case "paragraph":
				return this.inlines(block.content);
			case "heading": {
				const text = this.inlines(block.content);
				return text && !this.within ? `${"#".repeat(block.level)} ${text}` : text;
			}
			case "blockquote": {
				const text = this.blocks(block.children, "\n\n");
				return !text || this.within ? text : text.split("\n").map((line) => `> ${line}`.trimEnd()).join("\n");
			}
			case "list": {
				const out: string[] = [];
				block.items.forEach((item, i) => {
					if (i > 0) this.take("\n");
					const text = this.blocks(item.children, "\n");
					if (!text) return;
					if (this.within) {
						out.push(text);
						return;
					}
					const marker = block.ordered ? `${(block.start ?? 1) + i}. ` : "- ";
					const box = item.checked === undefined || item.checked === null ? "" : item.checked ? "[x] " : "[ ] ";
					// A nested list follows its item's text without a blank line.
					const body = text.replace(/\n\n(?=(?:- |\d+\. ))/g, "\n").split("\n").map((line, n) => (n === 0 || !line ? line : " ".repeat(marker.length) + line)).join("\n");
					out.push(marker + box + body);
				});
				return out.join(block.loose ? "\n\n" : "\n");
			}
			case "codeBlock": {
				const code = block.code.replace(/\n+$/, "");
				const part = this.take(code);
				if (!part.trim() || this.within) return part.trim();
				const fence = part.includes("```") ? "````" : "```";
				return `${fence}${block.language ?? ""}\n${part}\n${fence}`;
			}
			case "math": {
				const tex = this.take(block.tex);
				return tex && `$$\n${tex}\n$$`;
			}
			case "table": {
				const rows = [...(block.head.length > 0 ? [block.head] : []), ...(block.rows ?? [])].map((row, i) => {
					if (i > 0) this.take("\n");
					return row.map((cell, j) => {
						if (j > 0) this.take("\t");
						return this.inlines(cell.content).replace(/\|/g, "\\|").replace(/\n/g, " ");
					});
				});
				const kept = rows.filter((row) => row.some(Boolean));
				if (kept.length === 0) return "";
				if (this.within) return kept[0]!.join("");
				const line = (cells: string[]) => `| ${cells.join(" | ")} |`;
				// Markdown has no table without a header: the first selected row is it.
				return [line(kept[0]!), line(kept[0]!.map(() => "---")), ...kept.slice(1).map(line)].join("\n");
			}
			case "details": {
				const summary = this.inlines(block.summary);
				if (block.children.length > 0) this.take("\n\n");
				return [summary, this.blocks(block.children, "\n\n")].filter(Boolean).join("\n\n");
			}
			default:
				// A rule has no text, so nothing says whether the selection crosses it.
				return "";
		}
	}

	private inlines(content: readonly TextViewInline[]): string {
		return content.map((inline) => this.inline(inline)).join("");
	}

	private inline(inline: TextViewInline): string {
		switch (inline.type) {
			case "text":
				return this.take(inline.text);
			case "keyboard":
				return this.take(inline.text);
			case "code": {
				const code = this.take(inline.code);
				return code && (code.includes("`") ? `\`\` ${code} \`\`` : `\`${code}\``);
			}
			case "math": {
				const tex = this.take(inline.tex);
				return tex && `$${tex}$`;
			}
			case "break":
				return this.take("\n") && "  \n";
			case "image": {
				const alt = this.take(inline.alt ?? "");
				return alt && `![${alt}](${inline.src})`;
			}
			case "link": {
				const text = this.inlines(inline.content);
				return text.trim() && `[${text}](${inline.url})`;
			}
			case "footnoteReference":
				return this.take(`[${inline.index}]`) && `[^${inline.label}]`;
			case "custom":
				return this.take(inline.text ?? "");
			default: {
				const text = this.inlines(inline.content);
				const mark = MARKS[inline.type];
				if (!mark || !text.trim()) return text;
				// Marks hug their words: `** bold**` is not bold.
				const [, lead, body, tail] = /^(\s*)([\s\S]*?)(\s*)$/.exec(text)!;
				return `${lead}${mark}${body}${mark}${tail}`;
			}
		}
	}
}
