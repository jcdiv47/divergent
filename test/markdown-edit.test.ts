// Formatting Markdown source: what each command does to a text and what is selected after it. In the texts here `|` is
// the caret, and `[[` and `]]` are the ends of a selection.
import { TextView } from "nsh/base";
import { expect, test } from "nsh/test";
import { applied, type Command, difference, type Edit, format, formattingAt, newline, type Selection } from "../src/markdown-edit";

function read(shown: string): { text: string; at: Selection } {
	const caret = shown.indexOf("|");
	if (caret >= 0) return { text: shown.replace("|", ""), at: { start: caret, end: caret } };
	const start = shown.indexOf("[[");
	return { text: shown.replace("[[", "").replace("]]", ""), at: { start, end: shown.indexOf("]]") - 2 } };
}

function show(text: string, edit: Edit | null): string | null {
	if (!edit) return null;
	const out = applied(text, edit);
	return edit.start === edit.end ? `${out.slice(0, edit.start)}|${out.slice(edit.start)}` : `${out.slice(0, edit.start)}[[${out.slice(edit.start, edit.end)}]]${out.slice(edit.end)}`;
}

const run = (command: Command, shown: string) => {
	const { text, at } = read(shown);
	return show(text, format(text, at, command));
};
const enter = (shown: string) => {
	const { text, at } = read(shown);
	return show(text, newline(text, at));
};
/** `from` becomes `to`, and `to` becomes `from` again. */
const both = (command: Command, from: string, to: string) => {
	expect(run(command, from)).toBe(to);
	expect(run(command, to)).toBe(from);
};

test("marks go around what is selected and come off again", () => {
	both("bold", "a [[b]] c", "a **[[b]]** c");
	both("italic", "a [[b]] c", "a *[[b]]* c");
	both("strikethrough", "a [[b]] c", "a ~~[[b]]~~ c");
	both("code", "a [[b]] c", "a `[[b]]` c");
	// Selected with its marks, or a part of it.
	expect(run("bold", "a [[**b**]] c")).toBe("a [[b]] c");
	expect(run("bold", "**one [[two]]**")).toBe("one [[two]]");
	expect(run("bold", "__[[b]]__")).toBe("[[b]]");
	expect(run("italic", "_[[b]]_")).toBe("[[b]]");
});

test("a pair goes in at the caret, comes out empty, and is left from its end", () => {
	for (const [command, sign] of [["bold", "**"], ["italic", "*"], ["strikethrough", "~~"], ["code", "`"]] as const) {
		both(command, "a | b", `a ${sign}|${sign} b`);
		expect(run(command, `${sign}word|${sign} b`)).toBe(`${sign}word${sign}| b`);
		expect(run(command, `${sign}wo|rd${sign} b`)).toBe("wo|rd b");
	}
	expect(run("italic", "**|**")).toBe("***|***");
	expect(run("bold", "***|***")).toBe("*|*");
	expect(run("bold", "|")).toBe("**|**");
	expect(run("bold", "|- a")).toBe("- **|**a");
});

test("bold and italic stand together", () => {
	both("italic", "**[[b]]**", "***[[b]]***");
	expect(run("bold", "***[[b]]***")).toBe("*[[b]]*");
	expect(run("bold", "[[a **b** c]]")).toBe("**[[a b c]]**");
	expect(run("bold", "**a [[b** c]]")).toBe("**a [[b c]]**");
	// Never across another mark.
	expect(run("bold", "*a [[b* c]]")).toBe("***a [[b* c]]**");
	expect(run("bold", "`a [[b]]`")).toBe("**`a [[b]]`**");
});

test("marks hug their words, and each line has its own", () => {
	expect(run("bold", "a[[ b ]]c")).toBe("a[[ **b** ]]c");
	both("bold", "[[- one\n\n1. two\n> three]]", "[[- **one**\n\n1. **two**\n> **three]]**");
	expect(run("bold", "[[**one**\ntwo]]")).toBe("[[**one**\n**two]]**");
	expect(run("bold", "a[[  ]]b")).toBe(null);
});

test("signs that mark nothing are left alone", () => {
	expect(run("italic", "2 * 3 * [[4]]")).toBe("2 * 3 * *[[4]]*");
	expect(run("italic", "\\*[[a]]\\*")).toBe("\\**[[a]]*\\*");
	expect(formattingAt("snake_case_name", { start: 7, end: 7 }).has.size).toBe(0);
	expect(formattingAt("`a*b*c`", { start: 4, end: 4 }).has.has("italic")).toBe(false);
});

test("code with backticks in it takes longer ones, and several lines become a block", () => {
	both("code", "[[a`b]]", "`` [[a`b]] ``");
	both("code", "x\n[[a\nb]]\ny", "x\n```\n[[a\nb]]\n```\ny");
	expect(run("code", "```ts\nlet |a\n```\ny")).toBe("let |a\ny");
	expect(run("code", "```\n|")).toBe("|");
	expect(run("code", "```\n|\n```")).toBe("|");
	// Nothing in a block is formatted.
	expect(run("bold", "```\n[[a]]\n```")).toBe(null);
	expect(enter("```\n- a|\n```")).toBe(null);
	expect(run("bold", "```\na\n```\n[[b]]")).toBe("```\na\n```\n**[[b]]**");
});

test("a link asks for what it lacks", () => {
	expect(run("link", "see [[this]] now")).toBe("see [this](|) now");
	expect(run("link", "[[https://a.example/b_c]]")).toBe("[|](https://a.example/b_c)");
	expect(run("link", "a |")).toBe("a [|]()");
	expect(run("link", "[|]()")).toBe("|");
	expect(run("link", "[this|]()")).toBe("[this](|)");
	expect(run("link", "[this](https://a.example|)")).toBe("[this](https://a.example)|");
	expect(run("link", "[th|is](https://a.example)")).toBe("th|is");
	expect(run("link", "[[[this](https://a.example)]]")).toBe("[[this]]");
	expect(run("link", "[[a [b](c) d]]")).toBe("[a b d](|)");
});

test("a heading goes through three levels and back to plain", () => {
	expect(run("heading", "Ti|tle")).toBe("# Ti|tle");
	expect(run("heading", "# Ti|tle")).toBe("## Ti|tle");
	expect(run("heading", "## Ti|tle")).toBe("### Ti|tle");
	expect(run("heading", "### Ti|tle")).toBe("Ti|tle");
	expect(run("heading", "|")).toBe("# |");
	expect(run("heading", "[[a\n\n## b]]")).toBe("# [[a\n\n# b]]");
	expect(run("heading", "- a|")).toBe("# a|");
	expect(run("heading", "> a|")).toBe("> # a|");
});

test("lists go on, come off and turn into each other", () => {
	both("bulleted", "a|", "- a|");
	both("numbered", "a|", "1. a|");
	both("checklist", "a|", "- [ ] a|");
	both("checklist", "|", "- [ ] |");
	both("bulleted", "x\n[[a\n\nb]]\ny", "x\n- [[a\n\n- b]]\ny");
	expect(run("numbered", "[[a\nb\nc]]")).toBe("1. [[a\n2. b\n3. c]]");
	expect(run("numbered", "1. a\nb|")).toBe("1. a\n2. b|");
	expect(run("numbered", "[[- a\n  - b\n  - c\n- d]]")).toBe("1. [[a\n  1. b\n  2. c\n2. d]]");
	expect(run("checklist", "- a|")).toBe("- [ ] a|");
	expect(run("bulleted", "- [x] a|")).toBe("- a|");
	expect(run("bulleted", "2) a|")).toBe("- a|");
	expect(run("bulleted", "## a|")).toBe("- a|");
	// Some are items already: all become items.
	expect(run("bulleted", "[[- a\nb]]")).toBe("- [[a\n- b]]");
	// A selection that ends where a line starts leaves that line out.
	expect(run("bulleted", "[[a\n]]b")).toBe("- [[a\n]]b");
	expect(run("bulleted", "---|")).toBe("- ---|");
});

test("quotes hold their blank lines and come off a level at a time", () => {
	both("quote", "a|", "> a|");
	both("quote", "[[a\n\nb]]", "> [[a\n>\n> b]]");
	expect(run("quote", ">> a|")).toBe("> a|");
	expect(run("quote", "- a|")).toBe("> - a|");
});

test("items move under the one above them and out again", () => {
	expect(run("indent", "- a\n- b|")).toBe("- a\n  - b|");
	expect(run("outdent", "- a\n  - b|")).toBe("- a\n- b|");
	expect(run("indent", "- a|")).toBe(null);
	expect(run("indent", "- a\n  - b|")).toBe(null);
	expect(run("outdent", "- a|")).toBe(null);
	expect(run("indent", "plain|")).toBe(null);
	// Under a number, as far as its text; a nested list starts at 1.
	expect(run("indent", "1. a\n2. b|")).toBe("1. a\n   1. b|");
	expect(run("indent", "1. a\n   1. x\n2. b|")).toBe("1. a\n   1. x\n   2. b|");
	expect(run("outdent", "1. a\n   1. b|")).toBe("1. a\n2. b|");
	expect(run("indent", "- [ ] a\n- [ ] b|")).toBe("- [ ] a\n  - [ ] b|");
	// What is under an item goes with it.
	expect(run("indent", "- a\n- b|\n  - c\n- d")).toBe("- a\n  - b|\n    - c\n- d");
	expect(run("indent", "- a\n[[- b\n- c]]")).toBe("- a\n  [[- b\n  - c]]");
	expect(run("outdent", "- a\n\t- b|")).toBe("- a\n- b|");
	expect(run("indent", "> - a\n> - b|")).toBe("> - a\n>   - b|");
});

test("Return goes on with a list or a quote", () => {
	expect(enter("- a|")).toBe("- a\n- |");
	expect(enter("* a|")).toBe("* a\n* |");
	expect(enter("- a|b")).toBe("- a\n- |b");
	expect(enter("  - a|")).toBe("  - a\n  - |");
	expect(enter("- [x] a|")).toBe("- [x] a\n- [ ] |");
	expect(enter("> a|")).toBe("> a\n> |");
	expect(enter("> - a|")).toBe("> - a\n> - |");
	expect(enter("9. a|")).toBe("9. a\n10. |");
	expect(enter("1) a|")).toBe("1) a\n2) |");
	expect(enter("- a[[b]]c")).toBe("- a\n- |c");
	// The numbers after it still count on; a list of ones stays one.
	expect(enter("1. a|\n2. b\n   - x\n3. c\n\n7. d")).toBe("1. a\n2. |\n3. b\n   - x\n4. c\n\n7. d");
	expect(enter("1. a\n1. b|")).toBe("1. a\n1. b\n1. |");
	for (const plain of ["a|", "|- a", "-| a", "# a|", "---|", "- - -|", "-a|", "|"]) expect(enter(plain)).toBe(null);
});

test("Return on an empty item ends the list, a blank line after it", () => {
	expect(enter("- a\n- |")).toBe("- a\n\n|");
	expect(enter("1. a\n2. |\n\nb")).toBe("1. a\n\n|\n\nb");
	expect(enter("- [ ] |")).toBe("|");
	expect(enter("> a\n> |")).toBe("> a\n\n|");
	expect(enter("> - a\n> - |")).toBe("> - a\n>\n> |");
	// What is written next isn't in the list.
	const blocks = TextView.parse(`${applied("- a\n- ", newline("- a\n- ", { start: 6, end: 6 })!)}b`).blocks;
	expect(blocks.map((block) => block.type)).toEqual(["list", "paragraph"]);
});

test("Chinese and emoji keep their places", () => {
	both("bold", "你[[好]]吗", "你**[[好]]**吗");
	both("italic", "👨‍👩‍👧[[👍🏽]]。", "👨‍👩‍👧*[[👍🏽]]*。");
	expect(run("bold", "你**好。|**吗")).toBe("你**好。**|吗");
	expect(enter("- 买菜🥬|")).toBe("- 买菜🥬\n- |");
	expect(enter("1. 你好|世界\n2. 😀")).toBe("1. 你好\n2. |世界\n3. 😀");
	expect(run("checklist", "[[买菜🥬\n做饭🍚]]")).toBe("- [ ] [[买菜🥬\n- [ ] 做饭🍚]]");
	// Two emoji that share a half differ as a whole.
	expect(difference("a😀b", "a😁b")).toEqual({ from: 1, to: 3, insert: "😁" });
	expect(difference("- a\n- \n", "- a\n\n")).toEqual({ from: 4, to: 6, insert: "" });
});

test("what is on shows, for a caret and for a selection", () => {
	const has = (shown: string) => {
		const { text, at } = read(shown);
		return [...formattingAt(text, at).has].sort();
	};
	expect(has("- [ ] **a|**")).toEqual(["bold", "checklist"]);
	expect(has("> ## a *b|*")).toEqual(["heading", "italic", "quote"]);
	expect(has("**|**")).toEqual(["bold"]);
	expect(has("[a|b](c)")).toEqual(["link"]);
	expect(has("[[**a** b]]")).toEqual([]);
	expect(has("[[~~a~~\n~~b~~]]")).toEqual(["strikethrough"]);
	expect(has("```\na|\n```")).toEqual(["code"]);
	expect(formattingAt("1. a", { start: 4, end: 4 })).toMatchObject({ list: true, continues: true });
	expect(formattingAt("> a", { start: 3, end: 3 })).toMatchObject({ list: false, continues: true });
});

test("the reader draws what the commands write", () => {
	const block = (command: Command, text: string) => TextView.parse(applied(text, format(text, { start: 0, end: text.length }, command)!)).blocks[0]!;
	const mark = (command: Command) => {
		const paragraph = block(command, "你好");
		return paragraph.type === "paragraph" ? paragraph.content[0]!.type : paragraph.type;
	};
	expect((["bold", "italic", "strikethrough", "code", "link"] as const).map(mark)).toEqual(["strong", "emphasis", "strikethrough", "code", "link"]);
	expect(block("heading", "a")).toMatchObject({ type: "heading", level: 1 });
	expect(block("quote", "a\n\nb")).toMatchObject({ type: "blockquote", children: [{ type: "paragraph" }, { type: "paragraph" }] });
	expect(block("checklist", "a\nb")).toMatchObject({ type: "list", items: [{ checked: false }, { checked: false }] });
	expect(block("numbered", "a\nb")).toMatchObject({ type: "list", ordered: true, start: 1 });
	expect(block("code", "a\nb")).toMatchObject({ type: "codeBlock", code: "a\nb" });
});
