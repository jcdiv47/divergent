// The composer's text: plain words with citations sitting among them as chips. It is a rich editor with no formatting,
// since a text input can't hold a chip: each citation is one character the caret steps over and Backspace deletes.

import { effect, untracked } from "nsh";
import { createRichEditor, defineExtension, Document, History, Paragraph, richExtension, RichEditor, RichEditorPlugin, type RichNodeJSON, type RichNodeViewProps } from "nsh/base";
import { t } from "nsh/i18n";
import type { Citation } from "../agent";
import { CITATION_LIMIT, messageParts, openCitation, replyIn } from "../citations";
import { messageStep } from "../nav";
import { pointer, toastError } from "../ui";
import { CitationChip } from "./Citation";

const attrsOf = (attrs: Record<string, any>): Citation => ({ entry: Number(attrs.entry), text: String(attrs.text), ...(attrs.comment ? { comment: String(attrs.comment) } : {}) });

const CitationNode = defineExtension({
	name: "citation",
	node: { group: "inline", inline: true, atom: true, selectable: true, attrs: { entry: { default: 0 }, text: { default: "" }, comment: { default: "" } } },
	addNodeView: () => (props: RichNodeViewProps) => (
		<CitationChip
			citation={attrsOf(props.node.attrs)}
			tone="composer"
			selected={props.selected}
			onPress={() =>
				openCitation.set({
					citation: attrsOf(props.node.attrs),
					draft: { setComment: (comment) => props.updateAttributes({ comment }), remove: () => props.deleteNode() },
				})
			}
			testID="composer-citation"
		/>
	),
});

/** What a draft sends: its text with `[^1]` where each citation sits, and the citations in that order. */
export type Message = { text: string; citations: Citation[] };

export function messageOf(doc: RichNodeJSON): Message {
	const citations: Citation[] = [];
	const lines = (doc.content ?? []).map((block) =>
		(block.content ?? [])
			.map((node) => {
				if (node.type !== "citation") return node.text ?? "";
				citations.push(attrsOf(node.attrs ?? {}));
				return `[^${citations.length}]`;
			})
			.join(""),
	);
	return { text: lines.join("\n").trim(), citations };
}

/** The draft a message was, to change it again. */
export const docOf = ({ text, citations }: Message): RichNodeJSON => ({
	type: "doc",
	content: text.split("\n").map((line) => ({
		type: "paragraph",
		content: messageParts(line, citations.length).map((part) => {
			if (typeof part === "string") return { type: "text", text: part };
			const { entry, text, comment = "" } = citations[part]!;
			return { type: "citation", attrs: { entry, text, comment } };
		}),
	})),
});

export type ComposerFieldRef = {
	focus: () => void;
	message: () => Message;
	/** The draft as it is, to put back when sending fails. */
	take: () => RichNodeJSON;
	restore: (draft: RichNodeJSON) => void;
	setText: (text: string, citations?: Citation[]) => void;
	insertCitation: (citation: Citation) => void;
};

/** What is written to each bot and not sent, kept in memory until the app quits: leaving a Thread keeps its draft. */
const drafts = new Map<string, RichNodeJSON>();

/** `thread`: whose Thread it writes in, whose draft it takes up. */
export function ComposerField(props: { thread: string; ref: (field: ComposerFieldRef) => void; onChange: (hasContent: boolean) => void; onSubmit: () => void; /** Pictures pasted into it. */ onFiles: (files: File[]) => void; placeholder: string; disabled?: boolean }) {
	// With a keyboard Return sends and Shift-Return breaks the line; on phones Return breaks it. Above the default
	// priority (100), so Return is taken before the editor's own keymap splits the paragraph.
	const sendKeys = defineExtension({
		name: "sendKeys",
		priority: 1000,
		addKeyboardShortcuts: () => ({ "Shift-Enter": { command: "splitBlock" }, "Alt-Enter": { command: "splitBlock" } }),
		addProseMirrorPlugins: () => {
			const submit = new RichEditorPlugin("submit").captureKeys(["Enter"], () => props.onSubmit());
			submit.capturing = true;
			// The Go menu's ⌥⌘↑ and ⌥⌘↓ go through your messages while you write too; the editor would keep them.
			const step = (to: "previous" | "next") => messageStep.set({ to });
			const previous = new RichEditorPlugin("previousMessage").captureKeys(["Meta-Alt-ArrowUp"], () => step("previous"));
			const next = new RichEditorPlugin("nextMessage").captureKeys(["Meta-Alt-ArrowDown"], () => step("next"));
			previous.capturing = true;
			next.capturing = true;
			return [submit, previous, next];
		},
	});
	const editor = createRichEditor({ extensions: [Document, Paragraph, richExtension("text"), History, CitationNode, ...(pointer ? [sendKeys] : [])] });
	const thread = untracked(() => props.thread);
	const keep = (draft: RichNodeJSON) => {
		const written = messageOf(draft).text !== "";
		if (written) drafts.set(thread, draft);
		else drafts.delete(thread);
		return written;
	};
	editor.on("revision", () => props.onChange(keep(editor.getJSON())));
	effect(() => {
		const editable = !props.disabled;
		untracked(() => editor.setEditable(editable));
	});
	/** Replaces the draft, with the caret after its last word. */
	const replace = (content: string | RichNodeJSON) => {
		editor.setContent(content);
		// Positions count a step into and out of each paragraph, a character or a citation as one.
		const size = (editor.getJSON().content ?? []).reduce((n, block) => n + 2 + (block.content ?? []).reduce((m, node) => m + (node.text?.length ?? 1), 0), 0);
		editor.run({ command: "setTextSelection", pos: Math.max(1, size - 1) });
	};
	props.ref({
		focus: () => editor.focus(),
		message: () => messageOf(editor.getJSON()),
		take: () => {
			const draft = editor.getJSON();
			editor.setContent("");
			return draft;
		},
		restore: (draft) => {
			// The Thread may have been left meanwhile.
			keep(draft);
			replace(draft);
		},
		setText: (text, citations = []) => {
			replace(citations.length > 0 ? docOf({ text, citations }) : text);
			editor.focus();
		},
		insertCitation: (citation) => {
			if (messageOf(editor.getJSON()).citations.length + (untracked(() => replyIn(thread)) ? 1 : 0) >= CITATION_LIMIT) {
				toastError(t("citation.full"), t("citation.fullDetail", { count: CITATION_LIMIT }));
				return;
			}
			const { anchor = 1, head = anchor } = editor.selection;
			const at = Math.min(anchor, head);
			const before = at > 1 ? editor.textBetween(at - 1, at) : "";
			editor.insertContent([
				...(before && !/\s/.test(before) ? [{ type: "text", text: " " }] : []),
				{ type: "citation", attrs: { entry: citation.entry, text: citation.text, comment: citation.comment ?? "" } },
				{ type: "text", text: " " },
			]);
			editor.focus();
		},
	});
	const left = drafts.get(thread);
	if (left) replace(left);
	return (
		<RichEditor
			editor={editor}
			placeholder={props.placeholder}
			showOnlyWhenEditable={false}
			showOnlyCurrent={false}
			onPasteFiles={({ paste }) => props.onFiles(paste.files as unknown as File[])}
			autoCorrect
			autoCapitalize="sentences"
			accessibilityLabel={t("thread.message")}
			testID="composer-input"
			class={`max-h-40 flex-1 text-foreground ${pointer ? "min-h-9 text-[14px]" : "min-h-10 text-base"}`}
			classes={{ caret: "android:bg-primary", content: `px-3 ${pointer ? "py-2" : "py-2.5"}`, nodes: { paragraph: pointer ? "text-[14px] leading-[1.6]" : "text-base leading-[1.55]" } }}
		/>
	);
}
