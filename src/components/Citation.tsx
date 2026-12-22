// A citation (docs/DESIGN.md "Citing an answer"): the chip that stands for a passage inside a message, and the sheet a
// press on it opens.

import { Clipboard, keyboardFrame, safeArea, signal, Text, untracked, View } from "nsh";
import { Sheet } from "nsh/base";
import { type Citation, threadItems } from "../agent";
import { goToCitation, holdsEntry, openCitation, type OpenCitation } from "../citations";
import { locate, plainText } from "../markdown";
import { Button, Dialog, Icon, IconButton, pointer, Row, TextArea, toast } from "../ui";

const continuous = { borderCurve: "continuous" } as const;

/** One line for a chip: line breaks and runs of space read as one space. */
const oneLine = (text: string) => text.replace(/\s+/g, " ");

/** `composer`: on the field, in the accent. `bubble`: inside your sent message, on its color. */
export function CitationChip(props: { citation: Citation; tone: "composer" | "bubble"; selected?: boolean; onPress: () => void; testID?: string }) {
	const bubble = () => props.tone === "bubble";
	return (
		<View
			role="button"
			accessibilityLabel={`Citation: ${oneLine(props.citation.text).slice(0, 160)}${props.citation.comment ? `. Comment: ${props.citation.comment}` : ""}`}
			onPress={props.onPress}
			testID={props.testID}
			class={`max-w-[220px] flex-row items-center gap-1 rounded-(--radius-tight) px-1.5 py-px active:scale-97 motion-reduce:active:scale-100 ${bubble() ? "bg-bubble-foreground/20 hover:bg-bubble-foreground/30" : props.selected ? "bg-primary-wash-strong" : "bg-primary-wash hover:bg-primary-wash-strong"}`}
			style={continuous}
		>
			<Icon name={props.citation.comment ? "message-square-text" : "text-quote"} size={pointer ? 12 : 14} tone={bubble() ? "onPrimary" : "primary"} />
			<Text class={`shrink truncate ${pointer ? "text-[13px]" : "text-[15px]"} ${bubble() ? "text-bubble-foreground" : "text-accent-foreground"}`}>{oneLine(props.citation.text)}</Text>
		</View>
	);
}

/** The words around a passage in its answer, while the Thread holds the answer. */
function surroundings(citation: Citation): { before: string; after: string } {
	const item = untracked(threadItems).find((i) => holdsEntry(i, citation.entry));
	if (item?.kind !== "answer") return { before: "", after: "" };
	const plain = plainText((item.entry === citation.entry ? item.text : item.preamble) ?? "");
	const at = locate(plain, citation.text);
	if (!at) return { before: "", after: "" };
	const before = plain.slice(Math.max(0, at.start - 60), at.start);
	const after = plain.slice(at.end, at.end + 60);
	return {
		before: oneLine(at.start > 60 ? `…${before.replace(/^\S*\s/, "")}` : before),
		after: oneLine(at.end + 60 < plain.length ? `${after.replace(/\s\S*$/, "")}…` : after),
	};
}

function CitationBody(props: { open: OpenCitation; close: () => void }) {
	const { citation, draft } = props.open;
	const { before, after } = surroundings(citation);
	const comment = signal(citation.comment ?? "");
	const copy = async () => {
		await Clipboard.writeText(citation.text);
		props.close();
		toast({ title: "Passage copied" });
	};
	return (
		<View class="gap-4">
			<View class={`flex-row gap-3 p-3.5 ${pointer ? "rounded-(--radius-md) bg-muted" : "rounded-(--radius-xl) bg-card dark:bg-raised"}`} style={continuous}>
				<View class="w-[3px] self-stretch rounded-full bg-primary" />
				<Text class={`flex-1 ${pointer ? "text-[13px] leading-[1.5]" : "text-base leading-[1.45]"} text-muted-foreground line-clamp-10`} testID="citation-passage">
					{before}
					<Text class="text-foreground">{citation.text}</Text>
					{after}
				</Text>
			</View>
			<If when={draft}>
				<TextArea
					variant="field"
					label="Comment"
					placeholder="Add a comment (optional)"
					value={comment()}
					onChange={(value) => {
						comment.set(value);
						draft!.setComment(value.trim());
					}}
					maxHeight={120}
					class="min-h-16"
					testID="citation-comment"
				/>
			</If>
			<If when={!draft && citation.comment}>
				<Text class={`${pointer ? "text-[13px]" : "text-base"} px-1 text-foreground`}>{citation.comment}</Text>
			</If>
			<View class={`overflow-hidden ${pointer ? "rounded-(--radius-md) bg-muted" : "rounded-(--radius-xl) bg-card dark:bg-raised"}`} style={continuous}>
				<Row
					first
					icon="arrow-up-right"
					title="Go to Message"
					onPress={() => {
						props.close();
						goToCitation(citation);
					}}
					testID="citation-go"
				/>
				<Row icon="copy" title="Copy Passage" onPress={() => void copy()} testID="citation-copy" />
				<If when={draft}>
					<Row
						icon="trash-2"
						title="Remove from Message"
						destructive
						onPress={() => {
							props.close();
							draft!.remove();
						}}
						testID="citation-remove"
					/>
				</If>
			</View>
		</View>
	);
}

/** The sheet of the open citation: from the bottom on phones, a dialog with a pointer. */
export function CitationSheet() {
	const close = () => openCitation.set(null);
	const body = () => <If when={openCitation()}>{(open) => <CitationBody open={open()} close={close} />}</If>;
	if (pointer)
		return (
			<Dialog open={openCitation() !== null} onOpenChange={(open) => !open && close()} title="Citation" testID="citation-sheet" footer={<Button label="Done" variant="primary" onPress={close} testID="citation-done" />}>
				{body()}
			</Dialog>
		);
	return (
		<Sheet
			open={openCitation() !== null}
			onOpenChange={({ open }) => !open && close()}
			side="bottom"
			closeOnSwipe
			accessibilityLabel="Citation"
			popupClass="rounded-t-(--radius-xl) bg-grouped dark:bg-card"
			backdropClass="bg-scrim"
			testID="citation-sheet"
		>
			<View class="gap-3 px-4 pt-4" style={{ paddingBottom: Math.max(safeArea().bottom, 20, keyboardFrame().height + 12) }}>
				<View class="flex-row items-center">
					<View class="w-11" />
					<Text role="header" class="flex-1 text-center text-[17px] font-semibold text-foreground">Citation</Text>
					<IconButton icon="x" label="Close" variant="secondary" shape="round" onPress={close} testID="citation-close" />
				</View>
				{body()}
			</View>
		</Sheet>
	);
}
