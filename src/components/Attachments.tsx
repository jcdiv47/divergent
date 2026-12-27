// Files a message carries (docs/DESIGN.md "Attachments"): the chips above the composer's field and in a sent message, the
// button that attaches one, and the sheet a press on one opens.

import { Image, resource, Scroll, Text, View } from "nsh";
import { t } from "nsh/i18n";
import type { Attached } from "../agent";
import { type Draft, draftsOf, openFile, type OpenFile, pickDocuments, pickPhotos, pictureUri, removeDraft, seesPhotos, showDraft, showFile } from "../attachments";
import { errorText } from "../errors";
import { ActionMenu, Button, ContentSheet, Dialog, gliding, Icon, IconButton, pointer, Pressable, Spinner } from "../ui";

const continuous = { borderCurve: "continuous" } as const;
export const fileIcon = (kind: Attached["kind"]) => (kind === "photo" ? "image" : "file-text");

/** The files waiting to go with the message, above its text. */
export function DraftFiles(props: { thread: string; disabled?: boolean }) {
	return (
		<If when={draftsOf(props.thread).length > 0}>
			<View class="flex-row flex-wrap gap-1.5 px-1.5 pt-1.5" testID="draft-files">
				<Each of={draftsOf(props.thread)} key={(d) => d.id}>
					{(draft) => <DraftChip draft={draft()} disabled={props.disabled} onOpen={() => showDraft(props.thread, draft())} onRemove={() => gliding(() => removeDraft(props.thread, draft().id))} />}
				</Each>
			</View>
		</If>
	);
}

function DraftChip(props: { draft: Draft; disabled?: boolean; onOpen: () => void; onRemove: () => void }) {
	const size = pointer ? "size-6" : "size-8";
	return (
		<View class={`max-w-full flex-row items-center rounded-(--radius-md) bg-fill ${pointer ? "h-9" : "h-11"}`} style={continuous}>
			<Pressable label={t("attachment.open", { name: props.draft.name })} onPress={props.onOpen} class="h-full shrink flex-row items-center gap-2 ps-1.5" testID={`draft-file-${props.draft.name}`}>
				<If when={props.draft.kind === "photo"} else={<View class={`${size} items-center justify-center`}><Icon name="file-text" size={pointer ? 16 : 20} tone="muted" /></View>}>
					<Image src={pictureUri(props.draft.type, props.draft.data)} accessibilityElementsHidden class={`object-cover ${size} rounded-(--radius-xs)`} />
				</If>
				<Text class={`shrink truncate ${pointer ? "max-w-44 text-[13px]" : "max-w-24 text-[15px]"} text-foreground`}>{props.draft.name}</Text>
			</Pressable>
			<IconButton icon="x" label={t("attachment.remove", { name: props.draft.name })} size={pointer ? "sm" : "md"} tone="muted" disabled={props.disabled} onPress={props.onRemove} testID={`remove-file-${props.draft.name}`} />
		</View>
	);
}

/** The composer's +: a photo or a document; a document alone when the model can't see photos. */
export function AttachButton(props: { thread: string; disabled?: boolean; class?: string }) {
	const documents = () => void pickDocuments(props.thread);
	return (
		// On phones its target reaches under the field's own margin, so the words start near it.
		<View class={`${props.class ?? ""} ${pointer ? "" : "-me-3"}`}>
			<If when={seesPhotos() && !props.disabled} else={<IconButton icon="plus" label={t("attachment.document")} shape="round" tone="muted" disabled={props.disabled} onPress={documents} testID="attach" />}>
				<ActionMenu
					label={t("attachment.add")}
					title={t("attachment.shared")}
					icon="plus"
					size="md"
					testID="attach"
					actions={[
						{ id: "photo", label: t("attachment.photo"), icon: "image", symbol: "photo", onSelect: () => void pickPhotos(props.thread) },
						{ id: "document", label: t("attachment.documentAsk"), icon: "file-text", symbol: "doc.text", onSelect: documents },
					]}
				/>
			</If>
		</View>
	);
}

/** The files of a message that was sent: their names, each opening its file. */
export function SentFiles(props: { files: Attached[]; /** In place of asking the space for it. */ onOpen?: (file: Attached) => void }) {
	return (
		<View class="items-end gap-1.5">
			<Each of={props.files} key={(f) => f.id}>
				{(file) => (
					<Pressable
						label={t("attachment.open", { name: file().name })}
						onPress={() => (props.onOpen ?? showFile)(file())}
						class={`max-w-full flex-row items-center gap-2 rounded-(--radius-md) bg-muted ${pointer ? "min-h-8 px-2.5" : "min-h-11 px-3"}`}
						testID={`sent-file-${file().id}`}
					>
						<Icon name={fileIcon(file().kind)} size={pointer ? 14 : 18} tone="muted" />
						<Text class={`shrink truncate ${pointer ? "text-[13px]" : "text-[15px]"} text-foreground`}>{file().name}</Text>
					</Pressable>
				)}
			</Each>
		</View>
	);
}

function FileBody(props: { file: OpenFile; close: () => void }) {
	const shown = resource(
		() => props.file,
		(file) => file.load().then((value) => ({ value, failed: null }), (error) => ({ value: null, failed: errorText(error) })),
	);
	const height = pointer ? 420 : 460;
	return (
		<View class="shrink gap-3">
			<If when={shown()} else={<View class="h-40 items-center justify-center"><Spinner size={20} /></View>}>
				<If when={shown()?.failed}>
					<Text class={`${pointer ? "text-[13px]" : "text-base"} py-6 text-center text-muted-foreground`} testID="file-failed">{shown()?.failed}</Text>
				</If>
				<If when={shown()?.value?.uri}>
					{(uri) => <Image src={uri()} accessibilityLabel={props.file.name} class="w-full object-contain rounded-(--radius-md)" style={{ height }} testID="file-photo" />}
				</If>
				<If when={shown()?.value?.kind === "document"}>
					<Scroll class={`rounded-(--radius-md) ${pointer ? "bg-muted" : "bg-card dark:bg-raised"}`} style={{ maxHeight: height }} contentStyle={{ padding: 14 }}>
						<Text class={`select-text font-mono text-foreground ${pointer ? "text-xs" : "text-[13px]"} leading-normal`} testID="file-text">{shown()?.value?.text}</Text>
					</Scroll>
				</If>
			</If>
			<If when={props.file.remove}>
				<Button
					label={t("attachment.removeFile")}
					icon="trash-2"
					variant="ghost"
					onPress={() => {
						props.close();
						props.file.remove!();
					}}
					class="self-center"
					testID="file-remove"
				/>
			</If>
		</View>
	);
}

/** The sheet of the open file, one for the window: from the bottom on phones, a dialog with a pointer. */
export function FileSheet() {
	const close = () => openFile.set(null);
	const name = () => openFile()?.name ?? "";
	const body = () => <If when={openFile()}>{(file) => <FileBody file={file()} close={close} />}</If>;
	if (pointer)
		return (
			<Dialog open={openFile() !== null} onOpenChange={(open) => !open && close()} title={name()} testID="file-sheet" footer={<Button label={t("common.done")} variant="primary" onPress={close} testID="file-done" />}>
				{body()}
			</Dialog>
		);
	return (
		<ContentSheet open={openFile() !== null} onClose={close} label={name()} testID="file-sheet">
			<View class="gap-3 px-4">
				<View class="flex-row items-center gap-2">
					<View class="w-11" />
					<Text role="header" class="flex-1 truncate text-center text-[17px] font-semibold text-foreground">{name()}</Text>
					<IconButton icon="x" label={t("common.close")} variant="secondary" shape="round" onPress={close} testID="file-close" />
				</View>
				{body()}
			</View>
		</ContentSheet>
	);
}
