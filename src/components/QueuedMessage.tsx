// A message that waits for the space (docs/DESIGN.md "Connection"): a bubble at reduced strength with a clock, whose press
// offers to edit, copy or remove it. It takes full strength in place once the server has it.

import { Clipboard, Text, untracked, View } from "nsh";
import { Button as BaseButton } from "nsh/base";
import { t } from "nsh/i18n";
import { draftsOf, setDrafts, showDraft } from "../attachments";
import { messageParts, openCitation, plainMessage } from "../citations";
import { errorText } from "../errors";
import { dayAndTime } from "../format";
import { composerSeed } from "../nav";
import { asksFirst, isGoing, isTaken, type Queued, sendNow, takeOut } from "../queue";
import { Button, Icon, Menu, MenuItem, pointer, toastError } from "../ui";
import { SentFiles } from "./Attachments";
import { CitationChip } from "./Citation";
import { MessageTime } from "./MessageTime";

const continuous = { borderCurve: "continuous" as const };

export function QueuedMessage(props: { item: Queued }) {
	const q = () => props.item;
	const old = () => asksFirst(q());
	const fixed = () => isGoing(q().id) || isTaken(q().id);
	const attempt = (work: () => Promise<unknown>) => void work().catch((error) => toastError(t("thread.queue.failed"), errorText(error)));
	const edit = () =>
		attempt(async () => {
			const message = q();
			if (!(await takeOut(message))) return;
			// What is written there already stays, after it.
			setDrafts(message.bot, [...message.files, ...untracked(() => draftsOf(message.bot))]);
			composerSeed.set({ text: message.text, citations: message.citations, before: true, at: Date.now() });
		});
	const status = () => {
		if (q().error) return t("thread.queue.refused", { why: q().error! });
		return old() ? t("thread.queue.old", { time: dayAndTime(q().at) }) : t("thread.queue.waiting");
	};
	return (
		<View class={`items-end gap-1.5 ${pointer ? "pl-[22%]" : "pl-12"}`} testID={`queued-${q().id}`}>
			<If when={q().files.length > 0}><SentFiles files={q().files} onOpen={(file) => showDraft("", q().files.find((f) => f.id === file.id)!)} /></If>
			<Menu
				trigger={
					<BaseButton accessibilityLabel={[plainMessage(q().text, q().citations), status()].filter(Boolean).join(t("list.separator"))} disabled={fixed()} class="max-w-full items-end gap-1" testID="queued-message">
						<If when={q().text}>
							<View class={`max-w-full rounded-(--radius-lg) bg-bubble px-3.5 py-2 transition-opacity duration-120 motion-reduce:transition-none ${isTaken(q().id) ? "" : "opacity-60"}`} style={continuous}>
								<Text class={`${pointer ? "text-[14px] leading-[1.45]" : "text-base leading-[1.4]"} text-bubble-foreground`}>
									{messageParts(q().text, q().citations.length).map((part) => (typeof part === "string" ? part : <CitationChip citation={q().citations[part]!} tone="bubble" onPress={() => openCitation.set({ citation: q().citations[part]! })} />))}
								</Text>
							</View>
						</If>
						<If when={!isTaken(q().id)} else={<MessageTime at={q().at} class="px-1" />}>
							<View class="flex-row items-center gap-1 px-1">
								<Icon name={q().error ? "circle-alert" : "clock"} size={pointer ? 11 : 13} tone={q().error ? "destructive" : "muted"} />
								<Text class={`shrink ${pointer ? "text-[11px]" : "text-xs"} ${q().error ? "text-destructive" : "text-muted-foreground"}`} testID="queued-status">{status()}</Text>
							</View>
						</If>
					</BaseButton>
				}
			>
				<MenuItem label={t("thread.queue.edit")} icon="pencil" onSelect={edit} testID="queued-edit" />
				<MenuItem label={t("thread.copy")} icon="copy" onSelect={() => void Clipboard.writeText(plainMessage(q().text, q().citations))} testID="queued-copy" />
				<MenuItem label={t("common.remove")} icon="trash-2" destructive onSelect={() => attempt(() => takeOut(q()))} testID="queued-remove" />
			</Menu>
			<If when={q().error || old()}>
				<Button label={q().error ? t("thread.tryAgain") : t("common.send")} size="sm" variant="tinted" onPress={() => void sendNow(q())} testID="queued-send" />
			</If>
		</View>
	);
}
