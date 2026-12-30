// A PDF before it is attached (docs/DESIGN.md "Attachments"): its pages' text, read on this device, to choose from. Only the
// text of the chosen pages goes to the assistant.

import { Scroll, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type PdfPage, pagesText, reviewing, type Review, TEXT_BYTES, textBytes } from "../attachments";
import { Badge, Button, Spinner } from "nsh-ui";
import { CheckItem, FormSheet, pointer } from "../ui";

const small = pointer ? "text-xs" : "text-[13px]";

function Page(props: { page: PdfPage; chosen: boolean; first: boolean; onChoose: (chosen: boolean) => void }) {
	const whole = signal(false);
	const label = () => t("attachment.page", { number: props.page.number });
	return (
		<View class={`gap-1 ${pointer ? "px-3 py-2" : "px-4 py-1.5"} ${props.first ? "" : "border-t border-border"}`}>
			<View class="flex-row items-center justify-between gap-2">
				<CheckItem checked={props.chosen} label={label()} onChange={props.onChoose} testID={`pdf-page-${props.page.number}`} />
				<If when={props.page.recognised}>
					<Badge variant="secondary">{t("attachment.recognised")}</Badge>
				</If>
			</View>
			<View role="button" accessibilityLabel={t("attachment.pageText", { number: props.page.number })} accessibilityState={{ expanded: whole() }} onPress={() => whole.update((on) => !on)} class={pointer ? "ps-7.5" : "ps-9 pb-2"}>
				<Text class={`${small} leading-snug text-muted-foreground ${whole() ? "" : "line-clamp-3"}`}>{props.page.text}</Text>
			</View>
		</View>
	);
}

function Pages(props: { review: Review; chosen: number[]; onChoose: (chosen: number[]) => void }) {
	const pages = () => props.review.pages ?? [];
	const all = () => props.chosen.length === pages().length;
	const size = () => textBytes(pagesText(pages(), props.chosen));
	const over = () => size() > TEXT_BYTES;
	return (
		<View class={`gap-3 ${pointer ? "shrink" : "flex-1"}`}>
			<View class="flex-row items-center justify-between gap-2">
				<Text class={`${small} shrink tabular-nums ${over() ? "text-destructive" : "text-muted-foreground"}`} accessibilityLiveRegion="polite" testID="pdf-size">
					{t("attachment.size", { size: Math.ceil(size() / 1024), most: TEXT_BYTES / 1024 })}
				</Text>
				<Button variant="ghost" size="sm" onPress={() => props.onChoose(all() ? [] : pages().map((p) => p.number))} testID="pdf-all">{t(all() ? "attachment.none" : "attachment.all")}</Button>
			</View>
			<Scroll class={pointer ? "max-h-90 shrink rounded-(--radius-xl) bg-card" : "-mx-4 flex-1"}>
				<Each of={pages()} key={(p) => p.number}>
					{(page, i) => (
						<Page
							page={page()}
							first={i() === 0}
							chosen={props.chosen.includes(page().number)}
							onChoose={(on) => props.onChoose(on ? [...props.chosen, page().number] : props.chosen.filter((n) => n !== page().number))}
						/>
					)}
				</Each>
				<If when={props.review.skipped.length > 0}>
					<Text class={`${small} px-4 py-3 text-muted-foreground`} testID="pdf-skipped">{t("attachment.skipped", { pages: props.review.skipped.join(t("list.separator")) })}</Text>
				</If>
			</Scroll>
		</View>
	);
}

/** The sheet of the PDF being attached, one for the window. */
export function PdfReview() {
	const close = () => reviewing()?.answer(null);
	const chosen = () => reviewing()?.chosen ?? [];
	const fits = () => {
		const review = reviewing();
		return !!review?.pages && chosen().length > 0 && textBytes(pagesText(review.pages, chosen())) <= TEXT_BYTES;
	};
	return (
		<FormSheet
			open={reviewing() !== null}
			onClose={close}
			title={reviewing()?.name ?? ""}
			description={t("attachment.reviewDetail")}
			commitLabel={t("attachment.attachText")}
			disabled={!fits()}
			onCommit={() => reviewing()?.answer(chosen())}
			testID="pdf-review"
			commitTestID="pdf-attach"
			cancelTestID="pdf-cancel"
		>
			<If when={reviewing()}>
				{(review) => (
					<If when={review().pages} else={<View class="h-40 items-center justify-center"><Spinner class="size-5 text-muted-foreground" accessibilityLabel={t("attachment.reading")} /></View>}>
						<Pages review={review()} chosen={review().chosen} onChoose={(pages) => reviewing.update((now) => now && { ...now, chosen: pages })} />
					</If>
				)}
			</If>
		</FormSheet>
	);
}
