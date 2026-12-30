// A message from further back than the live Thread holds (docs/architecture/app.md "Citing an answer"): the cited
// answer with the messages around it, read-only, opened at the passage.

import { resource, untracked, View, type ViewRef } from "nsh";
import { t } from "nsh/i18n";
import { type Citation, type Item, request, threadItems } from "../agent";
import { holdsEntry, showPassage } from "../citations";
import { Page } from "../components/Page";
import { Answer, UserMessage } from "../components/thread";
import { Badge, Spinner } from "nsh-ui";
import { EmptyState } from "../ui";

/** The message a search found, brought to the middle of the page, with a border and a label that stay. */
function Match(props: { children: import("nsh").JSX.Element }) {
	const center = (view: ViewRef) => void setTimeout(() => view.reveal({ vertical: "center" }), 60);
	return (
		<View ref={center} class="gap-2 rounded-(--panel-radius) border-2 border-primary/45 p-3" style={{ borderCurve: "continuous" }} testID="search-match">
			<View class="self-start"><Badge variant="info">{t("search.match")}</Badge></View>
			{props.children}
		</View>
	);
}

export function MessagePage(props: { citation: Citation; match?: boolean }) {
	const failed = "failed" as const;
	const items = resource(
		() => props.citation.entry,
		(entry) =>
			request<Item[]>("thread-history", { around: entry })
				.then((rows) => {
					if (!rows.some((r) => holdsEntry(r, entry))) return failed;
					showPassage(props.citation);
					return rows;
				})
				.catch(() => {
					// Without a connection: from what this device has of the Thread.
					const rows = untracked(threadItems).filter((r) => r.kind === "user" || r.kind === "answer");
					const at = rows.findIndex((r) => holdsEntry(r, entry));
					if (at < 0) return failed;
					showPassage(props.citation);
					return rows.slice(Math.max(0, at - 20), at + 20);
				}),
	);
	return (
		<Page title={t("thread.message")} testID="message-page">
			<If when={items()} else={<View class="items-center py-8"><Spinner class="size-4.5 text-muted-foreground" /></View>}>
				<If when={items() !== failed} else={<EmptyState icon="message-square" title={t("citation.missing")} description={t("citation.missingDetail")} />}>
					<Each of={items() === failed ? [] : (items() as Item[])} key={(i) => i.id}>
						{(item) => {
							const i = item();
							const message = i.kind === "user" ? <UserMessage item={i} /> : i.kind === "answer" ? <Answer item={i} /> : null;
							return props.match && holdsEntry(i, props.citation.entry) ? <Match>{message}</Match> : message;
						}}
					</Each>
				</If>
			</If>
		</Page>
	);
}
