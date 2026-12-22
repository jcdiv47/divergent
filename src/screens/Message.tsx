// A message from further back than the live Thread holds (docs/architecture/app.md "Citing an answer"): the cited
// answer with the messages around it, read-only, opened at the passage.

import { resource, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type Citation, type Item, request } from "../agent";
import { holdsEntry, showPassage } from "../citations";
import { Page } from "../components/Page";
import { Answer, UserMessage } from "../components/thread";
import { Empty, Spinner } from "../ui";

export function MessagePage(props: { citation: Citation }) {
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
				.catch(() => failed),
	);
	return (
		<Page title={t("thread.message")} testID="message-page">
			<If when={items()} else={<View class="items-center py-8"><Spinner size={18} /></View>}>
				<If when={items() !== failed} else={<Empty icon="message-square" title={t("citation.missing")} description={t("citation.missingDetail")} />}>
					<Each of={items() === failed ? [] : (items() as Item[])} key={(i) => i.id}>
						{(item) => {
							const i = item();
							return i.kind === "user" ? <UserMessage item={i} /> : i.kind === "answer" ? <Answer item={i} /> : <Text />;
						}}
					</Each>
				</If>
			</If>
		</Page>
	);
}
