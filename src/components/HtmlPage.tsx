// An artifact's HTML page (docs/architecture/artifacts.md "HTML pages"): the bot's page in a web view without network,
// filling the window under the header. What it saves goes to the artifact's own data at once.

import { computed, effect, signal, untracked, View, WebView, type WebViewRef } from "nsh";
import { t } from "nsh/i18n";
import { type Artifact, currentHub, request, requestOf } from "../agent";
import { errorText } from "../errors";
import { pageDocument, type PageState, readProposal } from "../page-document";
import { pageTheme } from "../page-theme";
import { Button, Empty, pointer, Spinner, toastError } from "../ui";

type Source = { rev: number; html: string; actions: string[] };

/** What a page may save in a minute, so a script that runs away can't keep the agent busy. */
const SAVES = 60;

/** What a page saves: only by the actions its artifact has, one after another, without asking. They change nothing but
 * the artifact's own data. */
export function pageSaves(artifact: () => Artifact, actions: () => string[]) {
	let last: Promise<void> = Promise.resolve();
	let recent: number[] = [];
	let warned = false;
	const warn = (why: string) => {
		if (!warned) toastError(t("artifact.actionFailed"), why);
		warned = true;
	};
	const heard = (data: string) => {
		const asked = readProposal(data);
		const { id, botId, status } = artifact();
		if (asked === null || status !== "active") return;
		if (!actions().includes(asked.action)) return warn(t("artifact.noAction", { action: asked.action.slice(0, 60) }));
		const now = Date.now();
		recent = recent.filter((at) => now - at < 60_000);
		if (recent.length >= SAVES) return warn(t("artifact.tooOften"));
		recent.push(now);
		// Where the page is, whichever bot is on screen by its turn: another device has an artifact of the same ID.
		const hub = untracked(currentHub);
		last = last.then(() => requestOf(botId, hub, "act", { artifactId: id, action: asked.action, args: asked.args })).then(
			() => undefined,
			(error) => toastError(t("artifact.actionFailed"), errorText(error)),
		);
	};
	/** Another definition: what was wrong with the page may be put right. */
	const reset = () => (warned = false);
	return { heard, reset };
}

export function HtmlPage(props: { artifact: Artifact }) {
	const source = signal<Source | null>(null);
	const failed = signal<string | null>(null);
	const saves = pageSaves(() => props.artifact, () => source()?.actions ?? []);
	let web: WebViewRef | undefined;
	let reading = 0;
	const state = (): PageState => ({ model: props.artifact.model, theme: pageTheme(), readOnly: props.artifact.status !== "active" });

	const read = async () => {
		const turn = ++reading;
		failed.set(null);
		try {
			const found = await request<Source>("artifact-page", { id: props.artifact.id });
			if (turn !== reading) return;
			saves.reset();
			source.set(found);
		} catch (error) {
			if (turn === reading) failed.set(errorText(error));
		}
	};
	// A new definition is another page; new data reaches the one on screen, which keeps its place.
	// Computed, because every state from the agent is a new object, whether or not this changed in it.
	const htmlRev = computed(() => props.artifact.htmlRev);
	effect(() => {
		const rev = htmlRev();
		untracked(() => rev !== undefined && void read());
	});
	const document = () => {
		const found = source();
		return found === null ? "" : untracked(() => pageDocument(props.artifact.title, found.html, state()));
	};
	const said = computed(() => JSON.stringify(state()));
	const tell = () => web?.postMessage(untracked(said));
	effect(() => {
		const now = said();
		untracked(() => web?.postMessage(now));
	});

	return (
		<View class="flex-1" testID="html-page">
			<If
				when={failed() === null && props.artifact.error === undefined}
				else={
					<View class="flex-1 items-center justify-center">
						<Empty icon="circle-alert" title={t("artifact.pageFailed")} description={failed() ?? t("artifact.broken", { error: props.artifact.error ?? "" })} action={failed() === null ? undefined : <Button label={t("thread.tryAgain")} size={pointer ? "sm" : "md"} onPress={() => void read()} />} />
					</View>
				}
			>
				<If when={source() !== null} else={<View class="flex-1 items-center justify-center"><Spinner size={22} label={t("artifact.loadingPage")} /></View>}>
					<WebView
						ref={(node) => (web = node)}
						html={document()}
						incognito
						allowNavigation={[]}
						class="flex-1 bg-background"
						accessibilityLabel={props.artifact.title}
						onLoad={tell}
						onMessage={(e) => saves.heard(e.data)}
						onError={(e) => failed.set(e.message)}
						testID="html-page-view"
					/>
				</If>
			</If>
		</View>
	);
}
