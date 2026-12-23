// Quick Ask on the Mac (docs/architecture/app.md "On the Mac", docs/DESIGN.md "Mac utility windows"): a window of its
// own that asks the bot selected in the main window. Return sends, Shift-Return adds a line, and Escape closes it with
// the unsent question kept in memory for that bot; switching bots or quitting clears these drafts. Replies and
// approvals appear in the Thread. Its global shortcut, ⌥⌘J, registers only when it is turned on.

import { effect, signal, Storage, Text, untracked, View } from "nsh";
import { currentWindow, GlobalShortcut, isAvailable, Window } from "nsh/desktop";
import { t } from "nsh/i18n";
import { bringToFront, currentBot, deviceState, hasModelKey, requestFor } from "../agent";
import { errorText } from "../errors";
import { IconButton, TextArea, Toaster, toastError } from "../ui";

/** ⌥⌘J. */
export const QUICK_ASK_SHORTCUT = "alt+cmd+j";

/** Unsent questions by bot, in memory only. */
const drafts = signal<Record<string, string>>({});
let lastBot = untracked(currentBot);
effect(() => {
	const bot = currentBot();
	if (bot === lastBot) return;
	lastBot = bot;
	untracked(() => drafts.set({}));
});

/** Whether ⌥⌘J is on, and whether another app holds it. */
export const shortcutOn = signal(false);
export const shortcutTaken = signal(false);

/** Opens Quick Ask, or brings it to the front. */
export function openQuickAsk() {
	if (!isAvailable) return;
	const win = Window.open(() => <QuickAsk />, {
		id: "quick-ask",
		title: t("settings.quickAsk.title"),
		kind: "normal",
		defaultSize: { width: 560, height: 168 },
		minSize: { width: 420, height: 168 },
		defaultPosition: "center",
		restoreBounds: true,
		resizable: true,
		minimizable: false,
		maximizable: false,
		closeOnEscape: true,
		level: "floating",
		activate: true,
		titleBar: { style: "hidden", height: 44, controlsOffset: { x: 16, y: 15 } },
	});
	bringToFront();
	win.focus();
}

/** Turns ⌥⌘J on or off, kept on this Mac. Resolves whether the system gave it to the app. */
export async function setQuickAskShortcut(on: boolean): Promise<boolean> {
	if (!isAvailable) return false;
	shortcutOn.set(on);
	void Storage.setItem("quick-ask-shortcut", on ? "on" : "off");
	if (!on) {
		GlobalShortcut.unregister(QUICK_ASK_SHORTCUT);
		shortcutTaken.set(false);
		return false;
	}
	const taken = !(await GlobalShortcut.register(QUICK_ASK_SHORTCUT, openQuickAsk));
	shortcutTaken.set(taken);
	return !taken;
}

/** Registers ⌥⌘J at launch when it was turned on. */
export function installQuickAsk() {
	if (!isAvailable) return;
	void Storage.getItem("quick-ask-shortcut").then((v) => {
		if (v === "on") void setQuickAskShortcut(true);
	});
}

function QuickAsk() {
	const win = currentWindow();
	const sending = signal(false);
	const botId = () => currentBot();
	const botName = () => deviceState()?.bots.find((b) => b.id === botId())?.name ?? "Jarvis";
	const draft = () => drafts()[botId()] ?? "";
	const setDraft = (text: string) => drafts.update((d) => ({ ...d, [untracked(botId)]: text }));
	const send = async () => {
		const text = draft().trim();
		const bot = untracked(botId);
		if (!text || sending()) return;
		if (!hasModelKey()) {
			toastError(t("thread.needsKey"), t("thread.needsKeyDetail"));
			return;
		}
		sending.set(true);
		try {
			await requestFor(bot, "submit", { text, source: "quick-ask" });
			drafts.update((d) => {
				const next = { ...d };
				delete next[bot];
				return next;
			});
			win.close();
		} catch (error) {
			toastError(t("common.sendFailed"), errorText(error));
		} finally {
			sending.set(false);
		}
	};
	return (
		<View class="flex-1 gap-2 bg-background px-4 pb-3" testID="quick-ask">
			<View desktop={{ windowDrag: true }} class="h-11 flex-row items-center justify-center">
				<Text role="header" class="text-[13px] font-semibold text-foreground">{t("quickAsk.ask", { bot: botName() })}</Text>
			</View>
			<View class="flex-1 flex-row items-end gap-2 rounded-(--radius-md) bg-muted p-1.5" style={{ borderCurve: "continuous" }}>
				<TextArea
					value={draft()}
					onChange={setDraft}
					onSubmit={() => void send()}
					submitBehavior="submit"
					autoFocus
					label={t("quickAsk.question", { bot: botName() })}
					placeholder={t("quickAsk.placeholder", { bot: botName() })}
					testID="quick-ask-input"
					class="flex-1 self-stretch bg-transparent px-2 py-1.5"
				/>
				<IconButton icon="arrow-up" label={t("common.send")} variant="primary" shape="round" disabled={!draft().trim()} loading={sending()} onPress={() => void send()} testID="quick-ask-send" />
			</View>
			<Text class="text-center text-[11px] text-muted-foreground">{t("quickAsk.note")}</Text>
			<Toaster window="quick-ask" />
		</View>
	);
}
