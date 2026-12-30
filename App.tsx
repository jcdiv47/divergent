// The app shell: starts the native side, then shows the welcome screen until this device belongs to a space, and the
// workspace for the device after (the sidebar on the Mac and a wide iPad, the stack on phones). No page logic here.

import { lifecycle, effect, mount, Text, untracked, View } from "nsh";
import { Window } from "nsh/desktop";
import { t } from "nsh/i18n";
import { agentFatal, inSpace, openedAlert, removedFromSpace, setAttended, space, spaceKnown, spaceView, startAgent } from "./src/agent";
import { startQueue } from "./src/queue";
import { onThread, place, showBot, shownRoom, wide } from "./src/nav";
import { appearance } from "./src/screens/Settings";
import { Welcome } from "./src/screens/Welcome";
import { AddDeviceSheet, JoinSpaceSheet, SaveCodeSheet } from "./src/screens/Space";
import { DesktopShell } from "./src/shell/Desktop";
import { MobileShell } from "./src/shell/Mobile";
import { installMenuBar } from "./src/shell/MenuBar";
import { installQuickAsk } from "./src/screens/QuickAsk";
import { Spinner, toast } from "nsh-ui";
import { AppToaster } from "./src/ui";
import { startUpdates } from "./src/updates";

startAgent();
startQueue();
installMenuBar();
installQuickAsk();
startUpdates();
void appearance;

// The space notifies only while no window shows a Thread or the bots; the Thread on screen is read.
effect(() => {
	const active = lifecycle() === "active";
	// A phone's connection ended while the app was away.
	if (active) untracked(() => void space.wake());
	setAttended(active && (wide() ? place() === "thread" || onThread() || shownRoom() !== undefined : true), active && onThread());
});

// A pressed notification opens the Thread of its bot, once the space has said which bots there are.
effect(() => {
	const id = openedAlert();
	const bots = spaceView()?.bots;
	if (id === null || !bots) return;
	untracked(() => {
		openedAlert.set(null);
		if (bots.some((bot) => bot.id === id)) showBot(id);
	});
});

// Another device removed this one: the space's bots are gone from the list, and this says why.
effect(() => {
	if (!removedFromSpace()) return;
	untracked(() => {
		removedFromSpace.set(false);
		toast(t("space.removed"), { description: t("space.removedDetail") });
	});
});

function App() {
	return (
		<View class="flex-1 bg-background">
			<If
				when={!agentFatal()}
				else={
					<View class="flex-1 items-center justify-center gap-2 p-8">
						<Text class="text-lg font-semibold text-foreground">{t("agent.couldntStart")}</Text>
						<Text class="text-center text-sm text-muted-foreground">{agentFatal() ?? ""}</Text>
					</View>
				}
			>
				<If when={spaceKnown()} else={<View class="flex-1 items-center justify-center"><Spinner class="size-4 text-muted-foreground" /></View>}>
					<If when={inSpace()} else={<Welcome />}>{wide() ? <DesktopShell /> : <MobileShell />}</If>
				</If>
			</If>
			<JoinSpaceSheet />
			<AddDeviceSheet />
			<SaveCodeSheet />
			<AppToaster />
		</View>
	);
}

// Closing the window hides it: the app keep running until a deliberate Quit.
mount(() => (
	<Window id="main" closeOnPress={false} onClosePress={() => Window.get("main")?.hide()}>
		{App}
	</Window>
));
