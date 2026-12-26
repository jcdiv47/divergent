// The app shell: starts the agent on this device, then shows Set Up Jarvis until there is a model key, and the
// workspace for the device after (the sidebar on the Mac and a wide iPad, the stack on phones). No page logic here.

import { lifecycle, effect, mount, platform, Text, untracked, View } from "nsh";
import { Window } from "nsh/desktop";
import { t } from "nsh/i18n";
import { agentFatal, agentReady, currentHubReach, deviceState, hasModelKey, openedAlert, removedByHub, removedFromSpace, setAttended, space, startAgent } from "./src/agent";
import { onThread, place, showBot, wide } from "./src/nav";
import { appearance } from "./src/screens/Settings";
import { Welcome } from "./src/screens/Welcome";
import { ConnectSheet, SetupLinkSheet } from "./src/screens/Kits";
import { AddDeviceSheet, JoinSpaceSheet, SaveCodeSheet } from "./src/screens/Space";
import { DesktopShell, openSettings } from "./src/shell/Desktop";
import { MobileShell, WelcomeShell } from "./src/shell/Mobile";
import { installMenuBar } from "./src/shell/MenuBar";
import { installQuickAsk } from "./src/screens/QuickAsk";
import { Spinner, toast, Toaster } from "./src/ui";
import { startUpdates } from "./src/updates";

startAgent();
installMenuBar();
installQuickAsk();
startUpdates();
void appearance;

// The agent notifies only while no window shows a Thread or the bots; the Thread on screen is read.
effect(() => {
	const active = lifecycle() === "active";
	// A phone's connection ended while the app was away.
	if (active) untracked(() => void space.wake());
	setAttended(active && (wide() ? place() === "thread" : true), active && onThread());
});

// A pressed notification opens the Thread of its bot, once the agent has said which bots there are.
effect(() => {
	const id = openedAlert();
	const bots = deviceState()?.bots;
	if (id === null || !bots) return;
	untracked(() => {
		openedAlert.set(null);
		if (bots.some((bot) => bot.id === id)) showBot(id);
	});
});

// The Mac unpaired this device: its bots are gone from the list, and this says why.
effect(() => {
	const mac = removedByHub();
	if (mac === null) return;
	untracked(() => {
		removedByHub.set(null);
		toast({ title: t("devices.link.removed", { mac }), description: t("devices.link.removedDetail") });
	});
});

// Another device removed this one: the space's bots are gone from the list, and this says why.
effect(() => {
	if (!removedFromSpace()) return;
	untracked(() => {
		removedFromSpace.set(false);
		toast({ title: t("space.removed"), description: t("space.removedDetail") });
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
				<If when={agentReady() || hasModelKey()} else={<View class="flex-1 items-center justify-center"><Spinner size={22} label={t("agent.starting")} /></View>}>
					{/* A device paired to a Mac uses the Mac's bots even without a model key of its own. */}
				<If when={hasModelKey() || currentHubReach() !== null} else={platform.desktop ? <Welcome onOpenSettings={() => openSettings("running")} /> : <WelcomeShell />}>
						{wide() ? <DesktopShell /> : <MobileShell />}
					</If>
				</If>
			</If>
			<SetupLinkSheet />
			<ConnectSheet />
			<JoinSpaceSheet />
			<AddDeviceSheet />
			<SaveCodeSheet />
			<Toaster />
		</View>
	);
}

// Closing the window hides it: the app (and the agent) keep running until a deliberate Quit.
mount(() => (
	<Window id="main" closeOnPress={false} onClosePress={() => Window.get("main")?.hide()}>
		{App}
	</Window>
));
