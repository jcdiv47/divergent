// The app shell: starts the agent on this device, then shows Set Up Jarvis until there is a model key, and the
// workspace for the device after (the sidebar on the Mac and a wide iPad, the stack on phones). No page logic here.

import { computed, lifecycle, effect, mount, Text, View } from "nsh";
import { Window } from "nsh/desktop";
import { t } from "nsh/i18n";
import { agentFatal, agentReady, currentHubReach, deviceState, hasModelKey, hubState, setAttended, startAgent } from "./src/agent";
import { onThread, place, push, wide } from "./src/nav";
import { appearance } from "./src/screens/Settings";
import { Welcome } from "./src/screens/Welcome";
import { ConnectSheet, SetupLinkSheet } from "./src/screens/Kits";
import { DesktopShell, openSettings } from "./src/shell/Desktop";
import { MobileShell } from "./src/shell/Mobile";
import { installMenuBar } from "./src/shell/MenuBar";
import { installQuickAsk } from "./src/screens/QuickAsk";
import { Spinner, Toaster } from "./src/ui";
import { startUpdates } from "./src/updates";

startAgent();
installMenuBar();
installQuickAsk();
startUpdates();
void appearance;

// The agent notifies only while no window shows a Thread or the list of bots; the Thread on screen is read.
effect(() => {
	const active = lifecycle() === "active";
	setAttended(active && (wide() ? place() === "thread" : true), active && onThread());
});

/** The phone opens on the list of bots, or in the one Thread there is, which takes knowing the bots. */
const known = computed(() => wide() || deviceState() !== null || hubState() !== null);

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
				<If when={hasModelKey() || currentHubReach() !== null} else={<Welcome onOpenSettings={() => (wide() ? openSettings("running") : push({ name: "settings-page", page: "running" }))} />}>
						<If when={known()} else={<View class="flex-1 items-center justify-center"><Spinner size={22} label={t("agent.starting")} /></View>}>
							{wide() ? <DesktopShell /> : <MobileShell />}
						</If>
					</If>
				</If>
			</If>
			<SetupLinkSheet />
			<ConnectSheet />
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
