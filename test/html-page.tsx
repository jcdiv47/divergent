// What an HTML page saves, with buttons that send as a page would: a headless web view sends no messages.
import { mount, View } from "nsh";
import { Window } from "nsh/desktop";
import { deviceState, selectBot, startAgent } from "../src/agent";
import { pageSaves } from "../src/components/HtmlPage";
import { Button, Toaster } from "../src/ui";

startAgent();

function Saves() {
	const saves = pageSaves(() => deviceState()!.artifacts[0]!, () => ["add"]);
	const send = (action: string, value: string) => () => saves.heard(JSON.stringify({ action, args: { value } }));
	return (
		<View class="flex-1">
			<Button label="Send Coffee" onPress={send("add", "Coffee")} />
			<Button label="Send Wipe" onPress={send("wipe", "")} />
			<Button label="Other Bot" onPress={() => selectBot("homelab", null)} />
			<Button label="Send Many" onPress={() => Array.from({ length: 100 }, (_, i) => send("add", String(i))())} />
		</View>
	);
}

mount(() => (
	<Window id="main">
		{() => (
			<View class="flex-1 bg-background">
				<If when={deviceState()}>
					<Saves />
				</If>
				<Toaster />
			</View>
		)}
	</Window>
));
