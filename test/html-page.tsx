// What an HTML page saves, with buttons that send as a page would: a headless web view sends no messages.
import { mount, View } from "nsh";
import { Window } from "nsh/desktop";
import { spaceView, selectBot, startAgent } from "../src/agent";
import { pageSaves } from "../src/components/HtmlPage";
import { Button } from "nsh-ui";
import { AppToaster } from "../src/ui";

startAgent();

function Saves() {
	const saves = pageSaves(() => spaceView()!.artifacts[0]!, () => ["add"]);
	const send = (action: string, value: string) => () => saves.heard(JSON.stringify({ action, args: { value } }));
	return (
		<View class="flex-1">
			<Button variant="secondary" onPress={send("add", "Coffee")}>Send Coffee</Button>
			<Button variant="secondary" onPress={send("wipe", "")}>Send Wipe</Button>
			<Button variant="secondary" onPress={() => selectBot("homelab")}>Other Bot</Button>
			<Button variant="secondary" onPress={() => Array.from({ length: 100 }, (_, i) => send("add", String(i))())}>Send Many</Button>
		</View>
	);
}

mount(() => (
	<Window id="main">
		{() => (
			<View class="flex-1 bg-background">
				<If when={spaceView()}>
					<Saves />
				</If>
				<AppToaster />
			</View>
		)}
	</Window>
));
