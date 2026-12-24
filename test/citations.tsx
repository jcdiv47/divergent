// The Thread with buttons that cite a passage, for tests: a headless run can't select text.
import { mount, View } from "nsh";
import { NavStack } from "nsh/base";
import { Window } from "nsh/desktop";
import { startAgent } from "../src/agent";
import { cite } from "../src/citations";
import { phoneNav } from "../src/nav";
import { MessagePage } from "../src/screens/Message";
import { ThreadView } from "../src/screens/Thread";
import { Button, Toaster } from "../src/ui";

startAgent();

mount(() => (
	<Window id="main">
		{() => (
			<View class="flex-1 bg-background">
				<View class="flex-row gap-2 pt-14">
					<Button label="Cite TAP" onPress={() => cite(12, "TAP, direct on 12 March")} />
					<Button label="Cite Fee" onPress={() => cite(14, "change it once for €70")} />
					<Button label="Cite Old" onPress={() => cite(3, "Lisbon is warm in March")} />
				</View>
				<NavStack state={phoneNav} class="flex-1">
					{(route) => (route.name === "message" ? <MessagePage citation={route.citation} /> : <View class="flex-1">{route.name === "thread" ? <ThreadView /> : null}</View>)}
				</NavStack>
				<Toaster />
			</View>
		)}
	</Window>
));
