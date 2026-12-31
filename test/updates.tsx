// Settings → Updates with a button that moves a download on, for tests: a stand-in for the updater gets no callbacks.
import { mount, View } from "nsh";
import { Button } from "nsh/base";
import { Window } from "nsh/desktop";
import { UpdatesPage } from "../src/screens/Updates";
import { progressOf } from "../src/updates";

let received = 40;

mount(() => (
	<Window id="main">
		{() => (
			<View class="flex-1 bg-background">
				<Button onPress={() => progressOf("0.0.2")({ received: ++received, total: 100 })} testID="progress" class="h-8 w-8" />
				<UpdatesPage />
			</View>
		)}
	</Window>
));
