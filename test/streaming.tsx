// The Thread with a count of what ran since the last press of Count, for tests: what a streamed token wakes.
import { effect, mount, signal, Text, untracked, View } from "nsh";
import { Window } from "nsh/desktop";
import { Agent } from "divergent-native";
import { currentBotRecord, keyState, liveState, startAgent, threadItems } from "../src/agent";
import { ThreadView } from "../src/screens/Thread";
import { heldFor, threadRows } from "../src/thread-rows";
import { Button, Toaster } from "../src/ui";

const ran = { rows: 0, hold: 0, live: 0, keys: 0, together: 0, serialized: 0 };
const shown = signal("");

const stringify = JSON.stringify;
JSON.stringify = ((value: unknown, ...rest: []) => {
	if (value !== null && typeof value === "object" && "kind" in value && "id" in value) ran.serialized++;
	return stringify(value, ...rest);
}) as typeof JSON.stringify;

startAgent();

effect(() => { threadRows(); ran.rows++; });
effect(() => { heldFor(untracked(threadItems).at(-1)?.id ?? "a2"); ran.hold++; });
effect(() => { liveState(); ran.live++; });
effect(() => { keyState(); ran.keys++; });
effect(() => { threadItems(); liveState(); currentBotRecord(); ran.together++; });

const count = () => {
	shown.set(Object.entries(ran).map(([name, times]) => `${name} ${times}`).join(", "));
	for (const name of Object.keys(ran) as (keyof typeof ran)[]) ran[name] = 0;
};

/** A key saved by a field of its own, which only the native side sees. */
const addBrave = () => {
	const keys = Agent.keys() as Record<string, boolean>;
	(Agent as { keys: () => unknown }).keys = () => ({ ...keys, brave: true });
};

mount(() => (
	<Window id="main">
		{() => (
			<View class="flex-1 bg-background">
				<View class="flex-row gap-2 pt-14">
					<Button label="Count" onPress={count} />
					<Button label="Add Brave" onPress={addBrave} />
				</View>
				<Text testID="ran">{shown()}</Text>
				<Text>{keyState().brave ? "Brave is there" : "No Brave"}</Text>
				<ThreadView />
				<Toaster />
			</View>
		)}
	</Window>
));
