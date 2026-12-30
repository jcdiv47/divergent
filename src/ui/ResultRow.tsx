// A row of the search's results (docs/DESIGN.md "Search"): what was found, when, and one line of the words around the match,
// which is bold in the accent. A bot and what was said in its Thread have the bot's avatar; anything else has its icon, with
// the avatar of the bot it belongs to on the corner.

import { Text, View } from "nsh";
import { Button as BaseButton } from "nsh/base";
import { BotAvatar, type Face } from "./BotAvatar";
import { Icon, type IconName } from "./Icon";
import { transition } from "./motion";
import { pointer } from "./size";

/** A text cut where a phrase shows in it, whatever its case. */
function marked(text: string, phrase: string): { text: string; match: boolean }[] {
	const out: { text: string; match: boolean }[] = [];
	const low = text.toLowerCase();
	const q = phrase.trim().toLowerCase();
	let from = 0;
	for (let at = q ? low.indexOf(q) : -1; at >= 0; at = low.indexOf(q, from)) {
		if (at > from) out.push({ text: text.slice(from, at), match: false });
		out.push({ text: text.slice(at, at + q.length), match: true });
		from = at + q.length;
	}
	if (from < text.length) out.push({ text: text.slice(from), match: false });
	return out;
}

function Words(props: { text: string; mark?: string; class: string }) {
	return (
		<Text class={props.class}>
			<Each of={marked(props.text, props.mark ?? "")}>{(part) => <Text class={part().match ? "font-semibold text-accent-foreground" : ""}>{part().text}</Text>}</Each>
		</Text>
	);
}

export function ResultRow(props: {
	title: string;
	/** None for a bot offered before anything is typed. */
	line?: string;
	/** The phrase to mark, and where: in the title when that is what matched, else in the line. */
	mark: string;
	marks: "title" | "line";
	time?: string;
	/** The bot's: beside an `icon` it stands small on its corner. */
	avatar?: Face;
	icon?: IconName;
	/** All of the row in words, for screen readers. */
	label: string;
	onPress: () => void;
	testID?: string;
}) {
	const slot = pointer ? 32 : 48;
	return (
		<BaseButton
			onPress={props.onPress}
			accessibilityLabel={props.label}
			testID={props.testID}
			style={{ borderCurve: "continuous" }}
			class={`w-full flex-row items-center px-2.5 ${pointer ? "gap-2.5 rounded-(--radius-sm) py-2" : "gap-3 rounded-(--radius-md) py-2.5"} ${transition.wash} hover:bg-hover active:bg-pressed focus-visible:outline-2 focus-visible:outline-ring`}
		>
			<If when={props.icon} else={<BotAvatar {...props.avatar!} size={pointer ? "md" : "lg"} />}>
				<View accessibilityElementsHidden class="shrink-0 items-center justify-center rounded-full bg-fill" style={{ width: slot, height: slot }}>
					<Icon name={props.icon!} size={Math.round(slot * 0.46)} tone="muted" />
					<If when={props.avatar}>
						{/* A ring of the page's ground parts the two discs. */}
						<View class="absolute -end-1 -bottom-1 rounded-full bg-background p-0.5">
							<BotAvatar {...props.avatar!} size="corner" />
						</View>
					</If>
				</View>
			</If>
			<View class="min-w-0 flex-1 gap-0.5">
				<View class="flex-row items-center gap-2">
					<Words text={props.title} mark={props.marks === "title" ? props.mark : undefined} class={`min-w-0 flex-1 truncate font-medium text-foreground ${pointer ? "text-[13px]" : "text-[17px]"}`} />
					<If when={props.time}>
						<Text class={`shrink-0 tabular-nums text-muted-foreground ${pointer ? "text-xs" : "text-[13px]"}`}>{props.time}</Text>
					</If>
				</View>
				<If when={props.line}>
					<Words text={props.line!} mark={props.marks === "line" ? props.mark : undefined} class={`truncate text-muted-foreground ${pointer ? "text-xs" : "text-[15px]"}`} />
				</If>
			</View>
		</BaseButton>
	);
}
