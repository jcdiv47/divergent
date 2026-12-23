// Which bots may use a server or a host (docs/DESIGN.md "Setup and editing tools"): every bot, or the ones chosen here.
// Part of the editor's draft, saved with the rest of it.

import { signal, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { deviceState } from "../agent";
import { Group, pointer, Row, Segmented, Switch } from "../ui";
import { avatarOf } from "./look";

/** `value`: the bots it is limited to, or null for every bot. With one bot and no limit there is nothing to choose. */
export function BotsAllowed(props: { value: string[] | null; onChange: (bots: string[] | null) => void }) {
	const bots = () => deviceState()?.bots ?? [];
	const chosen = () => props.value ?? [];
	/** Who was chosen, kept while All Bots is tried: everyone at first, to turn off the ones it isn't for. */
	const last = signal(untracked(() => props.value ?? bots().map((b) => b.id)));
	const choose = (list: string[]) => {
		last.set(list);
		props.onChange(list);
	};
	return (
		<If when={bots().length > 1 || props.value !== null}>
			<Group title={t("allowed.title")} note={t(props.value === null ? "allowed.allNote" : chosen().length === 0 ? "allowed.noneNote" : "allowed.someNote")} testID="bots-allowed">
				<View class={pointer ? "p-3" : "p-4"}>
					<Segmented label={t("allowed.title")} options={[{ value: "all", label: t("allowed.all") }, { value: "some", label: t("allowed.some") }]} value={props.value === null ? "all" : "some"} onChange={(v) => props.onChange(v === "all" ? null : last())} />
				</View>
				<If when={props.value !== null}>
					<Each of={bots()} key={(b) => b.id}>
						{(b) => (
							<Row
								title={b().name}
								avatar={avatarOf(b())}
								action={<Switch hideLabel label={b().name} checked={chosen().includes(b().id)} onChange={(on) => choose(on ? [...chosen(), b().id] : chosen().filter((id) => id !== b().id))} testID={`allowed-${b().id}`} />}
							/>
						)}
					</Each>
				</If>
			</Group>
		</If>
	);
}

/** The names of the bots a connection is limited to, for its row in the list; nothing when it is every bot's. */
export function onlyFor(bots: string[] | null | undefined): string | undefined {
	if (!bots) return undefined;
	const names = (deviceState()?.bots ?? []).filter((b) => bots.includes(b.id)).map((b) => b.name);
	return names.length ? t("allowed.only", { bots: names.join(t("list.separator")) }) : t("allowed.nobody");
}
