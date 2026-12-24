// A bot's Memory (memory.md): the facts it keeps, opened from its page (DESIGN.md "Managing bots").

import { computed, resource, signal, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { deviceState, requestFor } from "../agent";
import { errorText } from "../errors";
import { shortDate } from "../format";
import { Button, confirm, Field, Group, pointer, Row, Segmented, toastError } from "../ui";

type MemorySnapshot = { facts: { id: string; tag: string; until?: string; date: string; text: string }[]; revision: string };

const memoryVersion = signal(0);

/** A Persona typed and not saved, in memory only. Its page goes when another bot is shown or a place opens, and
 * the text stays with the bot it is for. */
const unsaved = signal<Record<string, string>>({});
export function personaDraft(botId: () => string) {
	return {
		text: () => unsaved()[botId()] ?? null,
		set: (text: string) => unsaved.update((all) => ({ ...all, [untracked(botId)]: text })),
		drop: (id = untracked(botId)) => unsaved.update(({ [id]: _, ...rest }) => rest),
	};
}

/** What a bot remembers, loaded again after each change made here and whenever its Thread moves, for it may have
 * remembered something. Nothing while another bot's is loading: one bot's
 * text must never show, or be saved, under another's name. */
export function knowledgeOf(botId: () => string) {
	const moved = computed(() => deviceState()?.bots.find((b) => b.id === botId())?.at);
	const loaded = resource(
		() => ({ id: botId(), version: memoryVersion(), moved: moved() }),
		async ({ id }) => ({ id, ...(await requestFor<MemorySnapshot>(id, "memory")) }),
	);
	return () => (loaded()?.id === botId() ? loaded() : undefined);
}

const nameOf = (id: string) => deviceState()?.bots.find((b) => b.id === id)?.name ?? "";

export function Memory(props: { bot: string }) {
	const botId = () => props.bot;
	const memory = knowledgeOf(botId);
	const request = (type: string, body: Record<string, unknown>) => requestFor(untracked(botId), type, body);
	const newFact = signal("");
	const tag = signal<"pinned" | "aging" | "perishable">("aging");
	const add = async () => {
		if (!newFact().trim()) return;
		try {
			await request("memory-edit", { op: "add", text: newFact(), tag: tag(), revision: memory()?.revision, until: tag() === "perishable" ? new Date(Date.now() + 7 * 86_400_000).toISOString().slice(0, 10) : undefined });
			newFact.set("");
			memoryVersion.update((v) => v + 1);
		} catch (error) {
			toastError(t("settings.facts.failed"), errorText(error));
		}
	};
	const forget = async (fact: { id: string; text: string }) => {
		if (!(await confirm({ title: t("settings.facts.forgetTitle"), description: t("settings.facts.forgetDetail", { fact: fact.text }), action: t("settings.facts.forget"), destructive: true }))) return;
		try {
			await request("memory-edit", { op: "forget", id: fact.id, revision: memory()?.revision });
			memoryVersion.update((v) => v + 1);
		} catch (error) {
			toastError(t("settings.facts.failed"), errorText(error));
		}
	};
	return (
		<>
			<Group title={t("settings.facts.title", { bot: nameOf(botId()) })} note={t("settings.facts.note", { bot: nameOf(botId()) })}>
				<If when={(memory()?.facts.length ?? 0) > 0} else={<Row first title={t("settings.facts.empty")} detail={t("settings.facts.emptyDetail", { bot: nameOf(botId()) })} />}>
					<Each of={memory()?.facts ?? []} key={(f) => f.id}>
						{(f, i) => (
							<Row
								first={i() === 0}
								title={f().text}
								detail={`${f().tag === "pinned" ? t("settings.facts.pinned") : f().tag === "perishable" ? t("settings.facts.until", { date: f().until ? shortDate(f().until!) : "" }) : t("settings.facts.standard")} · ${t("settings.facts.added", { date: shortDate(f().date) })}`}
								action={<Button label={t("settings.facts.forget")} size="sm" variant="ghost" onPress={() => void forget(f())} />}
							/>
						)}
					</Each>
				</If>
			</Group>
			<Group title={t("settings.facts.add")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("settings.facts.label")} value={newFact()} onChange={newFact.set} placeholder={t("settings.facts.placeholder")} onSubmit={() => void add()} />
					<Segmented label={t("settings.facts.retention")} options={[{ value: "pinned", label: t("settings.facts.pinned") }, { value: "aging", label: t("settings.facts.standard") }, { value: "perishable", label: t("settings.facts.temporary") }]} value={tag()} onChange={(v) => tag.set(v as never)} />
					<Button label={t("settings.facts.add")} variant="primary" size="sm" disabled={!newFact().trim()} onPress={() => void add()} class="self-start" />
				</View>
			</Group>
		</>
	);
}
