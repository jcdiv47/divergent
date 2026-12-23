// Settings → Directions and Memory (memory.md): the standing rules a bot follows, the facts it keeps and its skills. For
// the bot the window shows, or from a bot's page for that one (DESIGN.md "Managing bots").

import { resource, signal, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { confirmedFor, currentBot, currentHub, DEFAULT_BOT, deviceState, requestFor } from "../agent";
import { errorText } from "../errors";
import { Button, Field, Group, pointer, Row, Segmented, TextArea, toast, toastError } from "../ui";

type MemorySnapshot = { facts: { id: string; tag: string; until?: string; date: string; text: string }[]; directions: string; revision: string; skills: { name: string; description: string; body: string }[] };

const memoryVersion = signal(0);

/** What a bot follows and remembers, loaded again after each change. Nothing while another bot's is loading: one bot's
 * text must never show, or be saved, under another's name. */
export function knowledgeOf(botId: () => string) {
	const loaded = resource(
		() => ({ id: botId(), version: memoryVersion() }),
		async ({ id }) => ({ id, ...(await requestFor<MemorySnapshot>(id, "memory")) }),
	);
	return () => (loaded()?.id === botId() ? loaded() : undefined);
}

/** The bot a page is about: the one it was opened for, or the one the window shows (a paired Mac's bots are changed on
 * the Mac, so then this device's own). */
const subject = (props: { bot?: string }) => () => props.bot ?? (currentHub() ? DEFAULT_BOT : currentBot());
const nameOf = (id: string) => deviceState()?.bots.find((b) => b.id === id)?.name ?? "Jarvis";

export function Directions(props: { bot?: string }) {
	const botId = subject(props);
	const memory = knowledgeOf(botId);
	/** The draft, and whose it is. */
	const draft = signal<{ id: string; text: string } | null>(null);
	const text = () => (draft()?.id === botId() ? draft()!.text : null);
	const saving = signal(false);
	const value = () => text() ?? memory()?.directions ?? "";
	const save = async () => {
		const id = untracked(botId);
		saving.set(true);
		try {
			const sent = (await confirmedFor(id, "directions", { text: value() }, t("settings.directions.reason", { bot: nameOf(id) }))) !== undefined;
			if (sent) {
				toast({ title: t("settings.directions.saved") });
				draft.set(null);
				memoryVersion.update((v) => v + 1);
			}
		} finally {
			saving.set(false);
		}
	};
	return (
		<>
			<Group title={t("settings.category.directions")} note={t("settings.directions.note")}>
				<View class={pointer ? "p-3" : "p-4"}>
					<TextArea label={t("settings.category.directions")} variant="field" value={value()} onChange={(v) => draft.set({ id: botId(), text: v })} placeholder={t("settings.directions.placeholder")} testID="directions-text" />
				</View>
			</Group>
			<Button label={t("common.save")} variant="primary" loading={saving()} disabled={text() === null} onPress={() => void save()} class="self-start" />
		</>
	);
}

export function Memory(props: { bot?: string }) {
	const botId = subject(props);
	const memory = knowledgeOf(botId);
	const request = (type: string, body: Record<string, unknown>) => requestFor(untracked(botId), type, body);
	const newFact = signal("");
	const tag = signal<"pinned" | "aging" | "perishable">("aging");
	const skillName = signal("");
	const skillDescription = signal("");
	const skillBody = signal("");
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
	const saveSkill = async () => {
		try {
			await request("skill-save", { name: skillName().trim(), description: skillDescription(), body: skillBody() });
			skillName.set("");
			skillDescription.set("");
			skillBody.set("");
			memoryVersion.update((v) => v + 1);
			toast({ title: t("settings.skills.saved") });
		} catch (error) {
			toastError(t("settings.skills.failed"), errorText(error));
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
								detail={`${f().tag === "pinned" ? t("settings.facts.pinned") : f().tag === "perishable" ? t("settings.facts.until", { date: f().until ?? "" }) : t("settings.facts.standard")} · ${f().date}`}
								action={<Button label={t("settings.facts.forget")} size="sm" variant="ghost" onPress={() => void request("memory-edit", { op: "forget", id: f().id, revision: memory()?.revision }).then(() => memoryVersion.update((v) => v + 1))} />}
							/>
						)}
					</Each>
				</If>
			</Group>
			<Group title={t("settings.facts.add")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("settings.facts.label")} value={newFact()} onChange={newFact.set} placeholder={t("settings.facts.placeholder")} onSubmit={() => void add()} />
					<Segmented label={t("settings.facts.retention")} options={[{ value: "pinned", label: t("settings.facts.pinned") }, { value: "aging", label: t("settings.facts.standard") }, { value: "perishable", label: t("settings.facts.temporary") }]} value={tag()} onChange={(v) => tag.set(v as never)} />
					<Button label={t("settings.facts.add")} variant="primary" size="sm" onPress={() => void add()} class="self-start" />
				</View>
			</Group>
			<Group title={t("settings.skills.title", { bot: nameOf(botId()) })} note={t("settings.skills.note", { bot: nameOf(botId()) })}>
				<Each of={memory()?.skills ?? []} key={(s) => s.name}>
					{(s, i) => <Row first={i() === 0} title={s().name} detail={s().description} icon="book-open" />}
				</Each>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"} ${(memory()?.skills.length ?? 0) > 0 ? "border-t border-hairline" : ""}`}>
					<Field label={t("settings.skills.new")} value={skillName()} onChange={skillName.set} placeholder="ferry-check" autoCapitalize="none" />
					<Field label={t("settings.skills.when")} value={skillDescription()} onChange={skillDescription.set} placeholder={t("settings.skills.whenPlaceholder")} />
					<TextArea label={t("settings.skills.steps")} variant="field" value={skillBody()} onChange={skillBody.set} placeholder={t("settings.skills.stepsPlaceholder")} />
					<Button label={t("settings.skills.save")} variant="primary" size="sm" disabled={!skillName().trim()} onPress={() => void saveSkill()} class="self-start" />
				</View>
			</Group>
		</>
	);
}
