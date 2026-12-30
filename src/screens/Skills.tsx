// Settings → Skills (capabilities.md "Skills"): the procedures saved on this device, which every bot can follow.

import { resource, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { requestOf, SPACE } from "../agent";
import { errorText } from "../errors";
import { Button, toast } from "nsh-ui";
import { gliding, Group, pointer, Row, TextArea, TextField, toastError } from "../ui";

export type Skill = { name: string; description: string; body: string };

export function Skills() {
	const skills = resource(() => requestOf<Skill[]>(SPACE, "skills"));
	const name = signal("");
	const description = signal("");
	const steps = signal("");
	const saving = signal(false);
	const adding = signal(false);
	const save = async () => {
		saving.set(true);
		try {
			await requestOf(SPACE, "skill-save", { name: name().trim(), description: description(), body: steps() });
			name.set("");
			description.set("");
			steps.set("");
			skills.refetch();
			gliding(() => adding.set(false));
			toast(t("settings.skills.saved"));
		} catch (error) {
			toastError(t("settings.skills.failed"), errorText(error));
		} finally {
			saving.set(false);
		}
	};
	return (
		<Group note={t("settings.skills.note")}>
			<If when={(skills()?.length ?? 0) > 0} else={<Row first title={skills() ? t("settings.skills.empty") : "…"} />}>
				<Each of={skills() ?? []} key={(s) => s.name}>
					{(s, i) => <Row first={i() === 0} title={s().name} detail={s().description} icon="book-open" testID={`skill-${s().name}`} />}
				</Each>
			</If>
			<Row title={t("settings.skills.add")} icon="plus" iconTone="primary" onPress={() => gliding(() => adding.update((v) => !v))} testID="new-skill" />
			<If when={adding()}>
				<View class="gap-3 p-4">
					<TextField label={t("common.name")} value={name()} onChange={name.set} placeholder="ferry-check" autoCapitalize="none" testID="skill-name" />
					<TextField label={t("settings.skills.when")} value={description()} onChange={description.set} placeholder={t("settings.skills.whenPlaceholder")} testID="skill-when" />
					<TextArea label={t("settings.skills.steps")} value={steps()} onChange={steps.set} placeholder={t("settings.skills.stepsPlaceholder")} testID="skill-steps" />
					<Button size="sm" loading={saving()} disabled={!name().trim()} onPress={() => void save()} class="self-start" testID="skill-save">{t("settings.skills.save")}</Button>
				</View>
			</If>
		</Group>
	);
}
