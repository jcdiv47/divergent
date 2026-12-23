// Settings → Skills (capabilities.md "Skills"): the procedures saved on this device, which every bot can follow.

import { resource, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { DEVICE, requestFor } from "../agent";
import { errorText } from "../errors";
import { Button, Field, Group, pointer, Row, TextArea, toast, toastError } from "../ui";

export type Skill = { name: string; description: string; body: string };

export function Skills() {
	const skills = resource(() => requestFor<Skill[]>(DEVICE, "skills"));
	const name = signal("");
	const description = signal("");
	const steps = signal("");
	const saving = signal(false);
	const save = async () => {
		saving.set(true);
		try {
			await requestFor(DEVICE, "skill-save", { name: name().trim(), description: description(), body: steps() });
			name.set("");
			description.set("");
			steps.set("");
			skills.refetch();
			toast({ title: t("settings.skills.saved") });
		} catch (error) {
			toastError(t("settings.skills.failed"), errorText(error));
		} finally {
			saving.set(false);
		}
	};
	return (
		<>
			<Group note={t("settings.skills.note")}>
				<If when={(skills()?.length ?? 0) > 0} else={<Row first title={skills() ? t("settings.skills.empty") : "…"} />}>
					<Each of={skills() ?? []} key={(s) => s.name}>
						{(s, i) => <Row first={i() === 0} title={s().name} detail={s().description} icon="book-open" testID={`skill-${s().name}`} />}
					</Each>
				</If>
			</Group>
			<Group title={t("settings.skills.new")}>
				<View class={`gap-3 ${pointer ? "p-3" : "p-4"}`}>
					<Field label={t("common.name")} value={name()} onChange={name.set} placeholder="ferry-check" autoCapitalize="none" testID="skill-name" />
					<Field label={t("settings.skills.when")} value={description()} onChange={description.set} placeholder={t("settings.skills.whenPlaceholder")} testID="skill-when" />
					<TextArea label={t("settings.skills.steps")} variant="field" value={steps()} onChange={steps.set} placeholder={t("settings.skills.stepsPlaceholder")} testID="skill-steps" />
					<Button label={t("settings.skills.save")} variant="primary" size="sm" loading={saving()} disabled={!name().trim()} onPress={() => void save()} class="self-start" testID="skill-save" />
				</View>
			</Group>
		</>
	);
}
