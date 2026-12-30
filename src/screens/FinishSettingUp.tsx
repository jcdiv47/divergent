// Finish Setting Up (docs/DESIGN.md "Navigation and Settings"): what a new space still needs, on top of Settings until all of it is done.

import { signal, Storage, untracked } from "nsh";
import { t } from "nsh/i18n";
import { keyState, spaceStatus, spaceView } from "../agent";
import type { SettingsPage } from "../nav";
import { notificationAccess, turnOnNotifications } from "../notifications";
import { Button } from "nsh-ui";
import { Group, type IconName, Row } from "../ui";
import { sheetWindow, showCode } from "./Space";

/** Whether What Bots Can Do was opened here once; null until it is read. */
const chosen = signal<boolean | null>(null);
void Storage.getItem("tools-chosen").then((kept) => chosen.set(kept === "yes"), () => chosen.set(false));

/** What bots can do was looked at: that step is done. */
export function toolsSeen() {
	if (untracked(chosen) === true) return;
	chosen.set(true);
	void Storage.setItem("tools-chosen", "yes");
}

type Step = { id: "code" | "ai" | "tools" | "notifications"; done: boolean; icon: IconName; title: string; button: string; go: () => void };

export function FinishSettingUp(props: { open: (page: SettingsPage) => void }) {
	const window = sheetWindow();
	const steps = (): Step[] => {
		// Nothing is said before all of it is known, or a finished step would show for a moment.
		if (!spaceStatus().member || spaceView() === null || chosen() === null || notificationAccess() === null) return [];
		const all: Step[] = [
			{ id: "code", icon: "key-round", done: !spaceStatus().unsaved, title: t("space.save.title"), button: t("settings.finish.save"), go: () => void showCode(window) },
			{ id: "ai", icon: "sparkles", done: ["deepseek", "openrouter", "openai"].some((service) => keyState()[service]), title: t("settings.finish.ai"), button: t("settings.finish.connect"), go: () => props.open("ai") },
			{ id: "tools", icon: "wrench", done: chosen() === true, title: t("settings.finish.tools"), button: t("settings.finish.choose"), go: () => props.open("tools") },
			{ id: "notifications", icon: "bell", done: notificationAccess() !== "default", title: t("settings.finish.notifications"), button: t("settings.notifications.turnOn"), go: () => void turnOnNotifications() },
		];
		return all.some((step) => !step.done) ? all : [];
	};
	const next = () => steps().find((step) => !step.done)?.id;
	return (
		<If when={steps().length > 0}>
			<Group title={t("settings.finish.title")} testID="finish-setting-up">
				<Each of={steps()} key={(step) => step.id}>
					{(step, i) => (
						<Row
							first={i() === 0}
							title={step().title}
							icon={step().done ? "circle-check" : step().icon}
							iconTone={step().done ? "success" : "muted"}
							chevron={!step().done && step().id !== next()}
							onPress={step().done || step().id === next() ? undefined : step().go}
							action={<If when={step().id === next()}><Button size="sm" onPress={() => step().go()} testID={`finish-${step().id}-go`}>{step().button}</Button></If>}
							testID={`finish-${step().id}`}
						/>
					)}
				</Each>
			</Group>
		</If>
	);
}
