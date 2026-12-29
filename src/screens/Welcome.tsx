// The welcome screen (docs/DESIGN.md "Navigation and Settings"), before the device belongs to a space: the mark, one line
// saying what Divergent is, and the ways in. No key is asked for here.

import { Image, Scroll, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import mark from "../../assets/icons/orbits-color.svg";
import { canJoin, space, spaceLink } from "../agent";
import { FormSheet, Icon, type IconName, pointer, Pressable } from "../ui";

function Choice(props: { icon: IconName; title: string; detail: string; onPress: () => void; testID: string }) {
	return (
		<Pressable label={props.title} hint={props.detail} onPress={props.onPress} class={`flex-row items-center gap-3.5 rounded-(--radius-lg) ${pointer ? "bg-muted p-3.5" : "bg-card p-4"}`} testID={props.testID}>
			<Icon name={props.icon} size={pointer ? 20 : 24} tone="primary" />
			<View class="flex-1 gap-0.5">
				<Text class={`${pointer ? "text-[14px]" : "text-[17px]"} font-semibold text-foreground`}>{props.title}</Text>
				<Text class={`${pointer ? "text-[12px]" : "text-[14px]"} leading-snug text-muted-foreground`}>{props.detail}</Text>
			</View>
			<Icon name="chevron-right" size={14} tone="faint" />
		</Pressable>
	);
}

export function Welcome() {
	const server = signal(false);
	return (
		<Scroll class="flex-1 bg-background" contentClass="min-h-full items-center justify-center px-6 py-12">
			<View class={`w-full gap-8 ${pointer ? "max-w-[420px]" : "max-w-[460px]"}`} testID="welcome">
				<View class="items-center gap-3">
					<View class="size-20 items-center justify-center rounded-[24px]" style={{ borderCurve: "continuous", backgroundColor: "#17171A" }}>
						<Image src={mark} accessibilityElementsHidden style={{ width: 58, height: 58 }} />
					</View>
					<Text role="header" class={`${pointer ? "text-2xl" : "text-3xl"} font-semibold tracking-tight text-foreground`}>{t("welcome.title")}</Text>
					<Text class="text-center text-[15px] leading-snug text-muted-foreground">{t("welcome.intro")}</Text>
				</View>
				<If when={canJoin()} else={<Text class="text-center text-[15px] text-muted-foreground" testID="welcome-no-tunnel">{t("welcome.noTunnel")}</Text>}>
					<View class="gap-3">
						<Choice icon="smartphone" title={t("space.join.open")} detail={t("welcome.joinDetail")} onPress={() => spaceLink.set("")} testID="welcome-join" />
						<Choice icon="server" title={t("welcome.server.title")} detail={t("welcome.server.detail")} onPress={() => server.set(true)} testID="welcome-server" />
					</View>
				</If>
			</View>
			<FormSheet
				open={server()}
				onClose={() => server.set(false)}
				title={t("welcome.server.title")}
				description={t("welcome.server.about")}
				commitLabel={t("welcome.server.connect")}
				onCommit={() => {
					server.set(false);
					spaceLink.set("");
				}}
				testID="server-sheet"
				commitTestID="server-connect"
			>
				<View class="gap-3">
					<Each of={["install", "relay", "setup", "scan"] as const}>
						{(step, i) => (
							<View class="flex-row gap-3">
								<Text class="w-5 text-right text-[15px] tabular-nums text-muted-foreground">{`${i() + 1}.`}</Text>
								<Text class="flex-1 select-text text-[15px] leading-snug text-foreground">{t(`welcome.server.steps.${step()}`)}</Text>
							</View>
						)}
					</Each>
				</View>
			</FormSheet>
		</Scroll>
	);
}
