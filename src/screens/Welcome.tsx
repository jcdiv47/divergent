// Set Up Jarvis (docs/DESIGN.md "The welcome screen"): the mark, one line saying it runs on this device, the model
// provider, the key field, where the key stays, on the Mac the vault folder, then Start Jarvis and Open Settings, and
// below them Use a Setup Link.

import { Image, keyboardFrame, openUrl, Scroll, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import mark from "../../assets/icons/orbits-color.svg";
import { canJoin, canPair, currentDevice, deviceWording, keyStoreName, kitLink, pairLink, refreshKeys, request, spaceLink } from "../agent";
import { errorText } from "../errors";
import { Button, Icon, KeyField, type KeyFieldControl, pointer, Pressable, Segmented, toast } from "../ui";

type Provider = "openai" | "openrouter" | "deepseek";

/** `keys`: the provider's own page where a key is made. */
const PROVIDERS: { value: Provider; label: string; hint: string; keys: string }[] = [
	{ value: "openai", label: "OpenAI", hint: "sk-…", keys: "https://platform.openai.com/api-keys" },
	{ value: "openrouter", label: "OpenRouter", hint: "sk-or-…", keys: "https://openrouter.ai/keys" },
	{ value: "deepseek", label: "DeepSeek", hint: "sk-…", keys: "https://platform.deepseek.com/api_keys" },
];

export function Welcome(props: { onOpenSettings: () => void }) {
	const provider = signal<Provider>("deepseek");
	const chosen = () => PROVIDERS.find((p) => p.value === provider())!;
	let field: KeyFieldControl | undefined;
	const error = signal<string | null>(null);
	const saving = signal(false);
	const device = () => currentDevice();
	const start = async () => {
		if (saving()) return;
		if (!field?.filled()) {
			error.set(t("welcome.key.missing"));
			return;
		}
		saving.set(true);
		error.set(null);
		try {
			await request("setup", { provider: provider() });
			// The field saves the key itself, straight to the Keychain or Keystore; `onSaved` or `onFailed` follows.
			field.save();
		} catch (e) {
			error.set(errorText(e));
			saving.set(false);
		}
	};
	const vaultLabel = () => {
		const path = device()?.vaultDir ?? "";
		if (path.includes("/Library/Application Support/")) return t("welcome.vault.ownFolder");
		return path.includes("/Documents/") ? t("welcome.vault.documents", { path: path.split("/Documents/")[1] ?? "" }) : path;
	};
	return (
		<Scroll class="flex-1 bg-background" contentClass="min-h-full items-center justify-center px-6 py-12" contentStyle={{ paddingBottom: keyboardFrame().height + 48 }} keyboardShouldPersistTaps="handled">
			<View class={`w-full gap-6 ${pointer ? "max-w-[420px]" : "max-w-[460px]"}`} testID="welcome">
				<View class="items-center gap-3">
					<View class="size-20 items-center justify-center rounded-[24px]" style={{ borderCurve: "continuous", backgroundColor: "#17171A" }}>
						<Image src={mark} accessibilityElementsHidden style={{ width: 58, height: 58 }} />
					</View>
					<Text role="header" class={`${pointer ? "text-2xl" : "text-3xl"} font-semibold tracking-tight text-foreground`}>{t("welcome.title")}</Text>
					<Text class="text-center text-[15px] leading-snug text-muted-foreground">{t(`welcome.intro.${deviceWording()}`)}</Text>
				</View>
				<View class="gap-4">
					<View class="gap-1.5">
						<Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>{t("welcome.provider")}</Text>
						<Segmented label={t("welcome.provider")} options={PROVIDERS.map((p) => ({ value: p.value, label: p.label }))} value={provider()} onChange={(v) => provider.set(v)} />
					</View>
					<KeyField
						service={provider()}
						label={t("welcome.key.label", { provider: PROVIDERS.find((p) => p.value === provider())!.label })}
						placeholder={PROVIDERS.find((p) => p.value === provider())!.hint}
						error={error()}
						help={t(`welcome.key.help.${deviceWording()}`, { store: keyStoreName() })}
						returnKeyType="go"
						onFilledChange={() => error.set(null)}
						onSubmit={() => void start()}
						onSaved={() => {
							saving.set(false);
							refreshKeys();
						}}
						onFailed={(message) => {
							saving.set(false);
							error.set(message);
						}}
						control={(c) => (field = c)}
						testID="welcome-key"
					/>
					<Pressable role="link" label={t("welcome.key.get", { provider: chosen().label })} onPress={() => void openUrl(chosen().keys).catch(() => toast({ title: chosen().keys }))} class={`-mt-2 flex-row items-center gap-1 self-start cursor-pointer ${pointer ? "min-h-6" : "min-h-9"}`}>
						<Text class={`${pointer ? "text-xs" : "text-sm"} text-accent-foreground`}>{t("welcome.key.get", { provider: chosen().label })}</Text>
						<Icon name="arrow-up-right" size={12} tone="primary" />
					</Pressable>
					<If when={device()?.kind === "mac"}>
						<View class="flex-row items-center gap-3 rounded-(--radius) bg-muted px-3 py-2.5" style={{ borderCurve: "continuous" }}>
							<Icon name="folder" size={16} tone="muted" />
							<View class="flex-1">
								<Text class="text-[13px] text-foreground">{t("welcome.vault.title")}</Text>
								<Text class="text-xs text-muted-foreground">{vaultLabel()}</Text>
							</View>
						</View>
					</If>
				</View>
				<View class="gap-2">
					<Button label={t("welcome.start")} variant="primary" size="lg" loading={saving()} onPress={() => void start()} class="self-stretch" testID="start-jarvis" />
					<Button label={t("welcome.openSettings")} variant="ghost" size="lg" onPress={props.onOpenSettings} class="self-stretch" />
					<Button label={t("welcome.useSetupLink")} variant="ghost" size="sm" onPress={() => kitLink.set("")} class="self-center" testID="welcome-setup-link" />
					<If when={canJoin()}>
						<Button label={t("space.join.open")} variant="ghost" size="sm" onPress={() => spaceLink.set("")} class="self-center" testID="welcome-join" />
					</If>
					<If when={canPair()}>
						<Button label={t("welcome.connectToMac")} variant="ghost" size="sm" onPress={() => pairLink.set("")} class="self-center" testID="welcome-connect" />
					</If>
				</View>
			</View>
		</Scroll>
	);
}
