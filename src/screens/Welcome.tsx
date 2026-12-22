// Set Up Jarvis (docs/DESIGN.md "The welcome screen"): the mark, one line saying it runs on this device, the model
// provider, the key field, where the key stays, on the Mac the vault folder, then Start Jarvis and Open Settings, and
// below them Use a Setup Link.

import { keyboardFrame, Scroll, signal, Text, View } from "nsh";
import { currentDevice, kitLink, pairLink, refreshKeys, request } from "../agent";
import { Button, Icon, KeyField, type KeyFieldControl, pointer, Segmented } from "../ui";

type Provider = "openai" | "openrouter" | "deepseek";

const PROVIDERS: { value: Provider; label: string; hint: string }[] = [
	{ value: "openai", label: "OpenAI", hint: "sk-…" },
	{ value: "openrouter", label: "OpenRouter", hint: "sk-or-…" },
	{ value: "deepseek", label: "DeepSeek", hint: "sk-…" },
];

export function Welcome(props: { onOpenSettings: () => void }) {
	const provider = signal<Provider>("deepseek");
	let field: KeyFieldControl | undefined;
	const error = signal<string | null>(null);
	const saving = signal(false);
	const device = () => currentDevice();
	const where = () => (device()?.kind === "mac" ? "this Mac" : device()?.kind === "tablet" ? "this iPad" : "this iPhone");
	const start = async () => {
		if (saving()) return;
		if (!field?.filled()) {
			error.set("Paste your API key to start.");
			return;
		}
		saving.set(true);
		error.set(null);
		try {
			await request("setup", { provider: provider() });
			// The field saves the key itself, straight to the Keychain; `onSaved` or `onFailed` follows.
			field.save();
		} catch (e) {
			error.set(e instanceof Error ? e.message : String(e));
			saving.set(false);
		}
	};
	const vaultLabel = () => {
		const path = device()?.vaultDir ?? "";
		if (path.includes("/Library/Application Support/")) return "In Divergent's own folder. Settings → Vault shows it in the Finder.";
		return path.includes("/Documents/") ? `Documents → ${path.split("/Documents/")[1]}` : path;
	};
	return (
		<Scroll class="flex-1 bg-background" contentClass="min-h-full items-center justify-center px-6 py-12" contentStyle={{ paddingBottom: keyboardFrame().height + 48 }} keyboardShouldPersistTaps="handled">
			<View class={`w-full gap-6 ${pointer ? "max-w-[420px]" : "max-w-[460px]"}`} testID="welcome">
				<View class="items-center gap-3">
					<View class="size-20 items-center justify-center rounded-[24px] bg-primary" style={{ borderCurve: "continuous" }}>
						<Icon name="sparkles" size={40} tone="onSolid" />
					</View>
					<Text role="header" class={`${pointer ? "text-2xl" : "text-3xl"} font-semibold tracking-tight text-foreground`}>Set Up Jarvis</Text>
					<Text class="text-center text-[15px] leading-snug text-muted-foreground">{`Jarvis runs here, on ${where()}. Choose a model provider and paste its key.`}</Text>
				</View>
				<View class="gap-4">
					<View class="gap-1.5">
						<Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>Model provider</Text>
						<Segmented label="Model provider" options={PROVIDERS.map((p) => ({ value: p.value, label: p.label }))} value={provider()} onChange={(v) => provider.set(v)} />
					</View>
					<KeyField
						service={provider()}
						label={`${PROVIDERS.find((p) => p.value === provider())!.label} API key`}
						placeholder={PROVIDERS.find((p) => p.value === provider())!.hint}
						error={error()}
						help={`The key goes straight to ${where()}'s Keychain and never leaves it.`}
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
					<If when={device()?.kind === "mac"}>
						<View class="flex-row items-center gap-3 rounded-(--radius) bg-muted px-3 py-2.5" style={{ borderCurve: "continuous" }}>
							<Icon name="folder" size={16} tone="muted" />
							<View class="flex-1">
								<Text class="text-[13px] text-foreground">Vault</Text>
								<Text class="text-xs text-muted-foreground">{vaultLabel()}</Text>
							</View>
						</View>
					</If>
				</View>
				<View class="gap-2">
					<Button label="Start Jarvis" variant="primary" size="lg" loading={saving()} onPress={() => void start()} class="self-stretch" testID="start-jarvis" />
					<Button label="Open Settings" variant="ghost" size="lg" onPress={props.onOpenSettings} class="self-stretch" />
					<Button label="Use a Setup Link" variant="ghost" size="sm" onPress={() => kitLink.set("")} class="self-center" testID="welcome-setup-link" />
					<If when={device()?.kind !== "mac"}>
						<Button label="Connect to a Mac" variant="ghost" size="sm" onPress={() => pairLink.set("")} class="self-center" testID="welcome-connect" />
					</If>
				</View>
			</View>
		</Scroll>
	);
}
