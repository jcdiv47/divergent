// Settings → AI Service (docs/DESIGN.md "AI Service"): the model providers with what each is good for, and a page for each:
// three steps to connect it, or once its key is saved, Replace and Remove. The key goes from the native field to the space
// (docs/architecture/trust.md "Secrets"); this only hears how that went.

import { AlertDialog } from "nsh/base";
import { openUrl, platform, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { awayTitle, keyState, space, spaceAway, spaceThere } from "../agent";
import { Page } from "../components/Page";
import { errorText } from "../errors";
import { push } from "../nav";
import { Button, toast } from "nsh-ui";
import { Group, Icon, KeyField, type KeyFieldControl, pointer, Row, toastError, transition } from "../ui";

export type Service = "deepseek" | "openrouter" | "openai";

/** `site`: where an account is made; `keys`: the provider's own page for keys. */
const SERVICES: { id: Service; name: string; site: string; keys: string; hint: string }[] = [
	{ id: "deepseek", name: "DeepSeek", site: "https://platform.deepseek.com", keys: "https://platform.deepseek.com/api_keys", hint: "sk-…" },
	{ id: "openrouter", name: "OpenRouter", site: "https://openrouter.ai", keys: "https://openrouter.ai/keys", hint: "sk-or-…" },
	{ id: "openai", name: "OpenAI", site: "https://platform.openai.com", keys: "https://platform.openai.com/api-keys", hint: "sk-…" },
];
const RECOMMENDED: Service = "deepseek";

/** The service's page open in the Mac's Settings window, which has no page stack of its own. */
export const serviceOpen = signal<Service | null>(null);

function openService(id: Service) {
	if (platform.desktop) serviceOpen.set(id);
	else push({ name: "ai-service", service: id });
}

const connected = (id: Service) => keyState()[id] === true;

/** One line on top while the space can't take a change. */
function Waiting() {
	return (
		<If when={spaceAway()}>
			<Text class={`${pointer ? "px-1 text-xs" : "px-4 text-[13px]"} text-warning-ink`} testID="ai-away">{awayTitle()}</Text>
		</If>
	);
}

function Services(props: { title: string; note?: string; services: typeof SERVICES }) {
	return (
		<Group title={props.title} note={props.note}>
			<Each of={props.services} key={(s) => s.id}>
				{(s, i) => (
					<Row
						first={i() === 0}
						title={s().name}
						detail={t(`ai.good.${s().id}`)}
						icon={connected(s().id) ? "circle-check" : "key-round"}
						iconTone={connected(s().id) ? "success" : "muted"}
						value={!connected(s().id) && s().id === RECOMMENDED ? t("ai.recommended") : undefined}
						chevron
						onPress={() => openService(s().id)}
						testID={`ai-${s().id}`}
					/>
				)}
			</Each>
		</Group>
	);
}

/** The category's content. */
export function AiServices() {
	const have = () => SERVICES.filter((s) => connected(s.id));
	const others = () => SERVICES.filter((s) => !connected(s.id));
	return (
		<>
			<Waiting />
			<If when={have().length > 0} else={<Text class={`${pointer ? "px-1 text-[13px]" : "px-4 text-[15px]"} leading-snug text-muted-foreground`}>{t("ai.intro")}</Text>}>
				<Services title={t("ai.connected")} services={have()} />
			</If>
			<If when={others().length > 0}>
				<Services title={have().length > 0 ? t("ai.another") : t("ai.choose")} note={t("ai.subscription")} services={others()} />
			</If>
		</>
	);
}

const crossfade = "transition-opacity duration-180 ease-settle motion-reduce:transition-none";

/** One of the three steps: its number, or a check once it is done, what to do, and its control. */
function Step(props: { number: number; done: boolean; title: string; detail?: string; children: import("nsh").JSX.Element }) {
	return (
		<View class={`flex-row gap-3 px-4 ${pointer ? "py-3" : "py-4"} ${props.number > 1 ? "border-t border-border" : ""}`}>
			<View class={`items-center justify-center rounded-full ${pointer ? "size-5" : "size-7"} ${transition.wash} ${props.done ? "bg-success/15" : "bg-fill"}`} accessibilityElementsHidden>
				<View class={`absolute ${crossfade} ${props.done ? "opacity-0" : "opacity-100"}`}>
					<Text maxFontSizeMultiplier={1} class={`font-semibold text-muted-foreground ${pointer ? "text-[11px]" : "text-[14px]"}`}>{String(props.number)}</Text>
				</View>
				<View class={`absolute ${crossfade} ${props.done ? "opacity-100" : "opacity-0"}`}>
					<Icon name="check" size={pointer ? 12 : 15} tone="success" />
				</View>
			</View>
			<View class="min-w-0 flex-1 gap-2">
				<Text class={`${pointer ? "text-sm" : "text-base"} font-medium text-foreground`}>{props.title}</Text>
				<If when={props.detail}>
					<Text class={`${pointer ? "text-xs" : "text-[13px]"} leading-snug text-muted-foreground`}>{props.detail}</Text>
				</If>
				{props.children}
			</View>
		</View>
	);
}

export function AiServicePage(props: { service: Service; onBack?: () => void }) {
	const service = () => SERVICES.find((s) => s.id === props.service)!;
	const name = () => service().name;
	const replacing = signal(false);
	const visited = signal({ site: false, keys: false });
	const filled = signal(false);
	const busy = signal(false);
	const removing = signal(false);
	const error = signal<string | null>(null);
	let field: KeyFieldControl | undefined;
	const visit = async (what: "site" | "keys") => {
		const url = service()[what];
		const { opened } = await openUrl(url).catch(() => ({ opened: false }));
		if (opened) visited.update((v) => ({ ...v, [what]: true }));
		else toastError(t("ai.openFailed"), url);
	};
	const save = () => {
		if (busy() || !spaceThere()) return;
		if (!field?.filled()) {
			error.set(t("host.key.missing"));
			return;
		}
		busy.set(true);
		error.set(null);
		// The field sends the key itself; `onSaved` or `onFailed` follows.
		field.save();
	};
	const remove = async () => {
		const { action } = await AlertDialog.show({
			title: t("ai.removeTitle", { service: name() }),
			description: t("ai.removeDetail", { service: name() }),
			actions: [
				{ id: "cancel", label: t("common.cancel"), role: "cancel" },
				{ id: "remove", label: t("common.remove"), role: "destructive" },
			],
		});
		if (action !== "remove") return;
		removing.set(true);
		try {
			if (await space.removeKey(props.service)) toast(t("ai.removed", { service: name() }));
		} catch (e) {
			toastError(t("ai.removeFailed"), errorText(e));
		} finally {
			removing.set(false);
		}
	};
	return (
		<Page title={name()} grouped onBack={props.onBack} testID="ai-service">
			<Waiting />
			<If when={!connected(props.service) || replacing()} else={
				<Group note={t("ai.keptNote")}>
					<Row first title={t("ai.isConnected")} detail={t(`ai.good.${props.service}`)} icon="circle-check" iconTone="success" testID="ai-connected" />
					<If when={spaceThere()}>
						<Row title={t("ai.replace")} icon="refresh-cw" chevron onPress={() => replacing.set(true)} testID="ai-replace" />
						<Row title={t("ai.remove")} icon="trash-2" destructive busy={removing()} onPress={() => void remove()} testID="ai-remove" />
					</If>
				</Group>
			}>
				<Group title={t("ai.connect", { service: name() })} note={t("ai.whatsAKey", { service: name() })}>
					<Step number={1} done={visited().site} title={t("ai.account", { service: name() })} detail={t("ai.accountDetail")}>
						<Button variant="secondary" size="sm" class="self-start" onPress={() => void visit("site")} testID="ai-open-website"><Icon name="arrow-up-right" size={14} />{t("ai.openWebsite")}</Button>
					</Step>
					<Step number={2} done={visited().keys} title={t("ai.copy")} detail={t("ai.copyDetail")}>
						<Button variant="secondary" size="sm" class="self-start" onPress={() => void visit("keys")} testID="ai-open-keys"><Icon name="arrow-up-right" size={14} />{t("ai.openKeys")}</Button>
					</Step>
					<Step number={3} done={filled() && !error()} title={t("ai.paste")}>
						<KeyField
							service={props.service}
							label={t("ai.label", { service: name() })}
							placeholder={service().hint}
							error={error()}
							returnKeyType="go"
							onFilledChange={(on) => {
								filled.set(on);
								error.set(null);
							}}
							onSubmit={save}
							onSaved={() => {
								busy.set(false);
								replacing.set(false);
								toast(t("ai.saved", { service: name() }));
							}}
							onFailed={(message) => {
								busy.set(false);
								error.set(message);
							}}
							control={(c) => (field = c)}
							testID={`key-${props.service}`}
						/>
						<Button loading={busy()} disabled={!spaceThere() || !filled()} onPress={save} class="self-start" testID="ai-check">{t("ai.check")}</Button>
					</Step>
				</Group>
				<If when={replacing()}>
					<Button variant="ghost" class="self-start" disabled={busy()} onPress={() => replacing.set(false)} testID="ai-keep">{t("ai.keep")}</Button>
				</If>
			</If>
		</Page>
	);
}
