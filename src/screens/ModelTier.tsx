// Settings → Models → a tier (runtime.md "The model catalog", DESIGN.md "Model tiers"): Default, then what
// the catalog offers the tier from one keyed provider at a time, searchable within it, the tier's model checked. A choice saves at
// once, as iOS Settings' list pickers do. The assistant owns the saved choice; the page only shows and sends it.

import { platform, signal, View } from "nsh";
import { t } from "nsh/i18n";
import { type AvailableModel, requestOf, SPACE, spaceView } from "../agent";
import { errorText } from "../errors";
import { Page } from "../components/Page";
import { push } from "../nav";
import { EmptyState, Group, haptics, Row, SearchField, Segmented, toastError } from "../ui";

export type TierName = "fast" | "smart" | "cheap" | "classifier";

export const TIERS: TierName[] = ["fast", "smart", "cheap", "classifier"];

export const PROVIDER_TITLES: Record<string, string> = { openai: "OpenAI", openrouter: "OpenRouter", deepseek: "DeepSeek" };

/** The tier page open in the Mac's Settings window, which has no page stack of its own. */
export const tierEditing = signal<TierName | null>(null);

export function openTier(tier: TierName) {
	if (platform.desktop) tierEditing.set(tier);
	else push({ name: "model-tier", tier });
}

const tokens = (n: number) => (n >= 1_000_000 ? `${+(n / 1_000_000).toFixed(1)}M` : `${Math.round(n / 1000)}K`);
/** A price per million tokens, with cents where it has any: "$3", "$1.10", "$0.075". */
const dollars = (n: number) => `$${Number.isInteger(n) ? n : n < 1 && +n.toFixed(2) !== +n.toFixed(3) ? n.toFixed(3) : n.toFixed(2)}`;

/** What sets a setup apart in its row: its maker on a gateway, its context, its price per million tokens in and out,
 * how much it thinks, and the OpenRouter providers it is limited to. */
export function modelDetail(m: Pick<AvailableModel, "vendor" | "contextWindow" | "cost" | "thinking" | "providers">): string {
	return [
		m.vendor,
		t("tier.context", { size: tokens(m.contextWindow) }),
		t("tier.price", { input: dollars(m.cost.input), output: dollars(m.cost.output) }),
		m.thinking === "off" ? null : t("tier.thinks", { level: m.thinking }),
		m.providers.length > 0 ? t("tier.via", { providers: m.providers.join(", ") }) : null,
	]
		.filter(Boolean)
		.join(" · ");
}

/** Every word of the query appears in the model's name, id or maker, or a provider it is limited to. */
export function matches(m: Pick<AvailableModel, "name" | "id" | "vendor"> & { providers?: string[] }, query: string): boolean {
	const haystack = `${m.name} ${m.id} ${m.vendor ?? ""} ${(m.providers ?? []).join(" ")}`.toLowerCase();
	return query.toLowerCase().split(/\s+/).filter(Boolean).every((word) => haystack.includes(word));
}

export function ModelTierPage(props: { tier: TierName; onBack?: () => void }) {
	const current = () => spaceView()?.tiers[props.tier] ?? null;
	const providers = () => (spaceView()?.keyed ?? []).filter((p) => p in PROVIDER_TITLES);
	const provider = signal(current()?.provider ?? providers()[0] ?? "");
	// The provider shown: the one picked, while it still has a key.
	const shownProvider = () => (providers().includes(provider()) ? provider() : (providers()[0] ?? ""));
	const query = signal("");
	const listed = () => (spaceView()?.models[props.tier] ?? []).filter((m) => m.provider === shownProvider());
	const shown = () => listed().filter((m) => matches(m, query()));
	// A saved model the catalog no longer lists still runs; it stays visible, checked, until something else is chosen.
	const unlisted = () => {
		const c = current();
		return c?.saved && c.provider === shownProvider() && !listed().some((m) => m.id === c.modelId) && matches({ name: c.name, id: c.modelId, vendor: null }, query()) ? c : null;
	};
	const isChosen = (m: { provider: string; id: string }) => current()?.saved === true && current()!.provider === m.provider && current()!.modelId === m.id;
	const choose = (ref: { provider: string; modelId: string } | null) => {
		haptics.selection();
		requestOf(SPACE, "preferences", { tiers: { [props.tier]: ref } }).catch((e) => toastError(t("tier.saveFailed"), errorText(e)));
	};
	const providerTitle = () => PROVIDER_TITLES[shownProvider()] ?? "";
	return (
		<Page title={t("tier.pageTitle", { tier: t(`tier.${props.tier}.title`) })} grouped onBack={props.onBack} testID="model-tier">
			<Group note={t("tier.pageNote", { detail: t(`tier.${props.tier}.detail`) })}>
				<Row first title={t("common.default")} detail={current()?.defaultName ?? undefined} checked={current()?.saved !== true} onPress={() => choose(null)} testID="tier-default" />
			</Group>
			<If when={providers().length > 0} else={<EmptyState icon="key-round" title={t("tier.noKey")} description={t("tier.noKeyDetail")} />}>
				<View class="gap-3">
					<If when={providers().length > 1}>
						<Segmented
							label={t("tier.provider")}
							value={shownProvider()}
							options={providers().map((p) => ({ value: p, label: PROVIDER_TITLES[p]! }))}
							onChange={(p) => {
								provider.set(p);
								query.set("");
							}}
						/>
					</If>
					<SearchField value={query()} onChange={query.set} placeholder={t("tier.search", { provider: providerTitle() })} label={t("tier.search", { provider: providerTitle() })} testID="model-search" />
				</View>
				<If when={shown().length > 0 || unlisted()} else={<EmptyState icon="search" title={t("tier.noMatch")} description={t(shownProvider() === "openrouter" ? "tier.tryNameOrMaker" : "tier.tryName")} />}>
					<Group title={providerTitle()}>
						<If when={unlisted()}>
							<Row first title={unlisted()!.name} detail={t("tier.unlisted")} checked testID="model-unlisted" />
						</If>
						<Each of={shown()} key={(m) => `${m.provider}/${m.id}`}>
							{(m, i) => <Row first={i() === 0 && !unlisted()} title={m().name} detail={modelDetail(m())} checked={isChosen(m())} onPress={() => choose({ provider: m().provider, modelId: m().id })} testID={`model-${m().id}`} />}
						</Each>
					</Group>
				</If>
			</If>
		</Page>
	);
}
