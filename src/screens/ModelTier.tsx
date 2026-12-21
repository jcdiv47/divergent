// Settings → Profile and Models → a tier (runtime.md "The model catalog", DESIGN.md "Model tiers"): Default, then what
// the catalog offers the tier from one keyed provider at a time, searchable within it, the tier's model checked. A choice saves at
// once, as iOS Settings' list pickers do. The assistant owns the saved choice; the page only shows and sends it.

import { platform, signal, View } from "nsh";
import { type AvailableModel, DEFAULT_BOT, deviceState, requestFor } from "../agent";
import { Page } from "../components/Page";
import { push } from "../nav";
import { Empty, Group, haptics, Row, SearchField, Segmented, toastError } from "../ui";

export type TierName = "fast" | "smart" | "cheap" | "classifier";

export const TIER_INFO: { tier: TierName; title: string; detail: string }[] = [
	{ tier: "fast", title: "Fast", detail: "Jarvis itself, quick lookups, routines" },
	{ tier: "smart", title: "Smart", detail: "Research and bigger tasks" },
	{ tier: "cheap", title: "Cheap", detail: "Summaries and memory upkeep" },
	{ tier: "classifier", title: "Classifier", detail: "Yes-or-no checks" },
];

export const PROVIDER_TITLES: Record<string, string> = { openai: "OpenAI", openrouter: "OpenRouter", deepseek: "DeepSeek" };

/** The tier page open in the Mac's Settings window, which has no page stack of its own. */
export const tierEditing = signal<TierName | null>(null);

export function openTier(tier: TierName) {
	if (platform.desktop) tierEditing.set(tier);
	else push({ name: "model-tier", tier });
}

const tokens = (n: number) => (n >= 1_000_000 ? `${+(n / 1_000_000).toFixed(1)}M` : `${Math.round(n / 1000)}K`);
const dollars = (n: number) => `$${n < 1 ? +n.toFixed(3) : +n.toFixed(2)}`;

/** What sets a setup apart in its row: its maker on a gateway, its context, its price per million tokens in and out,
 * how much it thinks, and the OpenRouter providers it is limited to. */
export function modelDetail(m: Pick<AvailableModel, "vendor" | "contextWindow" | "cost" | "thinking" | "providers">): string {
	return [
		m.vendor,
		`${tokens(m.contextWindow)} context`,
		`${dollars(m.cost.input)} in · ${dollars(m.cost.output)} out per 1M`,
		m.thinking === "off" ? null : `thinks ${m.thinking}`,
		m.providers.length > 0 ? `via ${m.providers.join(", ")}` : null,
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
	const info = TIER_INFO.find((t) => t.tier === props.tier)!;
	const current = () => deviceState()?.tiers[props.tier] ?? null;
	const providers = () => (deviceState()?.keyed ?? []).filter((p) => p in PROVIDER_TITLES);
	const provider = signal(current()?.provider ?? providers()[0] ?? "");
	// The provider shown: the one picked, while it still has a key.
	const shownProvider = () => (providers().includes(provider()) ? provider() : (providers()[0] ?? ""));
	const query = signal("");
	const listed = () => (deviceState()?.models[props.tier] ?? []).filter((m) => m.provider === shownProvider());
	const shown = () => listed().filter((m) => matches(m, query()));
	// A saved model the catalog no longer lists still runs; it stays visible, checked, until something else is chosen.
	const unlisted = () => {
		const c = current();
		return c?.saved && c.provider === shownProvider() && !listed().some((m) => m.id === c.modelId) && matches({ name: c.name, id: c.modelId, vendor: null }, query()) ? c : null;
	};
	const isChosen = (m: { provider: string; id: string }) => current()?.saved === true && current()!.provider === m.provider && current()!.modelId === m.id;
	const choose = (ref: { provider: string; modelId: string } | null) => {
		haptics.selection();
		requestFor(DEFAULT_BOT, "preferences", { tiers: { [props.tier]: ref } }).catch((e) => toastError("Couldn't save the model", String(e?.message ?? e)));
	};
	const title = () => PROVIDER_TITLES[shownProvider()] ?? "";
	return (
		<Page title={`${info.title} Model`} grouped onBack={props.onBack} testID="model-tier">
			<Group note={`${info.detail}. Default follows the keys you have; a choice you save always wins.`}>
				<Row first title="Default" detail={current()?.defaultName ?? undefined} checked={current()?.saved !== true} onPress={() => choose(null)} testID="tier-default" />
			</Group>
			<If when={providers().length > 0} else={<Empty icon="key-round" title="No model key yet" description="Add a key in Running and Keys to choose a model." />}>
				<View class="gap-3">
					<If when={providers().length > 1}>
						<Segmented
							label="Provider"
							track="deep"
							value={shownProvider()}
							options={providers().map((p) => ({ value: p, label: PROVIDER_TITLES[p]! }))}
							onChange={(p) => {
								provider.set(p);
								query.set("");
							}}
						/>
					</If>
					<SearchField value={query()} onChange={query.set} placeholder={`Search ${title()} models`} label={`Search ${title()} models`} testID="model-search" />
				</View>
				<If when={shown().length > 0 || unlisted()} else={<Empty icon="search" title="No matching models" description={`Try a model's name${shownProvider() === "openrouter" ? " or maker" : ""}.`} />}>
					<Group title={title()}>
						<If when={unlisted()}>
							<Row first title={unlisted()!.name} detail="This tier no longer offers it; it keeps working while it stays chosen" checked testID="model-unlisted" />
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
