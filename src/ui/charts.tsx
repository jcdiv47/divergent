// Charts over NSH's `Plot` (docs/DESIGN.md "The `ui` layer"): series take the theme's `chart-1` … `chart-5`, five steps
// of one hue, so that neighbors stand apart: the middle one first, then the darkest and the lightest. Never by meaning, and
// every chart reads its numbers to screen readers.

import { type JSX, reduceMotion, signal, Text, View } from "nsh";
import { Arc, Area, Bar, Grid, Line, Pie, Plot } from "nsh/base/plot";
import { t } from "nsh/i18n";
import type { Tone } from "./grouped";
import { duration } from "./motion";

export type ChartValue = number | boolean | null;
export type ChartSeries = { label?: string; values: ChartValue[] };
export type ChartKind = "line" | "area" | "bar" | "dots" | "heatmap" | "pie";

const strokes = ["stroke-chart-3", "stroke-chart-5", "stroke-chart-1", "stroke-chart-4"];
const washes = ["fill-chart-3/15", "fill-chart-5/15", "fill-chart-1/15", "fill-chart-4/15"];
const fills = ["fill-chart-3", "fill-chart-5", "fill-chart-1", "fill-chart-4"];
const slices = ["fill-chart-3", "fill-chart-5", "fill-chart-1", "fill-chart-4", "fill-chart-2"];
const swatches = ["bg-chart-3", "bg-chart-5", "bg-chart-1", "bg-chart-4", "bg-chart-2"];
const OTHER = { fill: "fill-muted-foreground", swatch: "bg-muted-foreground" };

const toneStroke: Record<Tone, string> = { primary: "stroke-chart-3", success: "stroke-success", warning: "stroke-warning", destructive: "stroke-destructive" };
const toneWash: Record<Tone, string> = { primary: "fill-chart-3/15", success: "fill-success/15", warning: "fill-warning/15", destructive: "fill-destructive/15" };
const toneFill: Record<Tone, string> = { primary: "fill-primary", success: "fill-success", warning: "fill-warning", destructive: "fill-destructive" };

const motion = () => (reduceMotion() ? null : { update: { duration: duration.base } });
const num = (v: ChartValue | undefined) => (typeof v === "boolean" ? (v ? 1 : 0) : v === null || v === undefined || !Number.isFinite(Number(v)) ? null : Number(v));
/** A number as a chart writes it: at most two decimals, none it doesn't need. */
const written = (v: number) => String(Math.round(v * 100) / 100);

/** A colored key and its words, in the text colors. */
function Legend(props: { items: { label: string; value: string; swatch: string }[]; column?: boolean }) {
	return (
		<View class={props.column ? "min-w-0 flex-1 gap-1.5" : "flex-row flex-wrap gap-x-4 gap-y-1"}>
			<Each of={props.items}>
				{(item) => (
					<View class="flex-row items-center gap-1.5">
						<View class={`size-2 rounded-full ${item().swatch}`} />
						<Text class={`text-xs text-muted-foreground ${props.column ? "flex-1 truncate" : ""}`}>{item().label}</Text>
						<Text class="text-xs font-medium tabular-nums text-foreground">{item().value}</Text>
					</View>
				)}
			</Each>
		</View>
	);
}

/** Small round marks, one a day: done or not. */
function Dots(props: { values: ChartValue[]; label: string }) {
	return (
		<View class="shrink-0 flex-row items-center gap-1" accessibilityLabel={props.label}>
			<Each of={props.values}>{(v) => <View class={`size-2.5 rounded-full ${num(v()) ? "bg-success" : "bg-fill"}`} />}</Each>
		</View>
	);
}

/** A square a day, deeper the larger its value. */
function Heatmap(props: { values: ChartValue[]; label: string }) {
	const most = () => Math.max(1e-9, ...props.values.map((v) => num(v) ?? 0));
	return (
		<View class="flex-row flex-wrap gap-1" accessibilityLabel={props.label}>
			<Each of={props.values}>
				{(v) => {
					const share = () => (num(v()) ?? 0) / most();
					return (
						<View class="size-4 overflow-hidden rounded-[4px] bg-fill">
							<View class="size-full bg-chart-3" style={{ opacity: share() <= 0 ? 0 : 0.25 + share() * 0.75 }} />
						</View>
					);
				}}
			</Each>
		</View>
	);
}

/** Shares of a whole: a donut of at most five slices, the rest one Other, and a legend with each value and share. */
function Donut(props: { values: ChartValue[]; labels: string[]; label: string }) {
	const rows = () => {
		const all = props.values.map((v, i) => ({ value: num(v) ?? 0, label: props.labels[i] ?? String(i + 1), fill: slices[i] ?? OTHER.fill, swatch: swatches[i] ?? OTHER.swatch })).filter((r) => r.value > 0);
		if (all.length <= 5) return all;
		return [...all.slice(0, 4), { value: all.slice(4).reduce((sum, r) => sum + r.value, 0), label: t("chart.other"), ...OTHER }];
	};
	const total = () => rows().reduce((sum, r) => sum + r.value, 0) || 1;
	return (
		<View class="flex-row items-center gap-4">
			<Plot data={rows()} y="value" interactive={false} accessibilityLabel={props.label} class="size-28 shrink-0">
				<Pie innerRadius="62%" padAngle={0.03} cornerRadius={2} sliceClass={(row: { fill: string }) => row.fill} />
			</Plot>
			<Legend column items={rows().map((r) => ({ label: r.label, value: `${written(r.value)} · ${Math.round((r.value / total()) * 100)}%`, swatch: r.swatch }))} />
		</View>
	);
}

/** Values over time, or beside each other. Lines and areas take the range of their values, so a small change shows, and
 * go straight from one to the next: a smooth line dips below values that never did. Bars start at zero. Up to four series share one axis, named with their latest value. */
export function Chart(props: { kind: ChartKind; series: ChartSeries[]; labels?: string[]; label?: string; tone?: Tone; /** `fill`: small, at the foot of the room it is given and up to 128pt tall in it. */ size?: "sm" | "md" | "fill" }) {
	const small = () => props.size === "sm" || props.size === "fill";
	const series = () => props.series.slice(0, 4);
	const first = () => series()[0]?.values ?? [];
	const numbers = () => series().flatMap((s) => s.values.map(num)).filter((v): v is number => v !== null);
	const latest = (s: ChartSeries) => s.values.map(num).findLast((v) => v !== null) ?? 0;
	const spoken = () => {
		const all = numbers();
		const name = props.label ?? t("chart.label", { count: first().length });
		return all.length === 0 ? name : t("chart.spoken", { name, low: written(Math.min(...all)), high: written(Math.max(...all)), latest: series().map((s) => (s.label ? `${s.label} ${written(latest(s))}` : written(latest(s)))).join(", ") });
	};
	const rows = () => first().map((_, i) => Object.fromEntries(series().map((s, n) => [`s${n}`, num(s.values[i])])) as Record<string, number>);
	const domain = (): [number, number] => {
		const all = numbers();
		if (all.length === 0) return [0, 1];
		const low = Math.min(...all);
		const high = Math.max(...all);
		if (props.kind === "bar") return [Math.min(0, low), high <= 0 ? 0 : high];
		const room = (high - low || Math.abs(high) || 1) * 0.12;
		return [low - room, high + room];
	};
	const hovered = signal<number | null>(null);
	const height = () => (props.size === "fill" ? "min-h-14 max-h-32 flex-1" : props.size === "sm" ? "h-10" : "h-28");
	const plot = (): JSX.Element => (
		<View class={`gap-2 ${props.size === "fill" ? "flex-1 justify-end" : ""}`}>
			{/* Over the plot, so that of two charts under each other each has its own name. */}
			<If when={!small() && (props.label || (series().length === 1 && hovered() !== null))}>
				<View class="flex-row items-center justify-between gap-4">
					<Text class="min-w-0 shrink text-xs text-muted-foreground">{props.label ?? ""}</Text>
					<If when={series().length === 1 && hovered() !== null}>
						<Text class="text-xs font-medium tabular-nums text-foreground">{written(num(first()[hovered() ?? 0]) ?? 0)}</Text>
					</If>
				</View>
			</If>
			<Plot
				data={rows()}
				xScale={props.kind === "bar" ? { type: "band", paddingInner: 0.25, groupPadding: 0.1 } : { type: "point" }}
				yScale={{ type: "linear", domain: domain() }}
				motion={motion()}
				interactive={!small()}
				accessibilityLabel={spoken()}
				onHoverChange={({ index }) => hovered.set(index)}
				crossLineClass="w-px h-full bg-border"
				dotClass="size-2 rounded-full bg-chart-3"
				class={height()}
			>
				<If when={!small()}>
					<Grid y={[domain()[0], (domain()[0] + domain()[1]) / 2, domain()[1]]} class="stroke-border" />
				</If>
				<Each of={series().map((_, n) => n)}>
					{(n) =>
						props.kind === "bar" ? (
							<Bar value={`s${n()}`} class={props.tone && series().length === 1 ? toneFill[props.tone] : fills[n()]} cornerRadii={{ topLeft: 3, topRight: 3 }} inactiveOpacity={0.5} />
						) : (
							<>
								<If when={props.kind === "area" || series().length === 1}>
									<Area y1={`s${n()}`} y0={domain()[0]} curve="linear" class={props.tone && series().length === 1 ? toneWash[props.tone] : washes[n()]} hoverDotClass="hidden" />
								</If>
								<Line y={`s${n()}`} curve="linear" class={`${props.tone && series().length === 1 ? toneStroke[props.tone] : strokes[n()]} stroke-2`} />
							</>
						)
					}
				</Each>
			</Plot>
			<If when={!small() && series().length > 1}>
				<Legend items={series().map((s, n) => ({ label: s.label ?? String(n + 1), value: written(num(s.values[hovered() ?? -1]) ?? latest(s)), swatch: swatches[n]! }))} />
			</If>
		</View>
	);
	return (
		<If when={first().length > 0} else={<Text class="text-xs text-muted-foreground">{t("artifact.nothing")}</Text>}>
			{(() => {
				if (props.kind === "dots") return <Dots values={first()} label={props.label ?? t("chart.recentDays")} />;
				if (props.kind === "heatmap") return <Heatmap values={first()} label={spoken()} />;
				if (props.kind === "pie") return <Donut values={first()} labels={props.labels ?? []} label={spoken()} />;
				return plot();
			})()}
		</If>
	);
}

/** Progress as a ring with its percentage inside, or a gauge (half a ring). */
export function Ring(props: { value: number; half?: boolean; tone?: Tone; label?: string }) {
	const share = () => Math.max(0, Math.min(1, props.value));
	const from = () => (props.half ? -Math.PI / 2 : 0);
	const sweep = () => (props.half ? Math.PI : Math.PI * 2);
	return (
		<View class="flex-row items-center gap-3" role="progressbar" accessibilityLabel={props.label} accessibilityValue={{ min: 0, max: 100, now: Math.round(share() * 100) }}>
			<View class="size-16 items-center justify-center">
				<Plot data={[{ v: 1 }]} interactive={false} motion={motion()} class="absolute inset-0">
					<Arc innerRadius="80%" startAngle={from()} endAngle={from() + sweep()} cornerRadius={4} class="fill-fill" />
					<Arc innerRadius="80%" startAngle={from()} endAngle={from() + sweep() * share()} cornerRadius={4} class={toneFill[props.tone ?? "primary"]} />
				</Plot>
				<Text class="text-xs font-semibold tabular-nums text-foreground">{`${Math.round(share() * 100)}%`}</Text>
			</View>
			<If when={props.label}>
				<Text class="flex-1 text-sm text-foreground">{props.label}</Text>
			</If>
		</View>
	);
}
