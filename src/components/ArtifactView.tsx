// Draws an artifact's declarative view (docs/architecture/artifacts.md "Views: a declarative vocabulary") from the
// app's `ui` layer, binding paths into the view model the agent computed. Nothing here evaluates logic: a tap sends
// `act` with the action's name and bound args, and the agent runs it.

import { type JSX, Scroll, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { type Artifact, request } from "../agent";
import { errorText } from "../errors";
import { plural } from "../language";
import { openArtifact } from "../nav";
import { takeOut, tapOrWait, waitingTap, waitingTaps, type WaitingTap } from "../queue";
import { Badge, type BadgeVariant, Button } from "nsh-ui";
import { type Action, ActionMenu, Chart, type ChartKind, type ChartValue, CheckItem, DateField, Disclosure, Icon, type IconName, InlineField, KeyValue, largeText, Markdown, Metric, NumberStepper, Picker, pointer, ProgressBar, Reflow, Ring, SearchField, Segmented, SettingSwitch, TextArea, TextField, toastError, ValueSlider } from "../ui";
import { icons } from "../ui/icons";

type Scope = { root: Record<string, unknown>; here: unknown; ui: Record<string, string> };
type Node = Record<string, unknown>;

function lookup(path: string, scope: Scope): unknown {
	if (path === "$") return scope.here;
	let base: unknown;
	let rest: string;
	if (path.startsWith("$root.")) {
		base = scope.root;
		rest = path.slice(6);
	} else if (path.startsWith("$ui.")) {
		return scope.ui[path.slice(4)] ?? "";
	} else if (path.startsWith("$.")) {
		base = scope.here;
		rest = path.slice(2);
	} else return path;
	for (const key of rest.split(".")) {
		if (base === null || base === undefined) return undefined;
		base = (base as Record<string, unknown>)[key];
	}
	return base;
}

/** A binding: a path, `{$.x}` interpolation in text, or a literal. */
function bind(value: unknown, scope: Scope): unknown {
	if (typeof value !== "string") return value;
	if (/^\$(root|ui)?\./.test(value) || value === "$") return lookup(value, scope);
	if (value.includes("{$")) return value.replace(/\{(\$[^}]*)\}/g, (_, path: string) => String(lookup(path, scope) ?? ""));
	return value;
}

function text(value: unknown, scope: Scope): string {
	const v = bind(value, scope);
	return v === undefined || v === null ? "" : String(v);
}

function visible(node: Node, scope: Scope): boolean {
	const check = (cond: unknown): boolean => {
		if (cond === undefined) return true;
		if (cond !== null && typeof cond === "object" && !Array.isArray(cond)) {
			const [[path, expected]] = Object.entries(cond as Record<string, unknown>) as [[string, unknown]];
			return String(lookup(path, scope) ?? "") === String(expected);
		}
		const v = bind(cond, scope);
		return Array.isArray(v) ? v.length > 0 : !!v;
	};
	if (node.when !== undefined && !check(node.when)) return false;
	if (node.unless !== undefined && check(node.unless)) return false;
	return true;
}

function args(raw: unknown, scope: Scope): Record<string, unknown> {
	if (raw === null || typeof raw !== "object") return {};
	return Object.fromEntries(Object.entries(raw as Record<string, unknown>).map(([k, v]) => [k, bind(v, scope)]));
}

const nodeKind = (node: unknown) => (typeof node === "string" ? "Text" : node !== null && typeof node === "object" ? (Object.keys(node).find((k) => /^[A-Z]/.test(k)) ?? "") : "");

/** Whether the child at `index` of a row takes its free room: the first of its words, or a check's own label. */
function growing(row: unknown[], index: number): boolean {
	const labelled = (node: unknown) => nodeKind(node) === "Check" && !!(node as { Check?: { label?: unknown } }).Check?.label;
	const first = row.findIndex((node) => ["Text", "Markdown", "Stack", "KeyValue", "Progress", "TextField"].includes(nodeKind(node)) || labelled(node));
	return index === first;
}

/** An artifact's tone as the app's: never a color of its own. */
const statusTone = (tone: unknown) => (tone === "success" ? "success" : tone === "warning" ? "warning" : tone === "danger" ? "destructive" : undefined);
const badgeTone = (tone: unknown): BadgeVariant => (tone === "success" || tone === "warning" ? tone : tone === "danger" ? "destructive" : tone === "accent" ? "info" : "secondary");

/** The commands of a view's `menu`, those its `when` and `unless` show. */
function menuActions(items: unknown, scope: Scope, ctx: Ctx): Action[] {
	return ((items as (Node & { label?: string; destructive?: boolean; action?: unknown })[] | undefined) ?? [])
		.filter((item) => visible(item, scope))
		.map((item, i) => ({ id: `item${i}`, label: text(item.label, scope), destructive: item.destructive === true, separated: item.destructive === true, onSelect: () => void perform(ctx, item.action, scope) }));
}

/** The rows a `filter` lets through: `text` in any of its `fields`, `field` equal to `equals`; empty matches all. */
function narrow<T>(rows: T[], raw: unknown, scope: Scope): T[] {
	const filter = raw as { text?: string; fields?: string[]; field?: string; equals?: string } | undefined;
	if (!filter) return rows;
	const q = filter.text ? text(filter.text, scope).toLowerCase() : "";
	const eq = filter.equals ? text(filter.equals, scope) : "";
	return rows.filter((row) => {
		const rs: Scope = { ...scope, here: row };
		if (q && !(filter.fields ?? []).some((f) => text(f, rs).toLowerCase().includes(q))) return false;
		return !(eq && filter.field && text(filter.field, rs) !== eq);
	});
}

type Ctx = { artifact: Artifact; ui: () => Record<string, string>; setUi: (name: string, value: string) => void; compact: boolean; /** On a tile, which can be taller than its view: a chart that ends it takes the room. */ fill?: boolean };

/** Runs a view's action; resolves whether it went through. */
async function perform(ctx: Ctx, action: unknown, scope: Scope, extra: Record<string, unknown> = {}, tap: Pick<WaitingTap, "was" | "choice"> = {}): Promise<boolean> {
	if (action === null || typeof action !== "object") return false;
	const a = action as { run?: string; ask?: string; open?: string; args?: unknown; label?: string };
	try {
		if (a.run) await tapOrWait({ bot: ctx.artifact.botId, artifact: ctx.artifact.id, action: a.run, base: args(a.args, scope), extra, ...tap });
		else if (a.ask) await request("artifact-ask", { id: ctx.artifact.id, label: a.label ?? a.ask, args: { ...args(a.args, scope), ...extra } });
		else if (a.open) openArtifact(text(a.open, scope) || ctx.artifact.id);
		return true;
	} catch (error) {
		toastError(t("artifact.actionFailed"), errorText(error));
		return false;
	}
}

/** The tap that waits on a control for the space, if there is one. */
function waitingOn(ctx: Ctx, action: unknown, scope: Scope): WaitingTap | undefined {
	const a = action as { run?: string; args?: unknown } | null | undefined;
	return a?.run ? waitingTap(ctx.artifact.id, a.run, args(a.args, scope)) : undefined;
}

/** A box as you left it: what the space has, or the other way while your tap waits. */
const ticked = (ctx: Ctx, action: unknown, scope: Scope, saved: boolean) => {
	const was = waitingOn(ctx, action, scope)?.was;
	return was === undefined ? saved : !was;
};

/** Ticks a box, or takes back the tap that waits. */
async function tick(ctx: Ctx, action: unknown, scope: Scope, saved: boolean) {
	const waiting = untracked(() => waitingOn(ctx, action, scope));
	if (waiting?.was !== undefined && (await takeOut(waiting))) return;
	await perform(ctx, action, scope, {}, { was: saved });
}

/** What you chose, while it waits. */
const chosen = <T,>(ctx: Ctx, action: unknown, scope: Scope, saved: T): T => {
	const waiting = waitingOn(ctx, action, scope);
	return waiting?.choice ? (waiting.extra.value as T) : saved;
};

/** A control with a small clock beside it while what you did there waits. */
function Tapped(props: { ctx: Ctx; action: unknown; scope: Scope; children: JSX.Element }) {
	return (
		<View class="flex-row items-center gap-1.5">
			<View class="min-w-0 shrink grow">{props.children}</View>
			<If when={waitingOn(props.ctx, props.action, props.scope)}>
				<View accessible accessibilityLabel={t("thread.queue.waiting")} testID="tap-waiting"><Icon name="clock" size={pointer ? 11 : 13} tone="muted" /></View>
			</If>
		</View>
	);
}

function iconOf(name: unknown): IconName {
	const n = String(name ?? "");
	const alias: Record<string, IconName> = { list: "list-checks", grid: "layout-grid", chart: "chart-line", calendar: "calendar", flame: "flame", x: "x", check: "check", plus: "plus", trash: "trash-2" };
	return (alias[n] ?? (n in icons ? n : "circle-dot")) as IconName;
}

function children(value: unknown): unknown[] {
	if (Array.isArray(value)) return value;
	if (value && typeof value === "object" && "children" in (value as Node)) return children((value as Node).children);
	return value === undefined ? [] : [value];
}

/** Whether a tile's view grows with it: it ends in a chart that has something to draw. */
function growsWith(ctx: Ctx, nodes: unknown[], scope: Scope): boolean {
	const last = nodes[nodes.length - 1];
	return ctx.fill === true && nodeKind(last) === "Chart" && visible({ ...((last as { Chart: Node }).Chart), ...(last as Node) }, scope);
}

function Nodes(props: { nodes: unknown[]; scope: Scope; ctx: Ctx; gap?: string }) {
	return (
		<View class={`${props.gap ?? "gap-2"} ${growsWith(props.ctx, props.nodes, props.scope) ? "flex-1" : ""}`}>
			<Each of={props.nodes}>{(node) => <ViewNode node={node()} scope={props.scope} ctx={props.ctx} />}</Each>
		</View>
	);
}

/** Rows side by side in `count` equal columns, as many of them as have `least` points; one under the other without. */
function SideBySide(props: { count: number; least: number; class: string; children: JSX.Element }) {
	const width = signal(0);
	const fits = () => (width() === 0 ? props.count : Math.max(1, Math.min(props.count, Math.floor((width() + 8) / (props.least + 8)))));
	return (
		<View onLayout={({ bounds }) => width.set(bounds.size.width)} class={props.count > 1 ? "grid gap-2" : props.class} style={props.count > 1 ? { gridTemplateColumns: `repeat(${fits()}, minmax(0, 1fr))` } : undefined}>
			{props.children}
		</View>
	);
}

/** Whether a view already says what its artifact's summary does: it leads with a number, counts its lanes, or shows the
 * summary itself. */
export function saysSummary(node: unknown): boolean {
	if (typeof node === "string") return node.includes("$.summary");
	if (Array.isArray(node)) return node.some(saysSummary);
	if (node === null || typeof node !== "object") return false;
	return Object.entries(node).some(([key, value]) => key === "Metric" || key === "Lanes" || (key !== "action" && saysSummary(value)));
}

export function ViewNode(props: { node: unknown; scope: Scope; ctx: Ctx }): JSX.Element {
	const node = props.node;
	if (node === null || node === undefined) return null;
	if (typeof node === "string") return <Text class="text-sm text-foreground">{text(node, props.scope)}</Text>;
	if (Array.isArray(node)) return <Nodes nodes={node} scope={props.scope} ctx={props.ctx} />;
	const [kind, raw] = Object.entries(node as Node).find(([k]) => /^[A-Z]/.test(k)) ?? [];
	if (kind === undefined) return null;
	const p = (raw !== null && typeof raw === "object" && !Array.isArray(raw) ? raw : { children: raw }) as Node;
	const scope = props.scope;
	const ctx = props.ctx;
	if (!visible({ ...p, ...(node as Node) }, scope)) return null;
	switch (kind) {
		case "Stack":
		case "Section":
			return (
				<View class={`gap-2.5 ${growsWith(ctx, children(raw), scope) ? "flex-1" : ""}`}>
					<If when={p.title}>
						<Text class="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{text(p.title, scope)}</Text>
					</If>
					<Nodes nodes={children(raw)} scope={scope} ctx={ctx} gap="gap-2.5" />
				</View>
			);
		case "Row":
			return (
				// The words take the room and the marks after them keep their size, so rows of a list line up in columns.
				// With large text the words that lead it take a line of their own, and the marks go under them.
				<View class={`flex-row items-center gap-2.5 ${largeText() && growing(children(raw), 0) ? "flex-wrap gap-y-1" : ""}`}>
					<Each of={children(raw)}>{(child, i) => <View class={growing(children(raw), i()) ? (largeText() && i() === 0 ? "w-full" : "min-w-0 flex-1") : "shrink-0"}><ViewNode node={child()} scope={scope} ctx={ctx} /></View>}</Each>
				</View>
			);
		case "Grid":
		case "Columns":
			return (
				<View class="flex-row flex-wrap gap-2">
					<Each of={children(raw)}>{(child) => <View class="min-w-36 flex-1"><ViewNode node={child()} scope={scope} ctx={ctx} /></View>}</Each>
				</View>
			);
		case "Divider":
			return <View class="h-px bg-border" />;
		case "Card":
			return (
				<View class="gap-1.5 rounded-(--radius-lg) bg-fill p-3" style={{ borderCurve: "continuous" }}>
					<If when={p.title || p.icon}>
						<View class="flex-row items-center gap-1.5">
							<If when={p.icon}>
								<Icon name={iconOf(bind(p.icon, scope))} size={14} tone="muted" />
							</If>
							<Text class="text-xs font-medium text-muted-foreground">{text(p.title, scope)}</Text>
						</View>
					</If>
					<If when={p.detail}>
						<Text class="text-sm text-foreground">{text(p.detail, scope)}</Text>
					</If>
					<Nodes nodes={children(p.children)} scope={scope} ctx={ctx} />
				</View>
			);
		case "Disclosure":
			return (
				<Disclosure title={text(p.title, scope) || t("artifact.more")}>
					<Nodes nodes={children(p.children)} scope={scope} ctx={ctx} />
				</Disclosure>
			);
		case "Tabs": {
			const tabs = (p.tabs as { label: string; view: unknown }[] | undefined) ?? [];
			const name = `tabs:${String(p.name ?? "t")}`;
			const current = () => ctx.ui()[name] ?? "0";
			return (
				<View class="gap-2.5">
					<Segmented label={t("artifact.view")} options={tabs.map((t, i) => ({ value: String(i), label: t.label }))} value={current()} onChange={(v) => ctx.setUi(name, v)} />
					<ViewNode node={tabs[Number(current())]?.view} scope={scope} ctx={ctx} />
				</View>
			);
		}
		case "Text": {
			const style = String(p.style ?? "body");
			const cls =
				style === "title"
					? "text-lg font-semibold text-foreground"
					: style === "headline"
						? "text-sm font-semibold text-foreground"
					: style === "caption"
						? "text-xs text-muted-foreground"
						: style === "mono"
							? "font-mono text-sm text-foreground"
							: "text-sm text-foreground";
			return <Text class={`${cls} ${p.lines ? (Number(p.lines) === 1 ? "line-clamp-1" : Number(p.lines) === 2 ? "line-clamp-2" : "line-clamp-3") : ""}`}>{text(p.text ?? p.children ?? raw, scope)}</Text>;
		}
		case "Markdown":
			return <Markdown text={text(p.text ?? raw, scope)} />;
		case "Icon":
			return <Icon name={iconOf(bind(p.name ?? raw, scope))} size={16} tone="muted" />;
		case "Badge": {
			const label = text(p.text ?? raw, scope);
			// A badge with nothing to say (a card without a tag) is no badge.
			return label === "" ? null : <View class="self-start"><Badge variant={badgeTone(bind(p.tone, scope))}>{label}</Badge></View>;
		}
		case "Avatar":
			return (
				<View class="size-7 items-center justify-center rounded-full bg-primary">
					<Text class="text-xs font-semibold text-primary-foreground">{text(p.name ?? raw, scope).slice(0, 1).toUpperCase()}</Text>
				</View>
			);
		case "KeyValue":
			return <KeyValue label={text(p.label, scope)} value={text(p.value, scope)} />;
		case "Metric":
			return <Metric value={text(p.value, scope)} label={p.label ? text(p.label, scope) : undefined} delta={p.delta ? text(p.delta, scope) : undefined} tone={statusTone(bind(p.tone, scope))} />;
		case "Progress": {
			const v = Number(bind(p.value, scope) ?? 0);
			const max = Number(bind(p.max, scope) ?? 1) || 1;
			const label = p.label ? text(p.label, scope) : undefined;
			const tone = statusTone(bind(p.tone, scope)) ?? "primary";
			return p.kind === "ring" || p.kind === "gauge" ? <Ring value={v / max} half={p.kind === "gauge"} label={label} tone={tone} /> : <ProgressBar value={v / max} label={label} tone={tone} />;
		}
		case "Chart": {
			const listed = (value: unknown) => { const v = bind(value, scope); return (Array.isArray(v) ? v : []) as ChartValue[]; };
			const series = (p.series as { label?: string; values: unknown }[] | undefined)?.map((x) => ({ label: x.label ? text(x.label, scope) : undefined, values: listed(x.values) })) ?? [{ values: listed(p.values) }];
			const kinds: Record<string, ChartKind> = { line: "line", area: "area", bar: "bar", dots: "dots", heatmap: "heatmap", calendar: "heatmap", pie: "pie" };
			return <Chart kind={kinds[String(p.kind ?? "line")] ?? "line"} series={series} labels={listed(p.labels).map(String)} label={p.label ? text(p.label, scope) : undefined} tone={statusTone(bind(p.tone, scope))} size={ctx.fill ? "fill" : ctx.compact ? "sm" : "md"} />;
		}
		case "List":
		case "Timeline": {
			const each = bind(p.each, scope);
			const rows = Array.isArray(each) ? each : [];
			const filtered = () => narrow(rows, p.filter, scope);
			return (
				<If when={filtered().length > 0} else={<Text class="py-1 text-sm text-muted-foreground">{text(p.empty ?? t("artifact.nothing"), scope)}</Text>}>
					<SideBySide count={kind === "List" ? Number(p.columns ?? 0) : 0} least={nodeKind(p.row) === "Metric" ? 84 : 144} class={kind === "Timeline" ? "gap-0" : "gap-0.5"}>
						<Each of={filtered()} key={(row) => String((row as { id?: string })?.id ?? JSON.stringify(row))}>
							{(row, i) =>
								kind === "Timeline" ? (
									<TimelineRow row={row()} p={p} scope={scope} ctx={ctx} last={i() === filtered().length - 1} />
								) : (
									<View>
										<ViewNode node={p.row ?? { Text: "$.text" }} scope={{ ...scope, here: row() }} ctx={ctx} />
									</View>
								)
							}
						</Each>
					</SideBySide>
				</If>
			);
		}
		case "Table":
			return <Table p={p} scope={scope} ctx={ctx} />;
		case "Lanes":
			return <Lanes p={p} scope={scope} ctx={ctx} />;
		case "Check": {
			const checked = !!bind(p.value, scope);
			const label = text(p.label ?? "", scope);
			const name = label || text("$.name", scope) || text("$.title", scope) || text("$.text", scope) || t("artifact.done");
			return <Tapped ctx={ctx} action={p.action} scope={scope}><CheckItem checked={ticked(ctx, p.action, scope, checked)} label={name} hideLabel={!label} onChange={() => void tick(ctx, p.action, scope, checked)} strike /></Tapped>;
		}
		case "Toggle":
			return <Tapped ctx={ctx} action={p.action} scope={scope}><SettingSwitch label={text(p.label ?? "", scope)} checked={chosen(ctx, p.action, scope, !!bind(p.value, scope))} onChange={(v) => void perform(ctx, p.action, scope, { value: v }, { choice: true })} /></Tapped>;
		case "Button": {
			const variant = p.variant === "primary" ? "default" : p.variant === "ghost" ? "ghost" : p.variant === "danger" ? "destructive" : "secondary";
			const tone = ({ default: "onPrimary", ghost: "muted", destructive: "destructive", secondary: "default" } as const)[variant];
			return <Button variant={variant} size="sm" onPress={() => void perform(ctx, p.action, scope)} class="self-start"><If when={p.icon}><Icon name={iconOf(p.icon)} size={14} tone={tone} /></If>{text(p.label, scope)}</Button>;
		}
		case "TextField":
			return <InlineField placeholder={text(p.placeholder ?? t("common.add"), scope)} onSubmit={(value) => void perform(ctx, p.action, scope, { value, text: value })} />;
		case "Stepper":
			return <Tapped ctx={ctx} action={p.action} scope={scope}><NumberStepper label={text(p.label ?? "", scope)} value={chosen(ctx, p.action, scope, Number(bind(p.value, scope) ?? 0))} step={Number(p.step ?? 1)} min={p.min === undefined ? undefined : Number(p.min)} max={p.max === undefined ? undefined : Number(p.max)} onChange={(value) => void perform(ctx, p.action, scope, { value }, { choice: true })} /></Tapped>;
		case "Slider":
			return <Tapped ctx={ctx} action={p.action} scope={scope}><ValueSlider label={text(p.label ?? "", scope)} value={chosen(ctx, p.action, scope, Number(bind(p.value, scope) ?? 0))} step={Number(p.step ?? 1)} min={Number(p.min ?? 0)} max={Number(p.max ?? 100)} onChange={(value) => void perform(ctx, p.action, scope, { value }, { choice: true })} /></Tapped>;
		case "Choice":
		case "Picker": {
			const bound = bind(p.options, scope);
			const options = ((Array.isArray(bound) ? bound : []) as { label: string; value: string }[]).map((o) => ({ label: text(o.label, scope), value: String(o.value) }));
			const name = String(p.name ?? "choice");
			const current = () => (kind === "Choice" ? (ctx.ui()[name] ?? (p.value === undefined ? (options[0]?.value ?? "") : text(p.value, scope))) : chosen(ctx, p.action, scope, text(p.value, scope)));
			const choose = (v: string) => (kind === "Choice" ? ctx.setUi(name, v) : void perform(ctx, p.action, scope, { value: v }, { choice: true }));
			// More than a few names don't fit side by side: a pop-up button holds them.
			if (kind === "Choice" || options.length <= 3) return <Segmented label={text(p.label ?? name, scope)} options={options} value={current()} onChange={choose} />;
			return <Picker label={text(p.label ?? name, scope)} line options={options} value={current()} onChange={choose} />;
		}
		case "Search": {
			const name = String(p.name ?? "q");
			const placeholder = text(p.placeholder ?? t("place.search"), scope);
			return <SearchField value={ctx.ui()[name] ?? ""} placeholder={placeholder} label={placeholder} onChange={(v) => ctx.setUi(name, v)} />;
		}
		case "Menu": {
			const label = text(p.label ?? t("artifact.more"), scope);
			const actions = menuActions(p.items, scope, ctx);
			return (
				<View class="flex-row self-start">
					<ActionMenu label={label} actions={actions} trigger={<Button variant="secondary" size="sm"><Icon name={p.icon ? iconOf(p.icon) : "ellipsis"} size={14} />{label}</Button>} />
				</View>
			);
		}
		case "Form":
			return <FormNode p={p} scope={scope} ctx={ctx} />;
		default:
			// A node this version doesn't draw takes no space, rather than show its own name.
			return null;
	}
}

type Sort = { column: number; down: boolean };
/** How each table on screen is sorted, by artifact and place in its view: never sent or saved. */
const sorts = signal<Record<string, Sort>>({});
const amount = (value: string) => {
	const n = Number(value.replace(/[^\d.,-]/g, "").replace(/,(?=\d{3})/g, "").replace(",", "."));
	return /\d/.test(value) && Number.isFinite(n) ? n : null;
};

/** Rows under titles that sort them: numbers by size, the rest by their words. Numbers line up at the end. */
function Table(props: { p: Node; scope: Scope; ctx: Ctx }) {
	const { p, scope, ctx } = props;
	const columns = (p.columns as { label: string; value: string; align?: string }[] | undefined) ?? [];
	const key = `${ctx.artifact.id}:${String(p.each ?? p.rows)}`;
	const sort = () => sorts()[key];
	const rows = () => {
		const list = narrow((bind(p.each ?? p.rows, scope) as Record<string, unknown>[] | undefined) ?? [], p.filter, scope);
		const s = sort();
		const column = s && columns[s.column];
		if (!column) return list.slice(0, 100);
		const cell = (row: unknown) => text(column.value, { ...scope, here: row });
		return [...list]
			.sort((a, b) => {
				const [x, y] = [cell(a), cell(b)];
				const [m, n] = [amount(x), amount(y)];
				return (m !== null && n !== null ? m - n : x.localeCompare(y)) * (s.down ? -1 : 1);
			})
			.slice(0, 100);
	};
	const press = (column: number) => sorts.update((all) => ({ ...all, [key]: { column, down: all[key]?.column === column ? !all[key]!.down : false } }));
	const end = (c: { align?: string }) => c.align === "end";
	return (
		<View>
			<View class="flex-row gap-3 border-b border-border">
				<Each of={columns}>
					{(c, i) => (
						<View
							role="button"
							accessibilityLabel={t("artifact.sortBy", { column: c().label })}
							accessibilityState={{ selected: sort()?.column === i() }}
							onPress={() => press(i())}
							class={`flex-1 flex-row items-center gap-1 rounded-(--radius-sm) ${pointer ? "min-h-7" : "min-h-11"} ${end(c()) ? "justify-end" : ""} transition-opacity duration-180 ease-settle motion-reduce:transition-none active:opacity-60 focus-visible:outline-(length:--ring-width) focus-visible:outline-ring`}
						>
							<Text class={`text-xs font-medium ${sort()?.column === i() ? "text-foreground" : "text-muted-foreground"}`}>{c().label}</Text>
							<If when={sort()?.column === i()}>
								<Icon name={sort()?.down ? "chevron-down" : "chevron-up"} size={11} tone="muted" />
							</If>
						</View>
					)}
				</Each>
			</View>
			<If when={rows().length > 0} else={<Text class="py-2 text-sm text-muted-foreground">{text(p.empty ?? t("artifact.noRows"), scope)}</Text>}>
				<Each of={rows()}>
					{(row, n) => (
						<View class={`flex-row gap-3 py-2 ${n() > 0 ? "border-t border-border" : ""}`}>
							<Each of={columns}>{(c) => <Text class={`flex-1 text-sm tabular-nums text-foreground ${end(c()) ? "text-right" : ""}`}>{text(c().value, { ...scope, here: row() })}</Text>}</Each>
						</View>
					)}
				</Each>
			</If>
		</View>
	);
}

/** One step of a timeline: its mark on the line ticks it when the view has an action. */
function TimelineRow(props: { row: unknown; p: Node; scope: Scope; ctx: Ctx; last: boolean }) {
	const rs: Scope = { ...props.scope, here: props.row };
	const row = props.row as { done?: boolean; past?: boolean };
	const p = props.p;
	const title = text(p.title ?? "$.title", rs);
	const time = text(p.time ?? "$.when", rs);
	const detail = text(p.detail ?? "$.detail", rs);
	const saved = p.done === undefined ? row.done === true : !!bind(p.done, rs);
	const done = ticked(props.ctx, p.action, rs, saved);
	const mark = (
		<View class={`size-4 items-center justify-center rounded-full ${done ? "bg-success" : row.past ? "border-2 border-faint" : "border-2 border-primary"}`}>
			<If when={done}>
				<Icon name="check" size={10} tone="onTile" />
			</If>
		</View>
	);
	return (
		<View class="flex-row gap-3">
			<View class="items-center">
				<If when={p.action} else={<View class="pt-0.5">{mark}</View>}>
					<View role="checkbox" accessibilityLabel={title} accessibilityState={{ checked: done }} hitSlop={10} onPress={() => void tick(props.ctx, p.action, rs, saved)} class="pt-0.5 transition-opacity duration-180 ease-settle motion-reduce:transition-none active:opacity-60 focus-visible:outline-(length:--ring-width) focus-visible:outline-ring">
						{mark}
					</View>
				</If>
				<If when={!props.last}>
					<View class="mt-1 w-px flex-1 bg-border" />
				</If>
			</View>
			<View class={`min-w-0 flex-1 gap-0.5 ${props.last ? "" : "pb-4"}`}>
				<If when={p.row} else={<>
					<Text class={`text-sm font-medium ${done ? "text-muted-foreground line-through" : "text-foreground"}`}>{title}</Text>
					<If when={time}><Text class="text-xs text-muted-foreground">{time}</Text></If>
					<If when={detail}><Text class="text-xs text-muted-foreground">{detail}</Text></If>
				</>}>
					<ViewNode node={p.row} scope={rs} ctx={props.ctx} />
				</If>
			</View>
		</View>
	);
}

/** A kanban: lanes side by side, scrolling sideways when they don't fit. A card moves from its menu. */
function Lanes(props: { p: Node; scope: Scope; ctx: Ctx }) {
	const lanes = () => ((bind(props.p.each, props.scope) as unknown[] | undefined) ?? []) as Record<string, unknown>[];
	const width = signal(0);
	/** Lanes share the width they have, down to the least a card reads in; past that they scroll sideways. */
	const laneWidth = () => Math.max(pointer ? 168 : 232, (width() - 8 * (lanes().length - 1)) / Math.max(1, lanes().length));
	return (
		<Scroll horizontal class="self-stretch" contentClass="flex-row gap-2" onLayout={({ bounds }) => width.set(bounds.size.width)}>
			<Each of={lanes()} key={(lane) => String(lane.id)}>
				{(lane) => {
					const ls = (): Scope => ({ ...props.scope, here: lane() });
					const cards = () => narrow(((bind(props.p.cards, ls()) as unknown[] | undefined) ?? []) as Record<string, unknown>[], props.p.filter, props.scope);
					return (
						<View class="gap-1.5 rounded-(--radius-lg) bg-fill p-1.5" style={{ borderCurve: "continuous", width: laneWidth() }}>
							<View class="min-h-7 flex-row items-center justify-between px-1.5">
								<Text role="header" class="text-xs font-semibold text-foreground">{text(props.p.title, ls())}</Text>
								<Text class="text-xs tabular-nums text-muted-foreground">{text(props.p.detail, ls())}</Text>
							</View>
							<Each of={cards()} key={(card) => String(card.id)}>
								{(card, at) => {
									const cs = (): Scope => ({ ...props.scope, here: card() });
									const move = (to: unknown, index?: number) => void perform(props.ctx, props.p.move, cs(), { to, ...(index === undefined ? {} : { index }) });
									const actions = (): Action[] => [
										...(props.p.move
											? [
													...lanes().filter((l) => l.id !== lane().id).map((l) => ({ id: `to:${String(l.id)}`, label: t("artifact.moveTo", { lane: text(props.p.title, { ...props.scope, here: l }) }), symbol: "arrow.right", icon: "arrow-right" as const, onSelect: () => move(l.id) })),
													...(at() > 0 ? [{ id: "up", label: t("board.moveUp"), symbol: "arrow.up", icon: "arrow-up" as const, separated: true, onSelect: () => move(lane().id, at() - 1) }] : []),
													...(at() < cards().length - 1 ? [{ id: "down", label: t("board.moveDown"), symbol: "arrow.down", icon: "arrow-down" as const, separated: at() === 0, onSelect: () => move(lane().id, at() + 1) }] : []),
												]
											: []),
										...menuActions(props.p.menu, cs(), props.ctx),
									];
									return (
										<View class="flex-row items-start gap-1 rounded-(--radius-sm) border border-border bg-card py-2 pr-1 pl-2.5" style={{ borderCurve: "continuous" }}>
											<View class="min-w-0 flex-1 py-0.5">
												<ViewNode node={props.p.card ?? { Text: "$.title" }} scope={cs()} ctx={props.ctx} />
											</View>
											<If when={actions().length > 0}>
												<ActionMenu label={t("artifact.options", { title: text("$.title", cs()) })} actions={actions()} class={pointer ? "" : "-my-2 -mr-1"} />
											</If>
										</View>
									);
								}}
							</Each>
							<If when={cards().length === 0}>
								<Text class="px-1.5 py-2 text-xs text-muted-foreground">{text(props.p.empty ?? t("artifact.emptyLane"), ls())}</Text>
							</If>
						</View>
					);
				}}
			</Each>
		</Scroll>
	);
}

type FormField = { name: string; label?: string; kind?: string; type?: string; placeholder?: string; required?: boolean; value?: unknown; options?: unknown };
type FormValue = string | boolean;

/** Fields sent together. What is typed stays by artifact and form until it is sent. */
const formDrafts = signal<Record<string, Record<string, FormValue>>>({});

function FormNode(props: { p: Node; scope: Scope; ctx: Ctx }) {
	const { p, scope, ctx } = props;
	const fields = ((p.fields as FormField[] | undefined) ?? []).slice(0, 8);
	const key = `${ctx.artifact.id}:${fields.map((f) => f.name).join(",")}`;
	const kindOf = (f: FormField) => f.kind ?? f.type ?? "text";
	const optionsOf = (f: FormField) => {
		const bound = bind(f.options, scope);
		return ((Array.isArray(bound) ? bound : []) as { label: string; value: string }[]).map((o) => ({ label: text(o.label, scope), value: String(o.value) }));
	};
	const initial = (f: FormField): FormValue => (kindOf(f) === "toggle" ? bind(f.value, scope) === true : f.value !== undefined ? text(f.value, scope) : kindOf(f) === "choice" ? (optionsOf(f)[0]?.value ?? "") : "");
	const value = (f: FormField): FormValue => formDrafts()[key]?.[f.name] ?? initial(f);
	const set = (f: FormField, v: FormValue) => formDrafts.update((all) => ({ ...all, [key]: { ...(all[key] ?? {}), [f.name]: v } }));
	const missing = () => fields.some((f) => f.required && !String(value(f)).trim());
	const sending = signal(false);
	const send = async () => {
		if (missing() || sending()) return;
		sending.set(true);
		const values = Object.fromEntries(fields.map((f) => [f.name, kindOf(f) === "number" ? (String(value(f)).trim() === "" ? undefined : Number(String(value(f)).replace(",", "."))) : value(f)]).filter(([, v]) => v !== "" && v !== undefined));
		if (await perform(ctx, p.action, scope, values)) formDrafts.update((all) => ({ ...all, [key]: {} }));
		sending.set(false);
	};
	return (
		<View class="gap-3">
			{fields.map((f) => {
				const label = f.label ?? f.placeholder ?? f.name;
				switch (kindOf(f)) {
					case "toggle":
						return <SettingSwitch label={label} checked={value(f) === true} onChange={(v) => set(f, v)} />;
					case "date":
						return <DateField label={label} value={String(value(f)) || null} onChange={(v) => set(f, v ?? "")} />;
					case "choice":
						return (
							<View class="gap-1.5">
								<Text class={`font-medium text-foreground ${pointer ? "text-sm" : "text-sm"}`}>{label}</Text>
								<If when={optionsOf(f).length <= 3} else={<Picker label={label} options={optionsOf(f)} value={String(value(f))} onChange={(v) => set(f, v)} />}>
									<Segmented label={label} options={optionsOf(f)} value={String(value(f))} onChange={(v) => set(f, v)} />
								</If>
							</View>
						);
					case "longtext":
						return (
							<View class="gap-1.5">
								<Text class={`font-medium text-foreground ${pointer ? "text-sm" : "text-sm"}`}>{label}</Text>
								<TextArea label={label} placeholder={f.placeholder} value={String(value(f))} onChange={(v) => set(f, v)} maxHeight={160} class="min-h-16" />
							</View>
						);
					default:
						return <TextField label={label} placeholder={f.placeholder} value={String(value(f))} onChange={(v) => set(f, v)} autoCapitalize="sentences" returnKeyType="done" onSubmit={() => void send()} />;
				}
			})}
			<Button size={pointer ? "sm" : "md"} disabled={missing()} loading={sending()} onPress={() => void send()} class="self-start">{text(p.submit ?? t("common.add"), scope)}</Button>
		</View>
	);
}

/** Screen state of every artifact on screen, by artifact and control: never sent or saved. */
const screenState = signal<Record<string, Record<string, string>>>({});

/** An artifact's `card` or `page` view. */
export function ArtifactBody(props: { artifact: Artifact; view: "card" | "page"; compact?: boolean; /** It can be taller than its view, as a tile beside a taller one is. */ fill?: boolean }) {
	const ui = () => screenState()[props.artifact.id] ?? {};
	const ctx: Ctx = {
		get artifact() {
			return props.artifact;
		},
		ui,
		setUi: (name, value) => screenState.update((all) => ({ ...all, [props.artifact.id]: { ...(all[props.artifact.id] ?? {}), [name]: value } })),
		compact: props.compact ?? false,
		fill: props.fill,
	};
	const waiting = () => waitingTaps(props.artifact.id);
	const node = () => (props.view === "page" ? (props.artifact.views.page ?? props.artifact.views.card) : props.artifact.views.card);
	return (
		<If when={!props.artifact.error} else={<Text class="text-sm text-destructive">{t("artifact.broken", { error: props.artifact.error ?? "" })}</Text>}>
			{/* Rebuilt whenever the view model or the screen state changes: a new revision redraws the tree, and so
			    does a tap that waits or went. */}
			<Reflow on={`${props.artifact.rev}:${JSON.stringify(ui())}:${waiting().map((tap) => tap.id).join()}`} class={props.fill ? "flex-1" : ""}>
				{(() => {
					const model = props.artifact.model;
					const state = ui();
					return <ViewNode node={node()} scope={{ root: model, here: model, ui: state }} ctx={ctx} />;
				})()}
			</Reflow>
			<If when={waiting().length > 0}>
				{/* What a control can't show itself: a row added, a card moved. */}
				<View class="flex-row items-center gap-1.5 pt-2" testID="taps-waiting">
					<Icon name="clock" size={pointer ? 11 : 13} tone="muted" />
					<Text class="text-xs text-muted-foreground">{t(`artifact.waiting.${plural(waiting().length)}`, { count: waiting().length })}</Text>
				</View>
			</If>
		</If>
	);
}
