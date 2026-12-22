// Draws an artifact's declarative view (docs/architecture/artifacts.md "Views: a declarative vocabulary") from the
// app's `ui` layer, binding paths into the view model the agent computed. Nothing here evaluates logic: a tap sends
// `act` with the action's name and bound args, and the agent runs it.

import { type JSX, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { type Artifact, request } from "../agent";
import { errorText } from "../errors";
import { openArtifact } from "../nav";
import { BarChart, Button, Checkbox, Disclosure, Icon, type IconName, InlineField, KeyValue, Markdown, Metric, Progress, Segmented, Switch, toastError } from "../ui";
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

type Ctx = { artifact: Artifact; ui: () => Record<string, string>; setUi: (name: string, value: string) => void; compact: boolean };

async function perform(ctx: Ctx, action: unknown, scope: Scope, extra: Record<string, unknown> = {}) {
	if (action === null || typeof action !== "object") return;
	const a = action as { run?: string; ask?: string; open?: string; args?: unknown; label?: string };
	try {
		if (a.run) await request("act", { artifactId: ctx.artifact.id, action: a.run, args: { ...args(a.args, scope), ...extra } });
		else if (a.ask) await request("artifact-ask", { id: ctx.artifact.id, label: a.label ?? a.ask, args: { ...args(a.args, scope), ...extra } });
		else if (a.open) openArtifact(text(a.open, scope) || ctx.artifact.id);
	} catch (error) {
		toastError(t("artifact.actionFailed"), errorText(error));
	}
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

function Nodes(props: { nodes: unknown[]; scope: Scope; ctx: Ctx; gap?: string }) {
	return (
		<View class={props.gap ?? "gap-2"}>
			<Each of={props.nodes}>{(node) => <ViewNode node={node()} scope={props.scope} ctx={props.ctx} />}</Each>
		</View>
	);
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
				<View class="gap-2.5">
					<If when={p.title}>
						<Text class="text-xs font-semibold uppercase tracking-wide text-muted-foreground">{text(p.title, scope)}</Text>
					</If>
					<Nodes nodes={children(raw)} scope={scope} ctx={ctx} gap="gap-2.5" />
				</View>
			);
		case "Row":
			return (
				<View class="flex-row items-center gap-2.5">
					<Each of={children(raw)}>{(child) => <View class="shrink">{<ViewNode node={child()} scope={scope} ctx={ctx} />}</View>}</Each>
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
			return <View class="h-px bg-hairline" />;
		case "Card":
			return (
				<View class="gap-1.5 rounded-(--radius) bg-fill p-3" style={{ borderCurve: "continuous" }}>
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
					: style === "caption"
						? "text-xs text-muted-foreground"
						: style === "mono"
							? "font-mono text-sm text-foreground"
							: "text-sm text-foreground";
			return <Text class={cls}>{text(p.text ?? p.children ?? raw, scope)}</Text>;
		}
		case "Markdown":
			return <Markdown text={text(p.text ?? raw, scope)} />;
		case "Icon":
			return <Icon name={iconOf(bind(p.name ?? raw, scope))} size={16} tone="muted" />;
		case "Badge": {
			const tone = String(p.tone ?? "muted");
			const cls = tone === "success" ? "bg-success/15 text-success" : tone === "warning" ? "bg-warning/15 text-warning" : tone === "danger" ? "bg-destructive/15 text-destructive" : tone === "accent" ? "bg-primary-wash text-accent-foreground" : "bg-fill text-muted-foreground";
			return (
				<View class={`self-start rounded-full px-2 py-0.5 ${cls.split(" ")[0]}`}>
					<Text class={`text-xs font-medium ${cls.split(" ")[1]}`}>{text(p.text ?? raw, scope)}</Text>
				</View>
			);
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
			return <Metric value={text(p.value, scope)} label={p.label ? text(p.label, scope) : undefined} delta={p.delta ? text(p.delta, scope) : undefined} />;
		case "Progress": {
			const v = Number(bind(p.value, scope) ?? 0);
			const max = Number(bind(p.max, scope) ?? 1) || 1;
			return <Progress value={v / max} label={p.label ? text(p.label, scope) : undefined} tone={p.tone === "success" ? "success" : p.tone === "warning" ? "warning" : p.tone === "danger" ? "destructive" : "primary"} />;
		}
		case "Chart": {
			const values = bind(p.values, scope);
			const series = (p.series as { values: unknown }[] | undefined)?.[0]?.values;
			const list = (Array.isArray(values) ? values : Array.isArray(bind(series, scope)) ? (bind(series, scope) as unknown[]) : []) as (number | boolean | null)[];
			return <BarChart values={list} kind={p.kind === "dots" ? "dots" : "bar"} label={p.label ? text(p.label, scope) : undefined} />;
		}
		case "List":
		case "Timeline": {
			const each = bind(p.each, scope);
			const rows = Array.isArray(each) ? each : [];
			const filtered = () => {
				const filter = p.filter as { text?: string; fields?: string[]; field?: string; equals?: string } | undefined;
				if (!filter) return rows;
				const q = filter.text ? text(filter.text, scope).toLowerCase() : "";
				const eq = filter.equals ? text(filter.equals, scope) : "";
				return rows.filter((row) => {
					const rs: Scope = { ...scope, here: row };
					if (q && !(filter.fields ?? []).some((f) => text(f, rs).toLowerCase().includes(q))) return false;
					if (eq && filter.field && text(filter.field, rs) !== eq) return false;
					return true;
				});
			};
			return (
				<If when={filtered().length > 0} else={<Text class="py-1 text-sm text-muted-foreground">{text(p.empty ?? t("artifact.nothing"), scope)}</Text>}>
					<View class={kind === "Timeline" ? "gap-0" : p.columns ? "flex-row flex-wrap gap-2" : "gap-0.5"}>
						<Each of={filtered()} key={(row) => String((row as { id?: string })?.id ?? JSON.stringify(row))}>
							{(row) =>
								kind === "Timeline" ? (
									<TimelineRow row={row()} p={p} scope={scope} ctx={ctx} />
								) : (
									<View class={p.columns ? "min-w-36 flex-1" : ""}>
										<ViewNode node={p.row ?? { Text: "$.text" }} scope={{ ...scope, here: row() }} ctx={ctx} />
									</View>
								)
							}
						</Each>
					</View>
				</If>
			);
		}
		case "Table": {
			const rows = (bind(p.rows ?? p.each, scope) as Record<string, unknown>[] | undefined) ?? [];
			const columns = (p.columns as { label: string; value: string }[] | undefined) ?? [];
			return (
				<View class="gap-0">
					<View class="flex-row border-b border-hairline pb-1">
						<Each of={columns}>{(c) => <Text class="flex-1 text-xs font-medium text-muted-foreground">{c().label}</Text>}</Each>
					</View>
					<If when={rows.length > 0} else={<Text class="py-2 text-sm text-muted-foreground">{text(p.empty ?? t("artifact.noRows"), scope)}</Text>}>
						<Each of={rows.slice(0, 50)}>
							{(row) => (
								<View class="flex-row border-b border-hairline py-1.5">
									<Each of={columns}>{(c) => <Text class="flex-1 text-sm tabular-nums text-foreground">{text(c().value, { ...scope, here: row() })}</Text>}</Each>
								</View>
							)}
						</Each>
					</If>
				</View>
			);
		}
		case "Lanes":
			return <Lanes p={p} scope={scope} ctx={ctx} />;
		case "Check": {
			const checked = !!bind(p.value, scope);
			const label = text(p.label ?? "", scope);
			const name = label || text("$.name", scope) || text("$.title", scope) || text("$.text", scope) || t("artifact.done");
			return <Checkbox checked={checked} label={name} hideLabel={!label} onChange={() => void perform(ctx, p.action, scope)} />;
		}
		case "Toggle":
			return <Switch label={text(p.label ?? "", scope)} checked={!!bind(p.value, scope)} onChange={(v) => void perform(ctx, p.action, scope, { value: v })} />;
		case "Button": {
			const variant = p.variant === "primary" ? "primary" : p.variant === "ghost" ? "ghost" : p.variant === "danger" ? "danger" : "secondary";
			return <Button label={text(p.label, scope)} variant={variant} size="sm" icon={p.icon ? iconOf(p.icon) : undefined} onPress={() => void perform(ctx, p.action, scope)} class="self-start" />;
		}
		case "TextField":
			return <InlineField placeholder={text(p.placeholder ?? t("common.add"), scope)} onSubmit={(value) => void perform(ctx, p.action, scope, { value, text: value })} />;
		case "Stepper": {
			const v = Number(bind(p.value, scope) ?? 0);
			return (
				<View class="flex-row items-center gap-2">
					<Text class="flex-1 text-sm text-foreground">{text(p.label ?? "", scope)}</Text>
					<Button label="−" size="sm" onPress={() => void perform(ctx, p.action, scope, { value: v - Number(p.step ?? 1) })} />
					<Text class="min-w-8 text-center text-sm tabular-nums text-foreground">{String(v)}</Text>
					<Button label="+" size="sm" onPress={() => void perform(ctx, p.action, scope, { value: v + Number(p.step ?? 1) })} />
				</View>
			);
		}
		case "Choice":
		case "Picker": {
			const options = ((p.options as { label: string; value: string }[] | undefined) ?? []).map((o) => ({ label: text(o.label, scope), value: String(o.value) }));
			const name = String(p.name ?? "choice");
			const current = () => (kind === "Choice" ? (ctx.ui()[name] ?? options[0]?.value ?? "") : text(p.value, scope));
			return (
				<Segmented
					label={text(p.label ?? name, scope)}
					options={options}
					value={current()}
					onChange={(v) => (kind === "Choice" ? ctx.setUi(name, v) : void perform(ctx, p.action, scope, { value: v }))}
				/>
			);
		}
		case t("place.search"): {
			const name = String(p.name ?? "q");
			return <InlineField icon="search" placeholder={text(p.placeholder ?? t("place.search"), scope)} onSubmit={(v) => ctx.setUi(name, v)} />;
		}
		case "Form":
			return <FormNode p={p} scope={scope} ctx={ctx} />;
		case "Image":
		case "Map":
		case "Menu":
		case "Slider":
		default:
			return <Text class="text-xs text-faint">{kind}</Text>;
	}
}

function TimelineRow(props: { row: unknown; p: Node; scope: Scope; ctx: Ctx }) {
	const rs: Scope = { ...props.scope, here: props.row };
	const row = props.row as { title?: string; when?: string; detail?: string; done?: boolean; past?: boolean };
	return (
		<View class="flex-row gap-3">
			<View class="items-center">
				<View class={`mt-1.5 size-2.5 rounded-full ${row.done ? "bg-success" : row.past ? "bg-faint" : "bg-primary"}`} />
				<View class="w-px flex-1 bg-hairline" />
			</View>
			<View class="flex-1 gap-0.5 pb-3">
				<If when={props.p.row} else={<>
					<Text class={`text-sm font-medium ${row.done ? "text-muted-foreground line-through" : "text-foreground"}`}>{row.title ?? ""}</Text>
					<If when={row.when}><Text class="text-xs text-muted-foreground">{row.when}</Text></If>
					<If when={row.detail}><Text class="text-xs text-muted-foreground">{row.detail}</Text></If>
				</>}>
					<ViewNode node={props.p.row} scope={rs} ctx={props.ctx} />
				</If>
			</View>
		</View>
	);
}

function Lanes(props: { p: Node; scope: Scope; ctx: Ctx }) {
	const lanes = () => ((bind(props.p.each, props.scope) as unknown[] | undefined) ?? []) as Record<string, unknown>[];
	return (
		<View class="flex-row gap-2">
			<Each of={lanes()} key={(lane) => String(lane.id)}>
				{(lane) => {
					const ls = (): Scope => ({ ...props.scope, here: lane() });
					const cards = () => ((bind(props.p.cards, ls()) as unknown[] | undefined) ?? []) as Record<string, unknown>[];
					return (
						<View class="min-w-40 flex-1 gap-1.5 rounded-(--radius) bg-fill p-2" style={{ borderCurve: "continuous" }}>
							<View class="flex-row items-center justify-between px-1">
								<Text class="text-xs font-semibold text-foreground">{text(props.p.title, ls())}</Text>
								<Text class="text-xs text-muted-foreground">{text(props.p.detail, ls())}</Text>
							</View>
							<Each of={cards()} key={(card) => String(card.id)}>
								{(card) => {
									const cs = (): Scope => ({ ...props.scope, here: card() });
									const index = () => lanes().findIndex((l) => l.id === lane().id);
									const moveTo = (to: number) => {
										const target = lanes()[to];
										if (!target) return;
										void perform(props.ctx, props.p.move, cs(), { to: target.id });
									};
									return (
										<View class="gap-1 rounded-(--radius-sm) border border-card-border bg-card p-2" style={{ borderCurve: "continuous" }}>
											<ViewNode node={props.p.card ?? { Text: "$.title" }} scope={cs()} ctx={props.ctx} />
											<View class="flex-row justify-end gap-1">
												<If when={index() > 0}>
													<Button label="←" size="sm" variant="ghost" onPress={() => moveTo(index() - 1)} accessibilityLabel={t("artifact.moveLeft")} />
												</If>
												<If when={index() < lanes().length - 1}>
													<Button label="→" size="sm" variant="ghost" onPress={() => moveTo(index() + 1)} accessibilityLabel={t("artifact.moveRight")} />
												</If>
											</View>
										</View>
									);
								}}
							</Each>
							<If when={cards().length === 0}>
								<Text class="px-1 py-2 text-xs text-muted-foreground">{text(props.p.empty ?? t("artifact.emptyLane"), ls())}</Text>
							</If>
						</View>
					);
				}}
			</Each>
		</View>
	);
}

function FormNode(props: { p: Node; scope: Scope; ctx: Ctx }) {
	const fields = ((props.p.fields as { name: string; label?: string; type?: string; placeholder?: string }[] | undefined) ?? []).slice(0, 8);
	const values = signal<Record<string, string>>({});
	const send = () => {
		void perform(props.ctx, props.p.action, props.scope, values());
		values.set({});
	};
	return (
		<View class="gap-2">
			<Each of={fields}>
				{(f) => (
					<InlineField
						icon="pencil"
						placeholder={f().label ?? f().placeholder ?? f().name}
						onSubmit={(v) => {
							values.update((all) => ({ ...all, [f().name]: v }));
							if (fields.length === 1) send();
						}}
					/>
				)}
			</Each>
			<If when={fields.length > 1}>
				<Button label={text(props.p.submit ?? t("common.add"), props.scope)} variant="primary" size="sm" onPress={send} class="self-start" />
			</If>
		</View>
	);
}

/** Screen state of every artifact on screen, by artifact and control: never sent or saved. */
const screenState = signal<Record<string, Record<string, string>>>({});

/** An artifact's `card` or `page` view. */
export function ArtifactBody(props: { artifact: Artifact; view: "card" | "page"; compact?: boolean }) {
	const ui = () => screenState()[props.artifact.id] ?? {};
	const ctx: Ctx = {
		get artifact() {
			return props.artifact;
		},
		ui,
		setUi: (name, value) => screenState.update((all) => ({ ...all, [props.artifact.id]: { ...(all[props.artifact.id] ?? {}), [name]: value } })),
		compact: props.compact ?? false,
	};
	const node = () => (props.view === "page" ? (props.artifact.views.page ?? props.artifact.views.card) : props.artifact.views.card);
	return (
		<If when={!props.artifact.error} else={<Text class="text-sm text-destructive">{t("artifact.broken", { error: props.artifact.error ?? "" })}</Text>}>
			{/* Rebuilt whenever the view model or the screen state changes: a new revision redraws the tree. */}
			{(() => {
				const model = props.artifact.model;
				const state = ui();
				return <ViewNode node={node()} scope={{ root: model, here: model, ui: state }} ctx={ctx} />;
			})()}
		</If>
	);
}
