// Waiting, nothing to show, things gone wrong and things arriving: `Spinner`, `Skeleton`, `Empty`, `Banner`, `Arrive`,
// `Appear`, `Reflow`.

import { cleanup, createMotion, effect, type JSX, reduceMotion, signal, Text, untracked, View, type ViewRef } from "nsh";
import { t } from "nsh/i18n";
import { Icon, type IconName, type IconTone } from "./Icon";
import { distance, duration, ease, scale } from "./motion";

/** Work in progress whose length is unknown: a turning ring. It turns with reduced motion too, since it is progress,
 * not decoration. */
export function Spinner(props: { size?: number; tone?: IconTone; label?: string }) {
  const spin = createMotion();
  void spin.play({ keyframes: { rotate: [0, 360] }, duration: 750, iterations: Infinity, easing: "linear", ignoreReduceMotion: true });
  return (
    <View
      role="progressbar"
      accessibilityLabel={props.label ?? t("common.loading")}
      accessibilityState={{ busy: true }}
      style={{ width: props.size ?? 16, height: props.size ?? 16, ...spin.style }}
    >
      <Icon name="loader-circle" size={props.size ?? 16} tone={props.tone ?? "muted"} />
    </View>
  );
}

/** Where content will be once it loads: a block that breathes slowly (resting at 0.7 with reduced motion). */
export function Skeleton(props: { class?: string }) {
  const still = reduceMotion();
  // With reduced motion the loop does not run: the block rests at its middle opacity rather than full.
  const pulse = createMotion(still ? { initial: { opacity: 0.7 } } : undefined);
  if (!still) void pulse.play({ keyframes: { opacity: [0.85, 0.45, 0.85] }, duration: 1300, iterations: Infinity, easing: "easeInOut" });
  return <View accessibilityElementsHidden class={`rounded-(--radius-tight) bg-muted ${props.class ?? ""}`} style={pulse.style} />;
}

/** Nothing to show, and what to do about it. `still` when it is there as its page comes in, and moves with it alone. */
export function Empty(props: { icon: IconName; title: string; description?: string; action?: JSX.Element; still?: boolean; class?: string }) {
  const enter = props.still ? undefined : createMotion({ enter: { keyframes: { opacity: [0, 1], translateY: [distance.row, 0] }, duration: duration.base, easing: ease.enter } });
  return (
    <View class={`items-center justify-center gap-3 px-6 py-8 ${props.class ?? ""}`} style={enter?.style}>
      <View class="size-12 items-center justify-center rounded-full bg-muted">
        <Icon name={props.icon} size={22} tone="muted" />
      </View>
      <View class="items-center gap-1">
        <Text role="header" class="text-center text-base font-semibold text-foreground">{props.title}</Text>
        <If when={props.description}>
          <Text class="max-w-96 text-center text-sm text-muted-foreground">{props.description}</Text>
        </If>
      </View>
      {props.action}
    </View>
  );
}

/** A message about the region it sits in: a failure with a way out, or a notice. It rises 4 points as it fades in. */
export function Banner(props: {
  tone?: "error" | "info";
  title: string;
  description?: string;
  action?: JSX.Element;
  class?: string;
}) {
  const error = () => (props.tone ?? "error") === "error";
  const enter = createMotion({ enter: { keyframes: { opacity: [0, 1], translateY: [distance.label, 0] }, duration: duration.fast, easing: ease.enter } });
  return (
    <View
      role="alert"
      class={`flex-row items-center gap-3 rounded-(--radius-inner) px-4 py-3 ${props.class ?? ""}`}
      classList={{ "bg-destructive-wash": error(), "bg-primary-wash": !error() }}
      style={enter.style}
    >
      <Icon name={error() ? "circle-alert" : "cloud-off"} tone={error() ? "destructive" : "primary"} />
      <View class="flex-1 gap-0.5">
        <Text class="text-sm font-medium text-foreground">{props.title}</Text>
        <If when={props.description}>
          <Text class="text-xs text-muted-foreground">{props.description}</Text>
        </If>
      </View>
      {props.action}
    </View>
  );
}

/** Content that arrives (a message, a card, a control that comes with what you do): it fades in and rises `from` points
 * (8) over `slow`, so what was there stays put and the new part reads as new. `still` when it is there from the start,
 * which is no news, and with reduced motion. */
export function Arrive(props: { children: JSX.Element; from?: number; still?: boolean; class?: string }) {
  const rise = props.still || reduceMotion()
    ? undefined
    : createMotion({ enter: { keyframes: { opacity: [0, 1], translateY: [props.from ?? distance.row, 0] }, duration: duration.slow, easing: ease.enter } });
  return (
    <View class={props.class} style={rise?.style}>
      {props.children}
    </View>
  );
}

/** A button that takes its place beside others (Stop next to Send): it grows in and fades in over `base`. `still` when it
 * is there from the start, which is no news. */
export function Appear(props: { children: JSX.Element; still?: boolean; class?: string }) {
  const grow = props.still || reduceMotion() ? undefined : createMotion({ enter: { keyframes: { opacity: [0, 1], scale: [scale.glyph, 1] }, duration: duration.base, easing: ease.settle } });
  return (
    <View class={props.class} style={grow?.style}>
      {props.children}
    </View>
  );
}

/** Content drawn again at another height (a row added to an artifact's list, another of its tabs): it opens or closes to
 * that height, and what follows moves with it. `on`: what a change of height comes from. */
export function Reflow(props: { on: unknown; children: JSX.Element; class?: string }) {
  let region: ViewRef | undefined;
  let last: unknown;
  let settle: ReturnType<typeof setTimeout> | undefined;
  /** Cut to its height while that changes, so a new row shows as there is room for it. */
  const moving = signal(false);
  effect(() => {
    const on = props.on;
    const changed = last !== undefined && last !== on;
    last = on;
    if (!changed || untracked(reduceMotion)) return;
    untracked(() => {
      region?.animateLayout({ type: "spring", springDamping: 1, duration: duration.base });
      moving.set(true);
      clearTimeout(settle);
      settle = setTimeout(() => moving.set(false), duration.slow);
    });
  });
  cleanup(() => clearTimeout(settle));
  return (
    <View ref={(view) => (region = view)} class={`${props.class ?? ""} ${moving() ? "overflow-hidden" : ""}`}>
      {props.children}
    </View>
  );
}
