// Nothing to show and things arriving: `EmptyState`, `Arrive`, `Appear`, `Reflow`.

import { cleanup, createMotion, effect, type JSX, reduceMotion, signal, untracked, View, type ViewRef } from "nsh";
import { Empty, EmptyContent, EmptyDescription, EmptyHeader, EmptyMedia, EmptyTitle } from "nsh-ui";
import { Icon, type IconName } from "./Icon";
import { distance, duration, ease, scale } from "./motion";

/** Nothing to show, and what to do about it. `still` when it is there as its page comes in, and moves with it alone. */
export function EmptyState(props: { icon: IconName; title: string; description?: string; action?: JSX.Element; still?: boolean }) {
  return (
    <Arrive still={props.still}>
      <Empty>
        <EmptyHeader>
          <EmptyMedia variant="icon">
            <Icon name={props.icon} size={20} />
          </EmptyMedia>
          <EmptyTitle>{props.title}</EmptyTitle>
          <If when={props.description}>
            <EmptyDescription>{props.description}</EmptyDescription>
          </If>
        </EmptyHeader>
        <If when={props.action}>
          <EmptyContent>{props.action}</EmptyContent>
        </If>
      </Empty>
    </Arrive>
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
