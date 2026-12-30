// The app's motion tokens: every transition, motion and layout animation the app draws takes its duration, curve,
// distance and scale from here. The library's controls and popups bring their own.
//
// The curves (nsh.json's `tailwind.ease`, as `ease-<name>` classes):
// - `settle` [0.22, 1, 0.36, 1]: a strong ease-out, for presses and a control's state.
// - `enter`  [0.16, 1, 0.3, 1]: a crisp ease-out, for entrances and popups: fast at once, then gentle into place.
// - `exit`   [0.32, 0, 0.67, 0]: a quiet ease-in, for what leaves.
// - `move`   [0.4, 0, 0.2, 1]: for something moving between two places on screen.

import { LayoutAnimation, reduceMotion, type MotionSpring } from "nsh";

/** Durations, ms. */
export const duration = {
  /** A hover wash, a color change, a tooltip. */
  instant: 120,
  /** A press, a control's state, a popup opening. */
  fast: 180,
  /** Moving into place: a selection sliding, a glyph swapping. */
  base: 240,
  /** Reveals: a dialog opening. */
  slow: 360,
} as const;

/** The curves, for motions and layout animations (the classes `ease-<name>` are the same ones). */
export const ease = {
  settle: [0.22, 1, 0.36, 1],
  enter: [0.16, 1, 0.3, 1],
  exit: [0.32, 0, 0.67, 0],
  move: [0.4, 0, 0.2, 1],
} as const satisfies Record<string, [number, number, number, number]>;

/** Distances, points. */
export const distance = { label: 4, row: 8, item: 16 } as const;

/** Scales. */
export const scale = { /** What a glyph grows from as it takes another's place. */ glyph: 0.6 } as const;

/** Physical springs (`AnimatedValue.spring`, `createMotion`'s `spring`, layout animation). Each is interruptible: a
 * new target picks up from where the value is, keeping its velocity. */
export const spring = {
  /** Critically damped (ζ ≈ 1.0): selections sliding, thumbs, anything that must land without overshoot. */
  snappy: { stiffness: 440, damping: 42, mass: 1 },
} as const satisfies Record<string, MotionSpring>;

/** Class strings for the transitions of the ui layer: the duration and curve of each kind of change, switched off
 * with reduced motion. */
export const transition = {
  /** Hover and selection washes. */
  wash: "transition-colors duration-120 ease-out motion-reduce:transition-none",
  /** A press's scale, with the colors beside it (colors, opacity, shadow and transform; never layout). */
  press: "transition duration-180 ease-settle motion-reduce:transition-none",
  /** Opacity changes between two states. */
  fade: "transition-opacity duration-240 ease-move motion-reduce:transition-none",
} as const;

/** Animates the next layout change (an item added, removed or moved): frames glide on a critically damped spring
 * (no overshoot), new views fade in and removed ones fade out quickly; nothing with reduced motion. `frames`: only what
 * stays moves, for an update that draws parts of the page again (an artifact's view), which would flicker as they faded. */
export function glideNextLayout(what: "all" | "frames" = "all") {
  if (reduceMotion()) return;
  LayoutAnimation.configureNext({
    duration: duration.base,
    update: { type: "spring", springDamping: 1 },
    ...(what === "all"
      ? { create: { type: "bezier", bezier: ease.enter, property: "opacity", duration: duration.fast }, delete: { type: "bezier", bezier: ease.exit, property: "opacity", duration: duration.instant } }
      : {}),
  });
}

/** Runs `change` (a form opening in place, a row leaving) with what is around it gliding to its new place. */
export function gliding(change: () => void) {
  glideNextLayout();
  change();
}
