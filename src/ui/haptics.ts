// Haptics, purposefully: a selection changing, a light impact, a task's outcome. Only phones play them; elsewhere
// (the desktops, headless tests) every call does nothing, and a failing engine never throws into the caller.

import { platform } from "nsh";
import { Haptics } from "nsh/mobile";

const enabled = platform.os === "ios" || platform.os === "android";

function play(fn: () => void) {
  if (!enabled) return;
  try {
    fn();
  } catch {
    // A haptic is never worth an error.
  }
}

export const haptics = {
  /** A selection changed (a segment, a switch, a picker's value). */
  selection(): void {
    play(() => Haptics.selection());
  },
  /** Something landed or snapped into place. */
  impact(style: "light" | "medium" | "soft" | "rigid" = "light"): void {
    play(() => Haptics.impact(style));
  },
  /** How a task ended. */
  notify(kind: "success" | "warning" | "error"): void {
    play(() => Haptics.notification(kind));
  },
} as const;
