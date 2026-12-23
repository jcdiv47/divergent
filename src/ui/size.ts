// The two families' control sizes: compact with a pointer, touch-sized on phones. One `size`
// sets a control's height, padding, text, icon and gap together.

import { fontScale, platform } from "nsh";

/** A pointer and a keyboard: macOS, Windows, Linux, desktop browsers. */
export const pointer = platform.desktop;

/** A phone's text so large (one and a half times the usual) that things side by side go one under the other. */
export const largeText = () => !pointer && fontScale() >= 1.5;

export type Size = "sm" | "md" | "lg";

interface Dimensions {
  /** The control's min height, padding and gap. */
  box: string;
  /** A square icon-only control. */
  square: string;
  /** The label's type step. */
  text: string;
  /** The icon's size in points. */
  icon: number;
}

const desktop: Record<Size, Dimensions> = {
  sm: { box: "min-h-6 px-2 gap-1", square: "size-6", text: "text-xs", icon: 14 },
  md: { box: "min-h-8 px-3 gap-1.5", square: "size-8", text: "text-[13px]", icon: 16 },
  lg: { box: "min-h-9 px-4 gap-2", square: "size-9", text: "text-sm", icon: 16 },
};

const touch: Record<Size, Dimensions> = {
  sm: { box: "min-h-9 px-3 gap-1.5", square: "size-9", text: "text-sm", icon: 16 },
  md: { box: "min-h-11 px-4 gap-2", square: "size-11", text: "text-base", icon: 20 },
  lg: { box: "min-h-12 px-5 gap-2", square: "size-12", text: "text-base", icon: 22 },
};

/** The dimensions of `size` on this device. */
export function dimensions(size: Size = "md"): Dimensions {
  return (pointer ? desktop : touch)[size];
}

/** How far a small touch target takes presses past its edges, so a finger gets 44 points. */
export const touchSlop = pointer ? undefined : 6;
