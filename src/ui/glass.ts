// Liquid Glass: the material of what you do, floating over what you wrote, which the library has none of. On iOS 26 and
// macOS 26 and later the system draws it; elsewhere a frosted fill stands in. The material brings its own edge, depth
// and tint from what is behind it, so a glass surface takes no fill, border or shadow of its own where it is drawn.

import { platform, token } from "nsh";
import type { ViewStyle } from "nsh/types";

const major = Number.parseInt(platform.version, 10);

/** The system draws Liquid Glass here (iOS 26, macOS 26 and later). */
export const liquidGlass = (platform.os === "ios" || platform.os === "macos") && !platform.catalyst && major >= 26;

/** The style of a glass surface: the system's material, or a blur under the fallback fill (`glassFill`). `prominent`
 * tints it with the accent (the one commit among floating controls). `interactive` lets the glass react to presses and
 * touches where the OS supports it. */
export function glass(options: { prominent?: boolean; interactive?: boolean } = {}): ViewStyle {
  if (!liquidGlass) return { backdropFilter: "blur(20px)" };
  const glassEffect = options.interactive ? "regular interactive" : "regular";
  return options.prominent ? { glassEffect, glassTintColor: token("primary") } : { glassEffect };
}

/** The classes a glass surface takes where the system draws no glass: a translucent card with an edge and depth.
 * Nothing where it does. */
export const glassFill = liquidGlass ? "" : "border border-border/60 bg-popover/80 shadow-lg";

/** As `glassFill`, in a system header, which cuts off anything outside it: an edge and no shadow. */
export const glassHeaderFill = liquidGlass ? "" : "border border-border/60 bg-popover/80";
