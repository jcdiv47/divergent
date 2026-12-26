// Liquid Glass: the material of what you do, floating over what you wrote. On iOS 26 and
// macOS 26 and later the system draws it; elsewhere a frosted fill stands in. The material brings its own edge, depth
// and tint from what is behind it, so a glass surface takes no fill, border or shadow of its own where it is drawn.

import { platform, token } from "nsh";
import type { ViewStyle } from "nsh/types";

const major = Number.parseInt(platform.version, 10);

/** The system draws Liquid Glass here (iOS 26, macOS 26 and later). */
export const liquidGlass = (platform.os === "ios" || platform.os === "macos") && !platform.catalyst && major >= 26;

/** How much of what is behind shows through: `regular` for controls and bars, `clear` over pictures. */
export type GlassKind = "regular" | "clear";

/** Semantic tokens that may tint a Liquid Glass surface (primary commits, destructive actions). */
export type GlassTint = "primary-solid" | "destructive";

/** The style of a glass surface: the system's material, or a blur under the fallback fill (`glassFill`). `tint`
 * colors the material (a prominent button's solid accent, or a destructive action's red, white glyph on it in both
 * appearances). `interactive` lets the glass react to presses and touches where the OS supports it. */
export function glass(kind: GlassKind = "regular", tint?: GlassTint, interactive = false): ViewStyle {
  if (!liquidGlass) return { backdropFilter: "blur(20px)" };
  const glassEffect = interactive ? (`${kind} interactive` as const) : kind;
  return tint ? { glassEffect, glassTintColor: token(tint) } : { glassEffect };
}

/** The classes a glass surface takes where the system draws no glass: a translucent card with an edge and depth.
 * Nothing where it does. */
export const glassFill = liquidGlass ? "" : "border border-border/60 bg-card/80 shadow-lg shadow-shadow";

/** As `glassFill`, in a system header, which cuts off anything outside it: an edge and no shadow. */
export const glassHeaderFill = liquidGlass ? "" : "border border-border/60 bg-card/80";

/** As `glassFill`, for a prominent (primary-tinted) glass control. */
export const glassProminentFill = liquidGlass ? "" : "bg-primary-solid";

/** As `glassFill`, for a destructive (danger-tinted) glass control. */
export const glassDestructiveFill = liquidGlass ? "" : "bg-destructive";
