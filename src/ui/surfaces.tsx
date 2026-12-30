// Surfaces the library has none of: content that is itself the button (`Pressable`), a floating bar of Liquid Glass
// (`GlassBar`) and the fade under what floats (`ScrollEdge`).

import { type JSX, View } from "nsh";
import { Button as BaseButton } from "nsh/base";
import { glass, glassFill } from "./glass";
import { transition } from "./motion";
import { panelRadius } from "./size";

export const continuous = { borderCurve: "continuous" } as const;

/** The focus ring of what the app draws itself, as the library's. */
export const focusRing = "focus-visible:outline-(length:--ring-width) focus-visible:outline-ring";

/** Content that is itself the button (a suggestion, a tile's head, a card that opens something): one press feedback and
 * focus ring for all of them. `class` is its layout and surface. */
export function Pressable(props: { label: string; hint?: string; onPress: () => void; children: JSX.Element; role?: "button" | "link"; testID?: string; class?: string }) {
  return (
    <BaseButton
      onPress={props.onPress}
      role={props.role}
      accessibilityLabel={props.label}
      accessibilityHint={props.hint}
      testID={props.testID}
      style={continuous}
      class={`${transition.press} hover:opacity-85 active:opacity-70 active:scale-98 motion-reduce:active:scale-100 ${focusRing} ${props.class ?? ""}`}
    >
      {props.children}
    </BaseButton>
  );
}

/** Glass for what you do: a floating bar of controls over content. Its controls are plain (`ghost`): never glass on
 * glass, never glass on content. `capsule` hugs a row of icon buttons, one even 2-point inset around them; `pill` is a
 * single line (a field), 4 points in. */
export function GlassBar(props: { children: JSX.Element; shape: "capsule" | "pill" | "panel"; class?: string; testID?: string }) {
  const shape = () => (props.shape === "capsule" ? "rounded-full p-0.5 gap-0.5" : props.shape === "pill" ? "rounded-full p-1 gap-1" : `${panelRadius} p-1 gap-1`);
  return (
    <View class={`flex-row items-center ${shape()} ${glassFill} ${props.class ?? ""}`} style={[continuous, glass()]} testID={props.testID}>
      {props.children}
    </View>
  );
}

/**
 * The soft scroll edge under a floating toolbar (macOS 26): no bar, no rule. The page's own paper rises behind the
 * toolbar's words and glass and fades out over `fade` points below it, so what scrolls under them dissolves into
 * the page instead of being cut at a line, and the title never competes with the text beneath it. Paper on paper, it
 * shows as no shape of its own; it appears once something is under it (`visible`).
 *
 * A fade rather than a blur: NSH draws a masked backdrop blur on macOS with almost no strength, and an unmasked one
 * is the system material, whose foot is a hard edge again.
 */
export function ScrollEdge(props: {
  /** The toolbar's height: the paper is solid over most of it. */
  height: number;
  /** Something is read at the toolbar's foot too (a line of text): the paper is solid down to it. */
  solid?: boolean;
  /** How far past the toolbar the fade runs out. */
  fade?: number;
  /** `bottom`: under what floats at the foot of the page (a composer), the fade rising above it. */
  edge?: "top" | "bottom";
  visible: boolean;
}) {
  const fade = () => props.fade ?? 24;
  // Solid under the title's row, nearly so at the toolbar's foot, then easing out to nothing.
  const mask = () =>
    `linear-gradient(${props.edge === "bottom" ? "to top" : "to bottom"}, rgb(0 0 0 / 1) 0px, rgb(0 0 0 / 1) ${Math.round(props.height * (props.solid ? 1 : 0.7))}px, rgb(0 0 0 / 0.85) ${props.height}px, rgb(0 0 0 / 0.3) ${props.height + Math.round(fade() * 0.55)}px, rgb(0 0 0 / 0) ${props.height + fade()}px)`;
  return (
    <View
      accessibilityElementsHidden
      class={`absolute ${props.edge === "bottom" ? "bottom-0" : "top-0"} right-0 left-0 bg-background transition-opacity duration-180 ease-settle motion-reduce:transition-none ${props.visible ? "opacity-100" : "opacity-0"}`}
      style={{ height: props.height + fade(), pointerEvents: "none", maskImage: mask() }}
    />
  );
}
