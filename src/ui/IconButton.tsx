// Buttons the library has the behavior and the look of, with what the app adds: an icon of its own set and the name every
// icon button shows in a tooltip (`IconButton`), and Liquid Glass for what floats over content.

import { createMotion, effect, signal, untracked, View, type ViewRef } from "nsh";
import { Button, Kbd, type Size as ControlSize, Tooltip } from "nsh-ui";
import { Icon, type IconName, type IconTone } from "./Icon";
import { glass, glassFill, liquidGlass } from "./glass";
import { duration, ease, scale } from "./motion";
import { pointer } from "./size";

/** `glass`: floating over content (a toolbar's, a bar's), on Liquid Glass; `glassProminent`: the one commit among floating
 * controls, on glass tinted with the accent. The others are the library's. */
export type IconButtonVariant = "ghost" | "default" | "secondary" | "glass" | "glassProminent";

/** An icon button is a step smaller than a button with words beside a pointer, where rows and toolbars are dense. Under a
 * finger the usual one is 44 points: they stand side by side in bars, where a press past an edge is the next one's. */
const sizes: Record<"sm" | "md" | "lg", ControlSize> = pointer ? { sm: "xs", md: "sm", lg: "md" } : { sm: "sm", md: "md", lg: "lg" };
const glyphs = pointer ? { sm: 14, md: 16, lg: 16 } : { sm: 16, md: 20, lg: 22 };

const tones: Record<IconButtonVariant, IconTone> = { ghost: "muted", default: "onPrimary", secondary: "default", glass: "default", glassProminent: "onPrimary" };

/** The app's tooltip, for an element's `tooltip` prop: `tooltip={hint("Pin")}`. A `shortcut` (as `keymap.label` writes it)
 * follows the words. Phones show none, so it never carries what a touch user needs. */
export function hint(text: string, placement: "top" | "bottom" | "left" | "right" = "bottom", shortcut?: string) {
  return (
    <Tooltip placement={placement}>
      {text}
      {shortcut ? <Kbd>{shortcut}</Kbd> : null}
    </Tooltip>
  );
}

/** The motion of a button's glyph as another takes its place (Copy's check): it grows in over `base`. Made at the first
 * change, since most buttons keep the glyph they have. */
function glyphSwap(icon: () => IconName) {
  const motion = signal<ReturnType<typeof createMotion> | undefined>(undefined);
  let shown: IconName | undefined;
  effect(() => {
    const next = icon();
    const changed = shown !== undefined && shown !== next;
    shown = next;
    if (!changed) return;
    untracked(() => {
      if (!motion()) motion.set(createMotion());
      void motion()!.play({ keyframes: { opacity: [0, 1], scale: [scale.glyph, 1] }, duration: duration.base, easing: ease.settle });
    });
  });
  return () => motion()?.style;
}

export interface IconButtonProps {
  icon: IconName;
  /** What it does, for screen readers and its tooltip. */
  label: string;
  variant?: IconButtonVariant;
  size?: "sm" | "md" | "lg";
  tone?: IconTone;
  disabled?: boolean;
  /** It stays on: its glyph takes the accent. */
  selected?: boolean;
  loading?: boolean;
  /** A shortcut the tooltip shows, as `keymap.label` writes it. */
  shortcut?: string;
  /** No tooltip (its meaning is obvious, or a menu shows it). */
  tooltip?: boolean;
  /** Whether Tab stops at it; `false` for a command the keyboard reaches by its shortcut. */
  focusable?: boolean;
  testID?: string;
  /** Layout only: margins, alignment. */
  class?: string;
  onPress?: () => void;
  ref?: (button: ViewRef) => void;
}

/** A round button showing one icon of the app's, with its name in a tooltip on the desktops. */
export function IconButton(props: IconButtonProps) {
  const swap = glyphSwap(() => props.icon);
  // A prominent commit with nothing to commit steps back to plain glass: never a blue that reads as ready.
  const variant = () => (props.variant === "glassProminent" && props.disabled && !props.loading ? "glass" : (props.variant ?? "ghost"));
  const onGlass = () => variant() === "glass" || variant() === "glassProminent";
  const fill = () => (variant() === "glassProminent" && !liquidGlass ? "bg-primary" : variant() === "glass" ? `bg-transparent ${glassFill}` : onGlass() ? "bg-transparent" : "");
  return (
    <Button
      ref={props.ref}
      variant={onGlass() ? "ghost" : (variant() as "ghost" | "default" | "secondary")}
      size={sizes[props.size ?? "md"]}
      iconOnly
      loading={props.loading}
      disabled={props.disabled}
      selected={props.selected}
      accessibilityLabel={props.label}
      focusable={props.focusable}
      tooltip={pointer && props.tooltip !== false ? hint(props.label, "bottom", props.shortcut) : undefined}
      onPress={() => props.onPress?.()}
      testID={props.testID}
      style={onGlass() ? glass({ prominent: variant() === "glassProminent", interactive: true }) : undefined}
      class={`${fill()} ${pointer || (props.size ?? "md") !== "md" ? "" : "size-11"} ${props.class ?? ""}`}
    >
      <View style={swap()}>
        <Icon name={props.icon} size={glyphs[props.size ?? "md"]} tone={props.tone ?? (props.selected ? "primary" : tones[variant()])} />
      </View>
    </Button>
  );
}
