import { context, createMotion, effect, signal, Text, untracked, View, type ViewRef } from "nsh";
import { Button as BaseButton } from "nsh/base";
import { Spinner } from "./feedback";
import { Icon, type IconName, type IconTone } from "./Icon";
import { glass, glassFill, type GlassKind, glassProminentFill, liquidGlass } from "./glass";
import { duration, ease, scale, transition } from "./motion";
import { dimensions, pointer, type Size, touchSlop } from "./size";
import { hint } from "./Tooltip";

/**
 * `primary`: the one default commit of a decision area (Save, Sign in). `secondary`: an ordinary visible action.
 * `ghost`: a quiet toolbar or inline action. `outline`: an action that needs an edge with less weight. `danger`: a
 * destructive action outside an alert. `prompt`: an invitation that reads like an empty field ("Capture a thought…")
 * and opens where the writing happens. `glass`: a control floating over content (a toolbar's, a bar's), on Liquid
 * Glass; `glassProminent`: the one commit among floating controls, on glass tinted with the primary color.
 */
export type ButtonVariant = "primary" | "secondary" | "ghost" | "outline" | "danger" | "prompt" | "glass" | "glassProminent" | "tinted";

const surfaces: Record<ButtonVariant, string> = {
  // A filled commit: AppKit's accent button, white on a saturated blue in both appearances.
  primary: "bg-primary-solid hover:bg-primary-solid-hover active:bg-primary-solid-active",
  secondary: "bg-well hover:bg-well-hover active:bg-well-active disabled:bg-well",
  ghost: "bg-transparent hover:bg-hover active:bg-pressed disabled:bg-transparent",
  outline: "border border-border bg-transparent hover:bg-hover active:bg-pressed disabled:bg-transparent",
  danger: "bg-destructive-wash hover:bg-destructive/15 active:bg-destructive/25 disabled:bg-destructive-wash",
  prompt: "justify-start bg-transparent hover:bg-hover active:bg-pressed disabled:bg-transparent",
  glass: `rounded-full ${glassFill} ${liquidGlass ? "" : "hover:bg-hover active:bg-pressed"}`,
  glassProminent: `rounded-full ${glassProminentFill} ${liquidGlass ? "" : "active:opacity-90"}`,
  // A suggestion to take (a date written out): the tag chips' wash and ink, quieter than a commit.
  tinted: "bg-primary-wash hover:bg-primary-wash-strong active:bg-primary-wash-strong disabled:bg-primary-wash",
};

/** The material of the glass variants (none for the others), with continuous (squircle) corners where the outline is a
 * rounded rectangle; a circle or a capsule is exact as it is. */
function surfaceStyle(variant: ButtonVariant, round = false, glassKind: GlassKind = "regular") {
  if (variant === "glass") return glass(glassKind, undefined, true);
  if (variant === "glassProminent") return glass(glassKind, "primary-solid", true);
  return round ? undefined : continuous;
}

const continuous = { borderCurve: "continuous" } as const;

/** The disabled look: a filled commit stays legible (it dims less, its fill and label intact); the rest fade back. */
function disabledLook(variant: ButtonVariant, icon = false) {
  if (variant === "glassProminent") return "disabled:opacity-60";
  // A commit with nothing to commit steps back to a neutral well (`Button` greys its label), rather than a dimmed blue.
  if (variant === "primary") return icon ? "disabled:bg-well/55" : "";
  return icon ? "disabled:opacity-40" : "disabled:opacity-50";
}

const labels: Record<ButtonVariant, string> = {
  primary: "text-primary-solid-foreground",
  secondary: "text-foreground",
  ghost: "text-foreground",
  outline: "text-foreground",
  danger: "text-destructive",
  prompt: "text-muted-foreground font-normal",
  glass: "text-foreground",
  glassProminent: "text-primary-solid-foreground",
  tinted: "text-primary",
};

const iconTones: Record<ButtonVariant, IconTone> = {
  primary: "onSolid",
  secondary: "default",
  ghost: "muted",
  outline: "default",
  danger: "destructive",
  prompt: "muted",
  glass: "default",
  glassProminent: "onSolid",
  tinted: "primary",
};

const focusRing = "focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring";

/** The shape of an icon button: `square` (the app's control radius) or `round`, where the button sits in something
 * round itself (a glass capsule, a pane's rounded corner), so its wash keeps the curve around it. */
export type IconButtonShape = "square" | "round";

/** The shape icon buttons take inside a surface: a glass capsule provides `round`. */
export const IconButtonShapeContext = context<IconButtonShape>("square");

export interface ButtonProps {
  label: string;
  variant?: ButtonVariant;
  /** Glass translucency for `glass` / `glassProminent`: `clear` over rich media/pictures. */
  glassKind?: GlassKind;
  size?: Size;
  /** An icon before the label. */
  icon?: IconName;
  /** Its action is running: a spinner replaces the icon, presses are refused, the size stays. */
  loading?: boolean;
  disabled?: boolean;
  /** Chosen, or what it opens is open. */
  selected?: boolean;
  /** For a menu's trigger: what it opens is shown. */
  expanded?: boolean;
  hasPopup?: boolean;
  accessibilityLabel?: string;
  accessibilityHint?: string;
  testID?: string;
  /** Layout only: width, flex, margins, alignment. */
  class?: string;
  onPress?: () => void;
}

/** The app's button: one press feedback, one focus ring and one disabled look everywhere. */
export function Button(props: ButtonProps) {
  const variant = () => props.variant ?? "secondary";
  const dims = () => dimensions(props.size);
  /** A disabled commit (Save with nothing to save, not while saving): a neutral well with a quiet label. */
  const idle = () => variant() === "primary" && !!props.disabled && !props.loading;
  return (
    <BaseButton
      onPress={() => {
        if (!props.loading) props.onPress?.();
      }}
      disabled={props.disabled}
      busy={props.loading}
      selected={props.selected}
      expanded={props.expanded}
      hasPopup={props.hasPopup}
      accessibilityLabel={props.accessibilityLabel ?? props.label}
      accessibilityHint={props.accessibilityHint}
      testID={props.testID}
      hitSlop={props.size === "sm" ? touchSlop : undefined}
      style={surfaceStyle(variant(), !pointer || variant() === "glass" || variant() === "glassProminent", props.glassKind)}
      class={`flex-row items-center justify-center ${pointer ? "rounded-(--radius)" : "rounded-full"} ${dims().box} ${idle() ? "bg-well/55" : surfaces[variant()]} ${transition.press} active:scale-97 motion-reduce:active:scale-100 ${disabledLook(variant())} ${focusRing} ${props.selected ? "bg-primary-wash" : ""} ${props.class ?? ""}`}
    >
      {/* A disabled commit's glyph recedes with its label: white on the faint well would vanish. */}
      <If when={props.loading} else={props.icon ? <Icon name={props.icon} size={dims().icon} tone={idle() ? "faint" : iconTones[variant()]} /> : null}>
        <Spinner size={dims().icon} tone={iconTones[variant()]} label={props.label} />
      </If>
      <Text
        // A label too long for a phone (or its text size) takes a second line inside the button; a desktop's is cut short.
        class={`shrink ${pointer ? "truncate" : "text-center line-clamp-2"} ${dims().text} font-medium ${idle() ? "text-faint/80" : props.selected ? "text-primary" : labels[variant()]}`}
      >
        {props.label}
      </Text>
    </BaseButton>
  );
}

export interface IconButtonProps {
  icon: IconName;
  /** What it does, for screen readers and its tooltip. */
  label: string;
  variant?: Exclude<ButtonVariant, "danger"> | "danger";
  /** Glass translucency for `glass` / `glassProminent`: `clear` over rich media/pictures. */
  glassKind?: GlassKind;
  size?: Size;
  tone?: IconTone;
  disabled?: boolean;
  selected?: boolean;
  expanded?: boolean;
  hasPopup?: boolean;
  loading?: boolean;
  /** A shortcut the tooltip shows, as `keymap.label` writes it. */
  shortcut?: string;
  /** No tooltip (its meaning is obvious, or a menu shows it). */
  tooltip?: boolean;
  /** Its outline; by default the surface's (`IconButtonShapeContext`), square elsewhere. */
  shape?: IconButtonShape;
  /** Whether Tab stops at it; `false` for a command the keyboard reaches by its shortcut. */
  focusable?: boolean;
  testID?: string;
  class?: string;
  onPress?: () => void;
  ref?: (button: ViewRef) => void;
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

/** A square (or round) button showing one icon, with a tooltip on the desktops. */
export function IconButton(props: IconButtonProps) {
  const swap = glyphSwap(() => props.icon);
  // A prominent commit with nothing to commit steps back to plain glass with a faint glyph: never a blue that reads
  // as ready.
  const receded = () => props.variant === "glassProminent" && !!props.disabled && !props.loading;
  const variant = () => (receded() ? "glass" : (props.variant ?? "ghost"));
  const dims = () => dimensions(props.size);
  const surfaceShape = IconButtonShapeContext();
  const radius = () => ((props.shape ?? surfaceShape) === "round" ? "rounded-full" : "rounded-(--radius)");
  return (
    <BaseButton
      ref={props.ref}
      onPress={() => {
        if (!props.loading) props.onPress?.();
      }}
      disabled={props.disabled}
      busy={props.loading}
      selected={props.selected}
      expanded={props.expanded}
      hasPopup={props.hasPopup}
      accessibilityLabel={props.label}
      focusable={props.focusable}
      testID={props.testID}
      hitSlop={touchSlop}
      tooltip={pointer && props.tooltip !== false ? hint(props.label, "bottom", props.shortcut) : undefined}
      style={surfaceStyle(variant(), (props.shape ?? surfaceShape) === "round" || variant() === "glass" || variant() === "glassProminent", props.glassKind)}
      class={`items-center justify-center ${radius()} ${dims().square} ${surfaces[variant()]} ${transition.press} active:scale-95 motion-reduce:active:scale-100 ${receded() ? "" : disabledLook(variant(), true)} ${focusRing} ${props.selected || props.expanded ? "bg-pressed" : ""} ${props.class ?? ""}`}
    >
      <If when={props.loading} else={<View style={swap()}><Icon name={props.icon} size={dims().icon} tone={props.tone ?? (props.selected ? "primary" : receded() ? "faint" : variant() === "primary" && props.disabled ? "faint" : iconTones[variant()])} /></View>}>
        <Spinner size={dims().icon} tone={props.tone ?? iconTones[variant()]} label={props.label} />
      </If>
    </BaseButton>
  );
}

/** A row of buttons that belong together (a dialog's footer). */
export function ButtonRow(props: { children: import("nsh").JSX.Element; class?: string }) {
  return <View class={`flex-row items-center justify-end gap-2 ${props.class ?? ""}`}>{props.children}</View>;
}
