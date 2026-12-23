import { Image } from "nsh";
import { icons, type IconName } from "./icons";

export type { IconName };

/** What an icon's color means. */
export type IconTone = "default" | "muted" | "faint" | "primary" | "success" | "warning" | "destructive" | "onPrimary" | "onSolid" | "onDestructive" | "inverse" | "inverseInk";

const tints: Record<IconTone, string> = {
  default: "tint-foreground",
  muted: "tint-muted-foreground",
  faint: "tint-faint",
  primary: "tint-primary",
  /** States: done or connected, and waiting on you. */
  success: "tint-success",
  warning: "tint-warning",
  destructive: "tint-destructive",
  onPrimary: "tint-primary-foreground",
  /** On a filled commit (`primary-solid`): white in both appearances, as AppKit's accent buttons. */
  onSolid: "tint-primary-solid-foreground",
  onDestructive: "tint-destructive-foreground",
  /** On the lightbox's dark ground, in either appearance. */
  inverse: "tint-lightbox-foreground",
  /** On an ink-colored fill (the remove button's dot): the paper's color. */
  inverseInk: "tint-background",
};

/**
 * One of the app's Lucide icons, `size` points square (16 by default), tinted by `tone`. Decorative unless it has
 * a `label`: an icon beside its words is hidden from screen readers; an icon standing alone in a control takes its
 * name from the control (`IconButton`'s `label`).
 */
export function Icon(props: { name: IconName; size?: number; tone?: IconTone; label?: string; class?: string }) {
  return (
    <Image
      src={icons[props.name]}
      accessibilityLabel={props.label}
      accessibilityElementsHidden={!props.label}
      class={`${tints[props.tone ?? "default"]} ${props.class ?? ""}`}
      style={{ width: props.size ?? 16, height: props.size ?? 16, flexShrink: 0 }}
    />
  );
}
