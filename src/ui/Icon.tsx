import { Image } from "nsh";
import { icons, type IconName } from "./icons";

export type { IconName };

/** What an icon's color means. */
export type IconTone = "default" | "muted" | "faint" | "primary" | "success" | "warning" | "destructive" | "onPrimary" | "onTile" | "inverseInk";

const tints: Record<IconTone, string> = {
  default: "tint-foreground",
  muted: "tint-muted-foreground",
  faint: "tint-faint",
  /** The accent as ink: it reads on the page in both appearances, where a button's fill is a step darker. */
  primary: "tint-link",
  /** States: done or connected, and waiting on you. */
  success: "tint-success",
  warning: "tint-warning",
  destructive: "tint-destructive",
  /** On a filled commit or your own bubble. */
  onPrimary: "tint-primary-foreground",
  /** On a tile's or an avatar's color: white in both appearances. */
  onTile: "tint-tile-foreground",
  /** On an ink-colored fill (the primary bot's star): the paper's color. */
  inverseInk: "tint-background",
};

/**
 * One of the app's Lucide icons, `size` points square (16 by default), tinted by `tone`: the family the library draws its
 * own few icons from. Decorative unless it has a `label`: an icon beside its words is hidden from screen readers; an icon
 * standing alone in a control takes its name from the control (`IconButton`'s `label`).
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
