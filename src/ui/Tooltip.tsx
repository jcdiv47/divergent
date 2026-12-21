import { Text, View } from "nsh";
import { Tooltip as BaseTooltip } from "nsh/base";
import { tooltipMotion } from "./motion";

/** The app's tooltip bubble, for an element's `tooltip` prop: `tooltip={hint("Pin")}`. Shown on the desktops when the
 * pointer rests on the element or the keyboard focuses it; phones show none, so it never carries what a touch user
 * needs. A `shortcut` (as `keymap.label` writes it) follows the label, quieter, as the menu bar shows one. */
export function hint(text: string, placement: "top" | "bottom" | "left" | "right" = "bottom", shortcut?: string) {
  return (
    <BaseTooltip
      placement={placement}
      offset={6}
      // A beat of intent before the first one; the system then shows its neighbours at once as the pointer moves on.
      delay={400}
      style={{ borderCurve: "continuous" }}
      class={`rounded-(--radius-tight) border border-popover-border bg-popover px-2 py-1 shadow-md shadow-shadow ${tooltipMotion.base}`}
      startingClass={tooltipMotion.starting}
      endingClass={tooltipMotion.ending}
    >
      <View class="flex-row items-baseline gap-2">
        <Text class="text-xs text-popover-foreground">{text}</Text>
        {shortcut ? <Text class="text-xs text-muted-foreground tabular-nums">{shortcut}</Text> : null}
      </View>
    </BaseTooltip>
  );
}
