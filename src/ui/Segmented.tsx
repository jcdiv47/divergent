import { createAnimatedValue, effect, reduceMotion, signal, Text, untracked, View } from "nsh";
import { Toggle, ToggleGroup } from "nsh/base";
import { Icon, type IconName } from "./Icon";
import { glass, liquidGlass } from "./glass";
import { haptics } from "./haptics";
import { spring } from "./motion";
import { pointer } from "./size";

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  /** What screen readers say, when the label is only a letter. */
  spoken?: string;
  icon?: IconName;
}

/**
 * A choice of a few equal options in one silhouette (Server / Token, Light / Dark / System). One selection fill, raised
 * off the well (lighter than it in both appearances), springs to the chosen segment (`spring.snappy`, critically damped
 * and interruptible: rapid changes carry their momentum and reverse without a stutter; it jumps with reduced motion).
 * The arrow keys move between
 * segments; Space or Return chooses.
 */
export function Segmented<T extends string>(props: {
  options: SegmentedOption<T>[];
  value: T;
  onChange: (value: T) => void;
  /** What the choice is about, for screen readers. */
  label: string;
  /** `deep`: standing on the grouped page's deeper paper, the track takes its own tone so it shows there, the raised
   * selection still above it in both appearances. */
  track?: "deep";
  class?: string;
}) {
  const width = signal(0);
  const x = createAnimatedValue(0);
  const count = () => Math.max(1, props.options.length);
  const indexOf = (value: T) => Math.max(0, props.options.findIndex((o) => o.value === value));
  // The track's inset around the fill: 2 points on the desktop, 4 on phones (room for the fill's shadow).
  const inset = pointer ? 2 : 4;
  const segment = () => Math.max(0, width() - inset * 2) / count();
  // The fill follows the owner's value: it slides when the value changes, and jumps when the width does.
  let placedWidth = 0;
  effect(() => {
    const to = indexOf(props.value) * segment();
    const w = width();
    if (w !== placedWidth || untracked(reduceMotion)) {
      placedWidth = w;
      x.set(to);
    } else {
      void x.spring(to, spring.snappy);
    }
  });
  return (
    <ToggleGroup
      axis="horizontal"
      accessibilityLabel={props.label}
      onLayout={({ bounds }) => width.set(bounds.size.width)}
      style={{ borderCurve: "continuous" }}
      // iOS 26 draws segmented controls as capsules, the selection a capsule inside; the desktop keeps AppKit's corners.
      class={`flex-row ${pointer ? "rounded-(--radius) p-0.5" : "rounded-full p-1"} ${props.track === "deep" ? "bg-segmented-track" : "bg-well"} ${props.class ?? ""}`}
    >
      <View
        accessibilityElementsHidden
        // On iOS 26+ Liquid Glass, the sliding selection thumb is a luminous glass capsule; elsewhere a raised surface
        // with a hairline edge.
        class={`absolute ${pointer ? "top-0.5 bottom-0.5 left-0.5 rounded-(--radius-tight)" : "top-1 bottom-1 left-1 rounded-full"} ${!pointer && liquidGlass ? "" : "border border-border/40 bg-raised shadow-xs shadow-shadow"}`}
        style={[
          !pointer && liquidGlass ? glass("regular") : { borderCurve: "continuous" },
          { width: segment(), opacity: width() > 0 ? 1 : 0, transform: [{ translateX: x }] },
        ]}
      />
      <Each of={props.options} key={(o) => o.value}>
        {(option) => (
          <Toggle
            pressed={props.value === option().value}
            onChange={() => {
              if (props.value !== option().value) {
                haptics.selection();
                props.onChange(option().value);
              }
            }}
            accessibilityLabel={option().spoken ?? option().label}
            class={`group flex-1 flex-row items-center justify-center gap-1.5 ${pointer ? "rounded-(--radius-tight) min-h-7" : "rounded-full min-h-9"} px-3 focus-visible:outline-2 focus-visible:outline-ring`}
          >
            <If when={option().icon}>
              <Icon name={option().icon!} size={14} tone={props.value === option().value ? "default" : "muted"} />
            </If>
            <Text
              // One weight for both states: only the color changes, so a label never reflows as the selection moves.
              class={`truncate ${pointer ? "text-[13px]" : "text-sm"} font-medium transition-colors duration-180 motion-reduce:transition-none ${props.value === option().value ? "text-foreground" : "text-muted-foreground"}`}
            >
              {option().label}
            </Text>
          </Toggle>
        )}
      </Each>
    </ToggleGroup>
  );
}
