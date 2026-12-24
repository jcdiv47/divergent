// Surfaces and small parts: `Card`, `ListRow`, `SectionHeader`, `Chip`, `Badge`, `Avatar`, `Separator`.

import { type JSX, Scroll, Text, View } from "nsh";
import type { IOSProps } from "nsh/types";
import { Avatar as BaseAvatar, Button as BaseButton } from "nsh/base";
import { IconButtonShapeContext } from "./Button";
import { Icon, type IconName, type IconTone } from "./Icon";
import { glass, glassFill, type GlassKind, liquidGlass } from "./glass";
import { transition } from "./motion";
import { pointer } from "./size";

/** Paper for what someone wrote: a card with a hairline edge and continuous corners. With `onPress` it is a press
 * target that settles to 0.98 and washes on hover; `selected` gives it the primary edge; `elevated` (an open or
 * focused card) lifts it off the page with a soft shadow, its edge and shadow easing in. */
export function Card(props: {
  children: JSX.Element;
  onPress?: () => void;
  selected?: boolean;
  /** Lifted off the page: an open or focused card. */
  elevated?: boolean;
  /** A phone's inset-grouped list (Settings, Tags): iOS 26's rounder grouped corners, flat and borderless. */
  grouped?: boolean;
  accessibilityLabel?: string;
  testID?: string;
  class?: string;
}) {
  const surface = () =>
    // A hairline a shade softer than a rule, and a whisper of shadow: paper resting on paper, not a wireframe box.
    `group ${props.grouped ? "rounded-(--radius-grouped)" : "rounded-(--radius-card)"} border bg-card ${props.grouped ? "border-transparent" : props.selected ? "border-primary/65" : "border-card-border"} ${props.grouped ? "" : props.elevated ? "shadow-md shadow-shadow" : "shadow-xs shadow-shadow/60"} ${props.class ?? ""}`;
  if (!props.onPress) {
    return (
      <View
        class={`${surface()} ${props.elevated !== undefined ? "transition duration-240 ease-settle motion-reduce:transition-none" : ""}`}
        style={continuous}
        testID={props.testID}
      >
        {props.children}
      </View>
    );
  }
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.selected}
      accessibilityLabel={props.accessibilityLabel}
      testID={props.testID}
      style={continuous}
      class={`${surface()} ${transition.press} hover:bg-card-hover active:scale-98 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring`}
    >
      {props.children}
    </BaseButton>
  );
}

const continuous = { borderCurve: "continuous" } as const;

/** Content that is itself the button (a suggestion, a tile's head, a card that opens something): one press feedback and
 * focus ring for all of them. `class` is its layout and surface. */
export function Pressable(props: { label: string; hint?: string; onPress: () => void; children: JSX.Element; role?: "button" | "link"; /** The one of its kind that shows now. */ selected?: boolean; testID?: string; class?: string }) {
  return (
    <BaseButton
      onPress={props.onPress}
      role={props.role}
      selected={props.selected}
      accessibilityLabel={props.label}
      accessibilityHint={props.hint}
      testID={props.testID}
      style={continuous}
      class={`${transition.press} hover:opacity-85 active:opacity-70 active:scale-98 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring ${props.class ?? ""}`}
    >
      {props.children}
    </BaseButton>
  );
}

/** A row that opens something or changes a setting: an icon in a fixed slot, a label (and a value), a trailing
 * chevron or accessory. Rows wash on hover and deepen when pressed; they do not scale. */
export function ListRow(props: {
  label: string;
  icon?: IconName;
  /** The icon's tint at rest (muted by default): a tag's Memos Blue. */
  iconTone?: "primary";
  /** In place of the icon: an avatar. */
  leading?: JSX.Element;
  /** A value or count at the trailing edge, muted. */
  detail?: string;
  /** Leads to another page: a chevron at the end. */
  chevron?: boolean;
  /** A second line under the label, muted (a server under a name). */
  subtitle?: string;
  /** The current destination (a sidebar): washed in the primary color. */
  selected?: boolean;
  /** A desktop sidebar's row: 28 points and 13-point text, as macOS source lists. */
  dense?: boolean;
  /** The chosen one of a set of options that is not a destination (a sidebar's Space): its icon and a trailing check
   * in the primary color, no wash, so it never competes with the current destination. */
  checked?: boolean;
  destructive?: boolean;
  /** The label alone, centered (iOS Settings' Sign Out). */
  centered?: boolean;
  accessory?: JSX.Element;
  onPress?: () => void;
  testID?: string;
  class?: string;
}) {
  const content = (
    <>
      {props.leading}
      <If when={props.icon && !props.leading}>
        <View class={`items-center justify-center ${pointer ? "w-4" : "w-6"}`}>
          <Icon
            name={props.icon!}
            size={pointer ? (props.dense ? 15 : 16) : 18}
            tone={props.destructive ? "destructive" : props.selected || props.checked ? "primary" : (props.iconTone ?? "muted")}
          />
        </View>
      </If>
      <View class="flex-1 min-w-0">
        <Text
          class={`truncate ${props.centered ? "text-center" : ""} ${pointer ? "text-[13px]" : "text-base"} ${props.subtitle ? "font-medium" : ""} ${
            props.destructive ? "text-destructive" : "text-foreground"
          }`}
        >
          {props.label}
        </Text>
        <If when={props.subtitle}>
          <Text class="truncate text-xs text-muted-foreground">{props.subtitle}</Text>
        </If>
      </View>
      <If when={props.detail}>
        {/* A phone's value reads at the row's size, as iOS lists set it; the desktop's is quieter. */}
        <Text class={`text-muted-foreground tabular-nums ${pointer ? "text-xs" : "text-base"}`}>{props.detail}</Text>
      </If>
      <If when={props.checked}>
        <Icon name="check" size={pointer ? 14 : 16} tone="primary" />
      </If>
      {props.accessory}
      <If when={props.chevron}>
        <Icon name="chevron-right" size={pointer ? 14 : 16} tone="faint" />
      </If>
    </>
  );
  const box = `flex-row items-center gap-2.5 rounded-(--radius) ${pointer ? (props.dense ? "min-h-7 px-2" : "min-h-8 px-2") : "min-h-11 px-3"} ${props.class ?? ""}`;
  if (!props.onPress) return <View class={box}>{content}</View>;
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.selected || props.checked}
      accessibilityLabel={[props.label, props.subtitle, props.detail].filter(Boolean).join(", ")}
      testID={props.testID}
      // The current destination: a neutral fill with its icon in the accent color (macOS 26's source lists), kept under
      // the pointer so the row just pressed still reads as chosen.
      class={`${box} ${transition.wash} hover:bg-hover active:bg-pressed ${props.selected ? "bg-selection hover:bg-selection-hover active:bg-pressed" : ""} focus-visible:outline-2 focus-visible:outline-ring`}
    >
      {content}
    </BaseButton>
  );
}

/** A button that opens a menu choosing what a list shows (the sidebar's Space): its mark, its name, and up-and-down
 * chevrons, as macOS's pop-up scope buttons. Pass it as a `Menu`'s trigger. */
export function ScopeButton(props: { label: string; leading: JSX.Element; accessibilityLabel?: string; testID?: string; class?: string }) {
  return (
    <BaseButton
      hasPopup
      accessibilityLabel={props.accessibilityLabel ?? props.label}
      testID={props.testID}
      style={continuous}
      // A source list's row that opens a menu: borderless at rest like the rows under it, its chevrons saying it opens;
      // washed under the pointer and while its menu is open.
      class={`flex-row items-center gap-2.5 rounded-(--radius-inner) ${pointer ? "min-h-8 px-2" : "min-h-11 px-3"} ${transition.wash} hover:bg-hover active:bg-pressed aria-expanded:bg-selection focus-visible:outline-2 focus-visible:outline-ring ${props.class ?? ""}`}
    >
      <View class={`items-center justify-center ${pointer ? "w-4" : "w-6"}`}>{props.leading}</View>
      <Text class={`flex-1 truncate font-semibold text-foreground ${pointer ? "text-[13px]" : "text-base"}`}>{props.label}</Text>
      <Icon name="chevrons-up-down" size={pointer ? 13 : 16} tone="faint" />
    </BaseButton>
  );
}

/** A heading over a group of rows or cards, with an optional trailing action. */
export function SectionHeader(props: { title: string; trailing?: JSX.Element; class?: string }) {
  return (
    <View class={`flex-row items-center justify-between gap-2 ${props.class ?? ""}`}>
      {/* macOS 26's sidebar and settings group titles: small, bold, quiet, in sentence case. */}
      <Text role="header" class={`font-semibold text-muted-foreground ${pointer ? "text-xs" : "text-[13px]"}`}>
        {props.title}
      </Text>
      {props.trailing}
    </View>
  );
}

/** A tag, in the primary color on its wash. Pressable when it filters. */
export function Chip(props: {
  label: string;
  selected?: boolean;
  onPress?: () => void;
  /** `md`: in larger reading text (the open memo), a step up so it sits on the line. */
  size?: "sm" | "md";
  testID?: string;
}) {
  const md = () => props.size === "md";
  const text = <Text class={`font-medium text-primary ${md() ? (pointer ? "text-[13px]" : "text-[14px]") : pointer ? "text-[12px]" : "text-[13px]"}`}>{props.label}</Text>;
  // A slim label that sits in running text without boxing it in: the tight radius of tags, not a pill.
  const box = `flex-row items-center rounded-(--radius-tight) ${md() ? "px-1.5 py-px" : "px-1.5 py-px"}`;
  if (!props.onPress) return <View class={`${box} bg-primary-wash`}>{text}</View>;
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.selected}
      accessibilityLabel={`Tag ${props.label}`}
      testID={props.testID}
      hitSlop={pointer ? undefined : 8}
      class={`${box} bg-primary-wash ${transition.press} hover:bg-primary-wash-strong active:scale-95 motion-reduce:active:scale-100 selected:bg-primary-wash-strong focus-visible:outline-2 focus-visible:outline-ring`}
    >
      {text}
    </BaseButton>
  );
}

/** What a list shows of all it holds, one kind at a time: a row of capsules, the chosen one in ink, which scrolls sideways
 * to the page's edges when a language or a text size needs more than its width. */
export function Filters<T extends string>(props: { label: string; options: { value: T; label: string }[]; value: T; onChange: (value: T) => void; testID?: string }) {
  return (
    <Scroll horizontal scrollbar={false} accessibilityLabel={props.label} class={pointer ? "" : "-mx-4"} contentClass={`flex-row gap-2 ${pointer ? "" : "px-4"}`} testID={props.testID}>
      <Each of={props.options} key={(o) => o.value}>
        {(option) => {
          const chosen = () => props.value === option().value;
          return (
            <BaseButton
              onPress={() => props.onChange(option().value)}
              selected={chosen()}
              accessibilityLabel={option().label}
              testID={props.testID && `${props.testID}-${option().value}`}
              hitSlop={pointer ? undefined : 5}
              class={`items-center justify-center rounded-full ${pointer ? "min-h-7 px-3" : "min-h-9 px-3.5"} ${chosen() ? "bg-foreground" : "bg-fill hover:bg-hover"} ${transition.press} active:scale-97 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ring`}
            >
              <Text class={`font-medium ${pointer ? "text-[13px]" : "text-[15px]"} ${chosen() ? "text-background" : "text-foreground"}`}>{option().label}</Text>
            </BaseButton>
          );
        }}
      </Each>
    </Scroll>
  );
}

/** One of a few scopes, side by side (the phone's Spaces over the timeline, Search's quick filters): a capsule a
 * finger finds. On iOS 26+ Liquid Glass, non-tag pills use interactive Liquid Glass (tinted in primary when chosen);
 * elsewhere a flat fill stands in. Choosing changes fill and color, never size, so the row never reflows. */
export function Pill(props: { label: string; leading?: JSX.Element; selected?: boolean; /** A tag: Memos Blue on its wash, as tags are everywhere. */ tone?: "tag"; onPress: () => void; testID?: string }) {
  const isGlass = () => !pointer && liquidGlass && props.tone !== "tag";
  const pillStyle = () =>
    isGlass()
      ? props.selected
        ? glass("regular", "primary-solid", true)
        : glass("regular", undefined, true)
      : continuous;
  const surface = () => {
    if (isGlass()) return "";
    if (props.selected) return "bg-primary-solid";
    if (props.tone === "tag") return "bg-primary-wash active:bg-primary-wash-strong";
    return "border border-card-border bg-card active:bg-well";
  };
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.selected}
      accessibilityLabel={props.label}
      testID={props.testID}
      hitSlop={6}
      style={pillStyle()}
      class={`min-h-9 flex-row items-center gap-1.5 rounded-full px-3.5 ${transition.press} active:scale-97 motion-reduce:active:scale-100 ${surface()} focus-visible:outline-2 focus-visible:outline-ring`}
    >
      {props.leading}
      <Text class={`text-sm font-medium ${props.selected ? "text-primary-solid-foreground" : props.tone === "tag" ? "text-primary" : "text-foreground"}`}>{props.label}</Text>
    </BaseButton>
  );
}

/** A reaction: its emoji and how many left it, the user's own on Memos Blue's wash. Pressable where it toggles (an open
 * memo); a quiet label on a card. Its count changes in place (`tabular-nums`), never its size. */
export function ReactionChip(props: { emoji: string; count: number; mine?: boolean; onPress?: () => void; testID?: string }) {
  const label = () => `${props.emoji} ${props.count}${props.mine ? ", yours" : ""}`;
  const box = () =>
    `flex-row items-center gap-1 rounded-full border ${pointer ? "h-6 px-2" : "h-7 px-2.5"} ${
      props.mine ? "border-primary/35 bg-primary-wash" : "border-card-border bg-well"
    }`;
  const content = (
    <>
      <Text accessibilityElementsHidden class={`leading-none ${pointer ? "text-[13px]" : "text-[15px]"}`}>{props.emoji}</Text>
      <Text class={`tabular-nums font-medium ${pointer ? "text-xs" : "text-[13px]"} ${props.mine ? "text-primary" : "text-muted-foreground"}`}>{String(props.count)}</Text>
    </>
  );
  if (!props.onPress)
    return (
      <View accessibilityLabel={label()} class={box()}>
        {content}
      </View>
    );
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.mine}
      accessibilityLabel={label()}
      testID={props.testID}
      hitSlop={pointer ? undefined : 6}
      class={`${box()} ${transition.press} hover:bg-hover active:scale-95 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-ring`}
    >
      {content}
    </BaseButton>
  );
}

/** One emoji choice inside a reaction picker: a round target that washes on hover and press, highlighted on Memos
 * Blue's wash when the user has already left it. */
export function ReactionOption(props: { emoji: string; mine?: boolean; onPress: () => void; testID?: string }) {
  return (
    <BaseButton
      onPress={props.onPress}
      selected={props.mine}
      accessibilityLabel={`${props.emoji}${props.mine ? ", yours" : ""}`}
      testID={props.testID}
      class={`items-center justify-center rounded-full border ${pointer ? "size-8" : "size-10"} ${
        props.mine ? "border-primary/35 bg-primary-wash" : "border-transparent"
      } ${transition.press} hover:bg-hover active:bg-pressed active:scale-90 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-ring`}
    >
      <Text accessibilityElementsHidden class={`leading-none ${pointer ? "text-[18px]" : "text-[22px]"}`}>
        {props.emoji}
      </Text>
    </BaseButton>
  );
}

export type BadgeTone = "neutral" | "primary" | "success" | "warning" | "danger";

const badges: Record<BadgeTone, { box: string; text: string; icon: IconTone }> = {
  neutral: { box: "bg-well", text: "text-muted-foreground", icon: "muted" },
  primary: { box: "bg-primary-wash", text: "text-accent-foreground", icon: "primary" },
  success: { box: "bg-success/15", text: "text-success-foreground", icon: "success" },
  warning: { box: "bg-warning/20", text: "text-warning-foreground", icon: "warning" },
  danger: { box: "bg-destructive-wash", text: "text-danger-foreground", icon: "destructive" },
};

/** A short state beside a title (Pinned, Archived): neutral unless it means something. It never wraps or shrinks: the
 * words beside it do. */
export function Badge(props: { label: string; icon?: IconName; tone?: BadgeTone }) {
  const look = () => badges[props.tone ?? "neutral"];
  return (
    <View class={`shrink-0 flex-row items-center gap-1 rounded-full px-2 py-0.5 transition-colors duration-180 motion-reduce:transition-none ${look().box}`}>
      <If when={props.icon}>
        <Icon name={props.icon!} size={12} tone={look().icon} />
      </If>
      <Text class={`text-xs font-medium ${look().text}`}>{props.label}</Text>
    </View>
  );
}

/** One letter for a single name, the first two words' for more. */
function initials(name: string): string {
  const words = name.trim().split(/[\s._-]+/).filter(Boolean);
  if (words.length === 0) return "?";
  const first = (w: string) => Array.from(w)[0] ?? "";
  return (words.length === 1 ? first(words[0]) : first(words[0]) + first(words[1])).toUpperCase();
}

/** A person: their picture, or their initials on the primary wash. */
export function Avatar(props: { name: string; src?: string | null; size?: "xs" | "sm" | "md" | "lg" }) {
  const size = () => ({ xs: "size-[18px]", sm: "size-6", md: "size-8", lg: "size-12" })[props.size ?? "md"];
  const text = () => ({ xs: "text-[9px]", sm: "text-xs", md: "text-xs", lg: "text-base" })[props.size ?? "md"];
  return (
    <BaseAvatar
      name={props.name}
      src={props.src ?? null}
      class={`overflow-hidden rounded-full ${size()}`}
      imageClass="size-full transition-opacity duration-240 ease-move motion-reduce:transition-none"
      fallbackClass={`items-center justify-center bg-primary-wash-strong`}
      // A single name gives one letter, as Contacts draws it ("mira" is "M", not "MI"); two words give two.
      fallback={<Text class={`${text()} font-semibold text-primary`}>{initials(props.name)}</Text>}
    />
  );
}

/** A hairline between regions; the region's owner draws it once. */
export function Separator(props: { vertical?: boolean; /** Between rows inside a card: quieter than the card's own edge. */ quiet?: boolean; class?: string }) {
  return <View accessibilityElementsHidden class={`${props.vertical ? "w-px self-stretch" : "h-px"} ${props.quiet ? "bg-card-border" : "bg-border"} ${props.class ?? ""}`} />;
}

/** Glass for what you do: a floating bar of controls over content (the phone's capture bar, a toolbar's group of
 * buttons). Apple's Liquid Glass on iOS and macOS 26, a blurred translucent card elsewhere. Its controls are plain
 * (`ghost`, `prompt`, a `primary` commit): never glass on glass, never glass on content. `capsule` hugs a row of
 * icon buttons (a toolbar group); `panel` is a bar with room for a field. */
export function GlassBar(props: {
  children: JSX.Element;
  shape?: "panel" | "capsule" | "pill";
  /** `clear` over rich media (the lightbox); `regular` elsewhere. */
  kind?: GlassKind;
  /** Interactive glass for bars that act as a single pressable control (Search trigger). */
  interactive?: boolean;
  ios?: IOSProps;
  class?: string;
  testID?: string;
}) {
  // A capsule's round buttons sit concentric with its ends: one even 2-point inset, and the same gap between them. A
  // pill is a single line (a field and its round button) whose ends are round too, the button concentric at 4 points.
  const shape = () =>
    props.shape === "capsule" ? "rounded-full p-0.5 gap-0.5" : props.shape === "pill" ? "rounded-full p-1 gap-1" : "rounded-(--radius-panel) p-1 gap-1";
  return (
    <View
      class={`flex-row items-center ${shape()} ${glassFill} ${props.class ?? ""}`}
      style={[{ borderCurve: "continuous" }, glass(props.kind ?? "regular", undefined, props.interactive)]}
      ios={props.ios}
      testID={props.testID}
    >
      {/* A capsule is round: so are the buttons in it, concentric with its ends. */}
      <IconButtonShapeContext.Provider value={props.shape === "capsule" || props.shape === "pill" ? "round" : "square"}>{props.children}</IconButtonShapeContext.Provider>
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
  /** How far past the toolbar the fade runs out. */
  fade?: number;
  /** `bottom`: under what floats at the foot of the page (a composer), the fade rising above it. */
  edge?: "top" | "bottom";
  /** The page's own ground, which the fade is made of. */
  ground?: "background" | "grouped";
  visible: boolean;
  class?: string;
}) {
  const fade = () => props.fade ?? 24;
  // Solid under the title's row, nearly so at the toolbar's foot, then easing out to nothing.
  const mask = () =>
    `linear-gradient(${props.edge === "bottom" ? "to top" : "to bottom"}, rgb(0 0 0 / 1) 0px, rgb(0 0 0 / 1) ${Math.round(props.height * 0.7)}px, rgb(0 0 0 / 0.85) ${props.height}px, rgb(0 0 0 / 0.3) ${props.height + Math.round(fade() * 0.55)}px, rgb(0 0 0 / 0) ${props.height + fade()}px)`;
  return (
    <View
      accessibilityElementsHidden
      class={`absolute ${props.edge === "bottom" ? "bottom-0" : "top-0"} right-0 left-0 ${props.ground === "grouped" ? "bg-grouped" : "bg-background"} transition-opacity duration-180 ease-settle motion-reduce:transition-none ${
        props.visible ? "opacity-100" : "opacity-0"
      } ${props.class ?? ""}`}
      style={{ height: props.height + fade(), pointerEvents: "none", maskImage: mask() }}
    />
  );
}

/** A floating panel of glass (the desktop's sidebar): its rows sit on the material. */
export function GlassPanel(props: { children: JSX.Element; class?: string; accessibilityLabel?: string }) {
  return (
    <View
      class={`rounded-(--radius-panel) ${glassFill} ${props.class ?? ""}`}
      style={[{ borderCurve: "continuous" }, glass()]}
      accessibilityLabel={props.accessibilityLabel}
    >
      {props.children}
    </View>
  );
}
