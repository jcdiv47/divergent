// Menus: one popup surface and one row geometry for `Menu` (a trigger's drop-down) and `ContextMenu` (the object
// under the pointer or a held finger). Phones show both as sheets, by `nsh/base`.

import { type JSX, Text, View, type ViewRef } from "nsh";
import {
  Button as BaseButton,
  ContextMenu as BaseContextMenu,
  Menu as BaseMenu,
  MenuButton as BaseMenuButton,
  type MenuButtonItem,
  MenuItem as BaseMenuItem,
  MenuSeparator as BaseMenuSeparator,
  Popover as BasePopover,
} from "nsh/base";
import { BotAvatar, type Face } from "./BotAvatar";
import { Icon, type IconName } from "./Icon";
import { glass, glassHeaderFill, liquidGlass } from "./glass";
import { popupMotion, type PopupPlacement, popupStartingFor, transition } from "./motion";
import { dimensions, pointer } from "./size";

/** The surface every popup shares (menus, selects, popovers): Liquid Glass floating over the window, a solid popover
 * card where the system draws no glass. */
// Over Liquid Glass it keeps nearly all of a popover's fill and a hairline edge: the clear material alone lets the
// text under a menu show through its items, and a dark popup over a dark card needs its edge drawn.
export const popupSurface = `min-w-48 rounded-(--radius-inner) p-1.5 ${liquidGlass ? "border border-popover-border bg-popover/95 shadow-lg shadow-shadow/60" : "border border-popover-border bg-popover shadow-lg shadow-shadow"} ${popupMotion.base}`;
/** The surface of a popup shown as a sheet on phones: glass rounded at its top, clear of the home indicator, and of the
 * screen's edge where the system shows none. */
export const sheetSurface = `rounded-t-(--radius-panel) px-2 pt-3 pb-[calc(env(safe-area-inset-bottom)+12px)] ${liquidGlass ? "" : "bg-popover"}`;
/** The material of popups and sheets: Liquid Glass where the system draws it, with continuous (squircle) corners. */
export const popupMaterial = liquidGlass ? [{ borderCurve: "continuous" as const }, glass()] : { borderCurve: "continuous" as const };
const popupProps = {
  popupStartingClass: popupMotion.starting,
  popupEndingClass: popupMotion.ending,
  backdropClass: "bg-scrim",
} as const;

/** A drop-down of commands under its trigger (an `IconButton` or `Button` with `hasPopup`). */
export function Menu(props: {
  trigger: JSX.Element;
  children: JSX.Element;
  placement?: PopupPlacement;
  align?: "start" | "center" | "end";
  /** Layout only: the popup's width (a menu as wide as its trigger, the sidebar's Space switcher). */
  popupWidth?: string;
  onOpenChange?: (open: boolean) => void;
}) {
  return (
    <BaseMenu
      trigger={props.trigger}
      placement={props.placement}
      align={props.align ?? "end"}
      offset={4}
      popupClass={pointer ? `${popupSurface} ${props.popupWidth ?? ""}` : sheetSurface}
      popupStyle={popupMaterial}
      onOpenChange={({ open }) => props.onOpenChange?.(open)}
      {...popupProps}
      // It emerges from its trigger: a menu that opens upward rises out of it rather than dropping.
      popupStartingClass={popupStartingFor(props.placement ?? "bottom")}
    >
      {props.children}
    </BaseMenu>
  );
}

/** Content anchored to a trigger: a compact floating surface over the page, Liquid Glass where the system draws it,
 * flipping to the other side when only that one has room. */
export function Popover(props: {
  trigger: JSX.Element;
  children: JSX.Element;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  placement?: PopupPlacement;
  align?: "start" | "center" | "end";
  offset?: number;
  margin?: number;
  /** Extra classes for the floating box (padding, corner radius). */
  popupClass?: string;
}) {
  const placement = () => props.placement ?? "bottom";
  return (
    <BasePopover
      open={props.open}
      onOpenChange={({ open }) => props.onOpenChange?.(open)}
      trigger={props.trigger}
      placement={placement()}
      align={props.align ?? "start"}
      offset={props.offset ?? 6}
      margin={props.margin ?? 12}
      popupClass={`rounded-(--radius-panel) p-1.5 ${
        liquidGlass
          ? "border border-popover-border bg-popover/95 shadow-lg shadow-shadow/60"
          : "border border-popover-border bg-popover shadow-lg shadow-shadow"
      } ${popupMotion.base} ${props.popupClass ?? ""}`}
      popupStyle={popupMaterial}
      popupStartingClass={popupStartingFor(placement())}
      popupEndingClass={popupMotion.ending}
    >
      {props.children}
    </BasePopover>
  );
}

/** Commands for the object under the pointer (a right click) or a held finger. With `items`, phones show the
 * system's own menu instead (iOS: the object lifts over the blurred screen, the menu in Liquid Glass), reporting the
 * chosen item's id to `onSelect`; the children stay the menu of the desktops. */
export function ContextMenu(props: {
  trigger: JSX.Element;
  children: JSX.Element;
  disabled?: boolean;
  items?: MenuButtonItem[];
  onSelect?: (id: string) => void;
  /** Layout only: how the object sits in its parent. */
  class?: string;
}) {
  return (
    <BaseContextMenu
      class={props.class}
      trigger={props.trigger}
      disabled={props.disabled}
      items={pointer ? undefined : props.items}
      onSelect={(e: { id?: string }) => {
        if (e.id) props.onSelect?.(e.id);
      }}
      popupClass={pointer ? popupSurface : sheetSurface}
      popupStyle={popupMaterial}
      {...popupProps}
    >
      {props.children}
    </BaseContextMenu>
  );
}

/** One command of a menu: its icon in a fixed slot, its label, and its shortcut at the end. */
export function MenuItem(props: {
  label: string;
  icon?: IconName;
  shortcut?: string;
  destructive?: boolean;
  disabled?: boolean;
  checked?: boolean;
  /** In the icon's slot, in place of an icon (a Space's emoji). The check of a `checked` item then goes to the end,
   * as a `Select`'s does, so the labels stay in one column. */
  leading?: JSX.Element;
  /** A bot's avatar in the icon's slot; the check goes to the end, as with `leading`. */
  avatar?: Face;
  /** `avatar`: the icon takes an avatar's width, so its label lines up with items that have one. */
  lane?: "avatar";
  onSelect: () => void;
  testID?: string;
}) {
  const wide = () => props.avatar !== undefined || props.lane === "avatar";
  return (
    <BaseMenuItem
      onSelect={props.onSelect}
      destructive={props.destructive}
      disabled={props.disabled}
      checked={props.checked}
      accessibilityLabel={props.label}
      testID={props.testID}
      class={`group flex-row items-center gap-2 rounded-(--radius-tight) outline-none ${pointer ? "min-h-7 px-2" : "min-h-12 px-3"} hover:bg-hover focus-visible:bg-hover active:bg-pressed data-destructive:hover:bg-destructive-wash data-destructive:focus-visible:bg-destructive-wash disabled:opacity-50 transition-colors duration-120 motion-reduce:transition-none`}
    >
      <View class={`items-center justify-center ${wide() ? (pointer ? "w-5" : "w-7") : pointer ? "w-4" : "w-6"}`}>
        <If
          when={props.checked !== undefined && !props.leading && !props.avatar}
          else={props.avatar ? <BotAvatar {...props.avatar} size={pointer ? "xs" : "title"} /> : props.leading ?? (props.icon ? <Icon name={props.icon} size={pointer ? 14 : 20} tone={props.destructive ? "destructive" : "muted"} /> : null)}
        >
          <If when={props.checked}>
            <Icon name="check" size={pointer ? 14 : 20} tone="primary" />
          </If>
        </If>
      </View>
      <Text class={`flex-1 truncate ${pointer ? "text-[13px]" : "text-base"} ${props.destructive ? "text-destructive" : "text-popover-foreground"}`}>{props.label}</Text>
      <If when={(props.avatar || props.leading) && props.checked !== undefined}>
        <View class={`items-center justify-center ${pointer ? "w-4" : "w-6"}`}>
          <If when={props.checked}>
            <Icon name="check" size={pointer ? 14 : 20} tone="primary" />
          </If>
        </View>
      </If>
      <If when={pointer && props.shortcut}>
        <Text class="text-xs text-faint">{props.shortcut}</Text>
      </If>
    </BaseMenuItem>
  );
}

/** A line between groups of a menu. */
export function MenuSeparator() {
  return <BaseMenuSeparator class="mx-1.5 my-1 h-px bg-popover-border" />;
}

/** A title over a flat group of a menu's items; not an item itself. */
export function MenuLabel(props: { label: string }) {
  return (
    <Text role="header" class={`px-2 pt-1.5 pb-1 text-xs font-medium text-muted-foreground ${pointer ? "" : "px-3"}`}>
      {props.label}
    </Text>
  );
}

/** A button that opens the system's own menu: on iOS a `UIMenu` in Liquid Glass, with the system's motion, checks,
 * sections and destructive items (SF Symbols as icons); the platform's menu at the pointer on the desktops, which use
 * `Menu` instead. The chosen item's id goes to `onSelect`. */
export function SystemMenu(props: {
  items: MenuButtonItem[];
  onSelect: (id: string) => void;
  /** What the button does, for screen readers. */
  label: string;
  icon: IconName;
  /** The glyph's tint (muted by default; `default` on glass, where muted reads dim). */
  tone?: "default" | "faint";
  title?: string;
  testID?: string;
  /** Layout only: margins pulling its target into a row (a card's ⋯). */
  class?: string;
}) {
  // A full touch target on phones, pulled into the row so it lays out as a small button.
  const dims = dimensions(pointer ? "sm" : "md");
  return (
    <BaseMenuButton
      items={props.items}
      title={props.title}
      onSelect={({ id }) => props.onSelect(id)}
      accessibilityLabel={props.label}
      testID={props.testID}
      class={`${dims.square} items-center justify-center rounded-full ${props.class ?? ""}`}
    >
      <Icon name={props.icon} size={pointer ? dims.icon : 18} tone={props.tone ?? "muted"} />
    </BaseMenuButton>
  );
}

/** A phone's bar keeps its height at every text size, so its title grows no further than this, as the system's own don't. */
const barText = pointer ? undefined : 1.15;

/** Whose page it is: a bot's avatar beside the title, and a second line. */
function TitleWords(props: { title: string; subtitle?: string; avatar: Face }) {
  return (
    <>
      <BotAvatar {...props.avatar} size="title" />
      <View class="shrink">
        <Text maxFontSizeMultiplier={barText} class={`${pointer ? "text-[15px]" : "text-[17px]"} max-w-60 truncate font-semibold text-foreground ${props.subtitle ? "leading-tight" : ""}`}>{props.title}</Text>
        <If when={props.subtitle}>
          <Text maxFontSizeMultiplier={barText} class="max-w-60 truncate text-xs leading-tight text-muted-foreground">{props.subtitle}</Text>
        </If>
      </View>
    </>
  );
}

/** The title of a bot's place on a phone, where Back leads to the bot's page: its avatar, the place's name and the bot's. */
export function PlaceTitle(props: { title: string; subtitle: string; avatar: Face; testID?: string }) {
  return (
    <View accessible role="header" accessibilityLabel={`${props.title}, ${props.subtitle}`} class="min-h-11 flex-row items-center gap-2" testID={props.testID}>
      <TitleWords title={props.title} subtitle={props.subtitle} avatar={props.avatar} />
    </View>
  );
}

/** A page's title that is a button, with the avatar of the bot the page is about: it opens that bot's page (`leads`: as a
 * page above this one, which its chevron says, as a name's in Messages), or with `hasPopup` the menu of bots to turn to. `subtitle`: whose page it is, or where the bot runs.
 * `glass`: on glass of its own, where the page scrolls under it. */
export function TitleButton(props: {
  title: string;
  subtitle?: string;
  avatar: Face;
  label: string;
  /** What a press does, for screen readers, where the label only names the page. */
  hint?: string;
  glass?: boolean;
  /** Whether what it opens beside it is open. */
  expanded?: boolean;
  hasPopup?: boolean;
  leads?: boolean;
  onPress?: () => void;
  ref?: (button: ViewRef) => void;
  testID?: string;
}) {
  return (
    <BaseButton
      ref={props.ref}
      onPress={props.onPress}
      expanded={props.expanded}
      hasPopup={props.hasPopup}
      accessibilityLabel={props.label}
      accessibilityHint={props.hint}
      testID={props.testID}
      style={props.glass ? glass("regular", undefined, true) : undefined}
      class={`flex-row items-center rounded-full ${pointer ? "min-h-9 gap-2 ps-1 pe-3 hover:bg-hover active:bg-pressed" : `min-h-11 gap-2 ${props.glass ? `ps-2 pe-4 ${glassHeaderFill}` : "px-3"} ${props.glass && liquidGlass ? "" : "active:opacity-60"}`} focus-visible:outline-2 focus-visible:outline-ring ${transition.wash}`}
    >
      <TitleWords title={props.title} subtitle={props.subtitle} avatar={props.avatar} />
      <If when={props.hasPopup}>
        <Icon name="chevron-down" size={pointer ? 12 : 14} tone="muted" />
      </If>
      <If when={props.leads}>
        <Icon name="chevron-right" size={14} tone="muted" />
      </If>
    </BaseButton>
  );
}
