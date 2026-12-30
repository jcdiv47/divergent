// Menus over the library's: a command with an icon of the app's or a bot's avatar (`MenuItem`), and the commands of an
// object as data, for the button that opens them (`ActionMenu`) and the object itself (`ObjectMenu`). On phones both are
// the system's own menus, which the library leaves to `nsh/base`. And the title of a page that is one bot's.

import { type JSX, Text, View, type ViewRef } from "nsh";
import { ContextMenu as SystemContextMenu, MenuButton as SystemMenuButton } from "nsh/base";
import { Button, ContextMenu, DropdownMenu, DropdownMenuCheckboxItem, DropdownMenuItem, DropdownMenuSeparator } from "nsh-ui";
import { BotAvatar, type Face } from "./BotAvatar";
import { glass, glassHeaderFill } from "./glass";
import { Icon, type IconName } from "./Icon";
import { IconButton } from "./IconButton";
import { pointer } from "./size";

/** One command of a menu, with its icon or a bot's avatar before the words; `checked` when it is a choice. */
export function MenuItem(props: {
  label: string;
  icon?: IconName;
  avatar?: Face;
  /** `avatar`: the icon takes an avatar's width, so its label lines up with items that have one. */
  lane?: "avatar";
  destructive?: boolean;
  disabled?: boolean;
  checked?: boolean;
  onSelect: () => void;
  testID?: string;
}) {
  const lead = () =>
    props.avatar ? (
      <BotAvatar {...props.avatar} size={pointer ? "xs" : "title"} />
    ) : props.icon ? (
      <View class={`items-center justify-center ${props.lane === "avatar" ? (pointer ? "w-5" : "w-6.5") : ""}`}>
        <Icon name={props.icon} size={pointer ? 14 : 18} tone={props.destructive ? "destructive" : "muted"} />
      </View>
    ) : null;
  if (props.checked !== undefined)
    return (
      <DropdownMenuCheckboxItem checked={props.checked} disabled={props.disabled} onChange={() => props.onSelect()} testID={props.testID}>
        {lead()}
        {props.label}
      </DropdownMenuCheckboxItem>
    );
  return (
    <DropdownMenuItem variant={props.destructive ? "destructive" : "default"} disabled={props.disabled} onSelect={props.onSelect} testID={props.testID}>
      {lead()}
      {props.label}
    </DropdownMenuItem>
  );
}

export interface Action {
  id: string;
  label: string;
  icon?: IconName;
  /** Its icon in the system's menu on iOS, an SF Symbol's name. */
  symbol?: string;
  checked?: boolean;
  destructive?: boolean;
  disabled?: boolean;
  /** Starts a new group of the menu. */
  separated?: boolean;
  onSelect: () => void;
}

/** Actions as the system's menu takes them: a section for each group. */
function sections(actions: Action[]) {
  const groups: Action[][] = [[]];
  for (const action of actions) {
    if (action.separated && groups[groups.length - 1]!.length > 0) groups.push([]);
    groups[groups.length - 1]!.push(action);
  }
  return groups.map((group, i) => ({ id: `group${i}`, label: "", inline: true, items: group.map((a) => ({ id: a.id, label: a.label, icon: a.symbol, checked: a.checked, destructive: a.destructive, disabled: a.disabled })) }));
}

const choose = (actions: Action[], id: string) => actions.find((a) => a.id === id)?.onSelect();

/** Actions as the items of the library's popup. */
function ActionItems(props: { actions: Action[] }) {
  return (
    <Each of={props.actions} key={(a) => a.id}>
      {(action, i) => (
        <>
          <If when={action().separated && i() > 0}>
            <DropdownMenuSeparator />
          </If>
          <MenuItem label={action().label} icon={action().icon} checked={action().checked} destructive={action().destructive} disabled={action().disabled} onSelect={() => action().onSelect()} testID={`menu-${action().id}`} />
        </>
      )}
    </Each>
  );
}

/** The commands of the object `children` draws, for a held finger or a right click: the system's menu on phones, with
 * the object lifted over the screen, and a popup at the pointer on the desktops. */
export function ObjectMenu(props: { actions: Action[]; children: JSX.Element; /** Layout only: how the object sits in its parent. */ class?: string }) {
  if (!pointer)
    return (
      <SystemContextMenu trigger={props.children} class={props.class} items={sections(props.actions)} onSelect={({ id }) => choose(props.actions, id)} />
    );
  return (
    <ContextMenu trigger={props.children} class={props.class}>
      <ActionItems actions={props.actions} />
    </ContextMenu>
  );
}

/** The commands of an object behind one button: the system's own menu on phones, a popup under the button with a
 * pointer. `trigger` replaces the "…" button (desktops only). */
export function ActionMenu(props: { label: string; actions: Action[]; icon?: IconName; trigger?: JSX.Element; size?: "sm" | "md"; /** Over the system's menu on phones. */ title?: string; testID?: string; class?: string }) {
  if (!pointer)
    return (
      <SystemMenuButton items={sections(props.actions)} title={props.title} onSelect={({ id }) => choose(props.actions, id)} accessibilityLabel={props.label} testID={props.testID} class={`size-11 items-center justify-center rounded-full ${props.class ?? ""}`}>
        <Icon name={props.icon ?? "ellipsis"} size={18} tone="muted" />
      </SystemMenuButton>
    );
  return (
    <DropdownMenu align="end" trigger={props.trigger ?? <IconButton icon={props.icon ?? "ellipsis"} label={props.label} size={props.size ?? "sm"} testID={props.testID} class={props.class} />}>
      <ActionItems actions={props.actions} />
    </DropdownMenu>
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
        <Text maxFontSizeMultiplier={barText} class={`${pointer ? "text-base" : "text-lg"} max-w-60 truncate font-semibold text-foreground ${props.subtitle ? "leading-tight" : ""}`}>{props.title}</Text>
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

/** A page's title that is a button, with the avatar of the bot the page is about: it opens that bot's page, or as a menu's
 * trigger (`menu`, which a chevron says) the bots to turn to. `subtitle`: whose page it is. `glass`: on glass of its own,
 * where the page scrolls under it. */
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
  menu?: boolean;
  onPress?: () => void;
  ref?: (button: ViewRef) => void;
  testID?: string;
}) {
  return (
    <Button
      ref={props.ref}
      variant="ghost"
      size="lg"
      onPress={() => props.onPress?.()}
      expandable={props.expanded !== undefined}
      expanded={props.expanded}
      accessibilityLabel={props.label}
      accessibilityHint={props.hint}
      testID={props.testID}
      style={props.glass ? glass({ interactive: true }) : undefined}
      class={`gap-2 ${pointer ? "ps-1.5 pe-3" : `min-h-11 ${props.glass ? `bg-transparent ps-2 pe-4 ${glassHeaderFill}` : "px-3"}`}`}
    >
      <TitleWords title={props.title} subtitle={props.subtitle} avatar={props.avatar} />
      <If when={props.menu}>
        <Icon name="chevron-down" size={pointer ? 12 : 14} tone="muted" />
      </If>
    </Button>
  );
}
