// Selection controls: `Switch` and `Select`.

import { Text, View } from "nsh";
import { MenuButton as BaseMenuButton, Select as BaseSelect, Switch as BaseSwitch } from "nsh/base";
import { Icon, type IconName } from "./Icon";
import { popupMaterial, popupSurface, sheetSurface } from "./Menu";
import { haptics } from "./haptics";
import { popupMotion, type PopupPlacement, popupStartingFor } from "./motion";
import { pointer } from "./size";

/** A setting that takes effect at once, with its label (and an optional description) before the track. */
export function Switch(props: {
  label: string;
  description?: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
  disabled?: boolean;
  /** In a row that already shows the label (a settings row's trailing switch): the label is for screen readers only. */
  hideLabel?: boolean;
  testID?: string;
}) {
  return (
    <BaseSwitch
      checked={props.checked}
      disabled={props.disabled}
      onChange={({ checked }) => {
        haptics.selection();
        props.onChange(checked);
      }}
      accessibilityLabel={props.label}
      testID={props.testID}
      class={`flex-row-reverse items-center gap-3 ${pointer ? "min-h-8" : "min-h-11"} ${props.description && !pointer ? "py-1" : ""} disabled:opacity-50`}
      trackClass={`rounded-full bg-switch-track p-0.5 transition-colors duration-180 ease-settle motion-reduce:transition-none checked:bg-primary-solid ${pointer ? "w-9.5" : "w-14"}`}
      // The thumb springs across (critically damped, ζ ≈ 0.8): quick to leave, landing without a wobble.
      thumbClass={`rounded-full bg-switch-thumb-off checked:bg-switch-thumb ${pointer ? "shadow-sm shadow-shadow" : "shadow-xs shadow-shadow/40"} transition-transform ease-spring-[500,36] motion-reduce:transition-none ${pointer ? "size-4.5 checked:translate-x-4" : "h-6 w-8 checked:translate-x-5"}`}
    >
      <View class={props.hideLabel ? "hidden" : "flex-1 gap-0.5"}>
        <Text class={`text-foreground ${pointer ? "text-[13px]" : "text-base"}`}>{props.label}</Text>
        <If when={props.description}>
          <Text class="text-xs text-muted-foreground">{props.description}</Text>
        </If>
      </View>
    </BaseSwitch>
  );
}

export interface SelectOption<T extends string> {
  value: T;
  label: string;
  icon?: IconName;
  /** Its icon in the system's menu on iOS, an SF Symbol's name. */
  symbol?: string;
  description?: string;
}

/** One value of a list, chosen from a popup as wide as the trigger (a sheet on phones). */
export function Select<T extends string>(props: {
  /** What the choice is about, for screen readers. */
  label: string;
  value: T;
  options: SelectOption<T>[];
  onChange: (value: T) => void;
  /** Quiet: no field box, for toolbars (the composer's visibility). */
  variant?: "field" | "ghost";
  /** `sm`: a line of small type (a phone sheet's subtitle), its target still a finger's. */
  size?: "sm";
  /** Phones: the whole row is the button (iOS Settings' pop-up rows): this label at its leading edge, the value at
   * its trailing one. */
  rowLabel?: string;
  /** The side of the trigger its popup opens on (desktops; default `"bottom"`). */
  placement?: PopupPlacement;
  disabled?: boolean;
  testID?: string;
  class?: string;
}) {
  const current = () => props.options.find((o) => o.value === props.value);
  const ghost = () => props.variant === "ghost";
  /** A phone's small pull-down (a sheet's subtitle): a quiet pill, so it reads as a control beside plain words. */
  const pill = () => !pointer && props.size === "sm";
  /** What the trigger shows: the chosen option, and that it opens a list. */
  const trigger = (extra = "") => (
    <View
      style={{ borderCurve: "continuous" }}
      class={`flex-row items-center gap-1.5 ${pill() ? "rounded-full bg-well px-3 active:bg-well-active" : "rounded-(--radius)"} transition duration-180 ease-settle motion-reduce:transition-none active:scale-98 motion-reduce:active:scale-100 focus-visible:outline-2 focus-visible:outline-ring ${
        pill() ? "" : ghost() ? "px-2 hover:bg-hover active:bg-pressed aria-expanded:bg-selection" : `px-2.5 ${pointer ? "bg-well hover:bg-well-hover" : "border border-input bg-card hover:bg-hover"}`
      } ${props.size === "sm" ? (pointer ? "min-h-6" : "min-h-8") : pointer ? "min-h-8" : "min-h-11"} ${extra}`}
    >
      <If when={current()?.icon}>
        <Icon name={current()!.icon!} size={pointer || props.size === "sm" || props.rowLabel ? 14 : 16} tone="muted" />
      </If>
      <Text class={`truncate ${ghost() ? "" : "flex-1"} ${pointer ? "text-[13px]" : props.size === "sm" ? "text-sm" : "text-base"} ${pill() ? "text-foreground/85" : ghost() ? "text-muted-foreground" : "text-foreground"}`}>
        {current()?.label ?? ""}
      </Text>
      {/* A pop-up button: up-and-down chevrons, as AppKit and UIKit draw them; a quiet one a single chevron. */}
      {/* Phones always: UIKit's pop-up buttons draw up-and-down chevrons, quiet or not. */}
      <Icon name={ghost() && pointer ? "chevron-down" : "chevrons-up-down"} size={ghost() && pointer ? 14 : 13} tone="muted" />
    </View>
  );
  if (!pointer) {
    // Phones: the system's own pull-down menu (UIMenu, in Liquid Glass on iOS 26), one choice checked, growing from
    // the trigger: never a drawn sheet over the keyboard.
    return (
      <BaseMenuButton
        items={[
          {
            id: "options",
            label: "",
            inline: true,
            singleSelection: true,
            items: props.options.map((o) => ({ id: o.value, label: o.label, icon: o.symbol, checked: o.value === props.value })),
          },
        ]}
        title={props.label}
        disabled={props.disabled}
        onSelect={({ id }) => {
          if (id && id !== props.value) {
            haptics.selection();
            props.onChange(id as T);
          }
        }}
        accessibilityLabel={`${props.label}: ${current()?.label ?? ""}`}
        testID={props.testID}
        // A slim pill drawn inside a 44-point target: the button's own box takes the finger, the pill shows.
        // A row (Settings' Default visibility) washes as a whole under the finger, across the card's width.
        class={`${pill() ? "min-h-11 justify-center" : ""} ${props.rowLabel ? "-mx-4 px-4 active:bg-pressed" : ""} ${props.class ?? ""}`}
      >
        <If when={props.rowLabel} else={trigger()}>
          <View class="min-h-11 flex-row items-center justify-between gap-3">
            <Text class="text-base text-foreground">{props.rowLabel}</Text>
            {trigger("-mr-2")}
          </View>
        </If>
      </BaseMenuButton>
    );
  }
  /** Options with a line under their label want a wider list, so the line does not wrap. */
  const described = () => props.options.some((o) => o.description);
  return (
    <BaseSelect
      items={props.options.map((o) => ({ value: o.value, title: o.label }))}
      value={props.value}
      onChange={({ value }) => {
        if (value && value !== props.value) props.onChange(value as T);
      }}
      accessibilityLabel={props.label}
      disabled={props.disabled}
      testID={props.testID}
      placement={props.placement}
      // A list beside its trigger, never over it: the trigger keeps saying what is chosen while the list is open.
      cover={false}
      // Anchored to its trigger, as AppKit's pop-up menus are, over whatever lies below (the composer's edge included).
      offset={6}
      popupClass={pointer ? `${popupSurface} ${described() ? "min-w-60 gap-0.5" : ""}` : sheetSurface}
      popupStyle={popupMaterial}
      popupStartingClass={popupStartingFor(props.placement ?? "bottom")}
      popupEndingClass={popupMotion.ending}
      backdropClass="bg-scrim"
      itemClass={`group flex-row items-center gap-2 rounded-(--radius-tight) ${pointer ? `px-2 ${described() ? "min-h-10 py-1.5" : "min-h-7"}` : "min-h-11 px-3"} hover:bg-hover focus-visible:bg-hover active:bg-pressed disabled:opacity-50 transition-colors duration-120 ease-out motion-reduce:transition-none`}
      renderItem={(entry) => {
        const option = props.options.find((o) => o.value === entry.value);
        return (
          <View class="flex-1 flex-row items-center gap-2.5">
            <If when={option?.icon}>
              <View class={`items-center justify-center ${pointer ? "w-4" : "w-6"}`}>
                <Icon name={option!.icon!} size={pointer ? 14 : 18} tone="muted" />
              </View>
            </If>
            <View class="flex-1 gap-0.5">
              <Text class={`text-popover-foreground ${pointer ? "text-[13px]" : "text-base"}`}>{entry.title}</Text>
              <If when={option?.description}>
                <Text class={`text-muted-foreground ${pointer ? "text-[11px]" : "text-xs"}`}>{option!.description}</Text>
              </If>
            </View>
            {/* The chosen one: a check at the end (macOS menus' mark), not a weight change that would reflow it. The row
                is drawn once; its `selected:` state shows the check. */}
            <View class={`items-center justify-center ${pointer ? "w-4" : "w-6"}`}>
              <Icon name="check" size={pointer ? 14 : 18} tone="primary" class="opacity-0 group-selected:opacity-100" />
            </View>
          </View>
        );
      }}
      trigger={trigger(props.class ?? "")}
    />
  );
}
