// Choices and values over the library's controls, with the label an artifact or a settings row gives them and the haptic a
// phone answers with: `SettingSwitch`, `CheckItem`, `Segmented`, `Filters`, `Picker`, `NumberStepper`, `ValueSlider`,
// `DateField`.

import { type JSX, Scroll, signal, Text, View } from "nsh";
import { t } from "nsh/i18n";
import { Button, Checkbox, DatePicker, Field, FieldContent, FieldDescription, FieldTitle, NumberInput, Select, Slider, Switch, Tabs, TabsList, TabsTrigger, ToggleGroup, ToggleGroupItem } from "nsh-ui";
import { formatLocale } from "../language";
import { haptics } from "./haptics";
import { Icon } from "./Icon";
import { pointer } from "./size";

const labelText = pointer ? "text-sm" : "text-base";

/** What a value is about, at the start of a line, and its control at the end. */
function Line(props: { label: string; description?: string; children: JSX.Element }) {
  return (
    <Field orientation="horizontal">
      <FieldContent>
        <FieldTitle class={labelText}>{props.label}</FieldTitle>
        <If when={props.description}>
          <FieldDescription>{props.description ?? ""}</FieldDescription>
        </If>
      </FieldContent>
      {props.children}
    </Field>
  );
}

/** A setting that takes effect at once. `hideLabel`: in a row that already shows the label, which is then for screen
 * readers only. */
export function SettingSwitch(props: { label: string; checked: boolean; onChange: (checked: boolean) => void; disabled?: boolean; hideLabel?: boolean; testID?: string }) {
  const control = () => (
    <Switch
      checked={props.checked}
      disabled={props.disabled}
      onChange={({ checked }) => {
        haptics.selection();
        props.onChange(checked);
      }}
      accessibilityLabel={props.label}
      testID={props.testID}
    />
  );
  return props.hideLabel ? control() : <Line label={props.label}>{control()}</Line>;
}

/** A tick box with its label. `strike`: a checklist's, crossed out once it is done. */
export function CheckItem(props: { checked: boolean; label: string; /** Said by screen readers but not drawn (the row shows the name). */ hideLabel?: boolean; onChange: (checked: boolean) => void; strike?: boolean; testID?: string }) {
  return (
    <Checkbox
      checked={props.checked}
      onChange={({ checked }) => {
        haptics.selection();
        props.onChange(checked);
      }}
      accessibilityLabel={props.label}
      testID={props.testID}
      class="items-center"
      labelClass="flex-1"
    >
      {props.hideLabel ? undefined : <Text class={`${labelText} ${props.checked && props.strike ? "text-muted-foreground line-through" : "text-foreground"}`}>{props.label}</Text>}
    </Checkbox>
  );
}

export interface SegmentedOption<T extends string> {
  value: T;
  label: string;
  /** What screen readers say, when the label is only a letter. */
  spoken?: string;
}

/** A choice of a few equal options in one silhouette (Light / Dark / Automatic): the library's segmented list, as wide as
 * its place, which screen readers hear as the radio group it is. */
export function Segmented<T extends string>(props: { options: SegmentedOption<T>[]; value: T; onChange: (value: T) => void; /** What the choice is about, for screen readers. */ label: string; class?: string }) {
  return (
    <Tabs
      value={props.value}
      onChange={({ value }) => {
        if (value === props.value) return;
        haptics.selection();
        props.onChange(value as T);
      }}
      class={props.class}
    >
      <TabsList role="radiogroup" accessibilityLabel={props.label} class="w-full">
        <Each of={props.options} key={(o) => o.value}>
          {(option) => (
            <TabsTrigger value={option().value} accessibilityLabel={option().spoken ?? option().label} class="min-w-0 flex-1" labelClass="truncate">
              {option().label}
            </TabsTrigger>
          )}
        </Each>
      </TabsList>
    </Tabs>
  );
}

/** What a list shows of all it holds, one kind at a time: a row of pills which scrolls sideways to the page's edges when a
 * language or a text size needs more than its width. */
export function Filters<T extends string>(props: { label: string; options: { value: T; label: string }[]; value: T; onChange: (value: T) => void; testID?: string }) {
  return (
    <Scroll horizontal scrollbar={false} class={pointer ? "" : "-mx-4"} contentClass={pointer ? "" : "px-4"} testID={props.testID}>
      <ToggleGroup role="radiogroup" variant="outline" size="sm" spacing={2} value={[props.value]} onChange={({ value }) => value[0] && props.onChange(value[0] as T)} accessibilityLabel={props.label}>
        <Each of={props.options} key={(o) => o.value}>
          {(option) => (
            <ToggleGroupItem value={option().value} testID={props.testID && `${props.testID}-${option().value}`}>
              {option().label}
            </ToggleGroupItem>
          )}
        </Each>
      </ToggleGroup>
    </Scroll>
  );
}

/** One value of a list, chosen from a popup (a sheet on phones). `line`: its label at the start of the line. */
export function Picker<T extends string>(props: { label: string; value: T; options: { value: T; label: string }[]; onChange: (value: T) => void; line?: boolean }) {
  const control = () => (
    <Select
      items={props.options.map((o) => ({ value: o.value, title: o.label }))}
      value={props.value}
      onChange={({ value }) => {
        if (!value || value === props.value) return;
        haptics.selection();
        props.onChange(value as T);
      }}
      accessibilityLabel={props.label}
      // A list beside its trigger, never over it: the trigger keeps saying what is chosen while the list is open.
      cover={false}
      class={props.line ? "w-44 flex-none" : "w-full"}
    />
  );
  return props.line ? <Line label={props.label}>{control()}</Line> : control();
}

/** A number typed, or stepped by the button to either side of it. What is typed goes out as the field is left. */
export function NumberStepper(props: { label: string; value: number; step?: number; min?: number; max?: number; onChange: (value: number) => void }) {
  /** What is being typed; null while the field is empty. */
  const typed = signal<number | null | undefined>(undefined);
  let focused = false;
  const send = (value: number) => {
    // Steps of 0.1 add up to 0.30000000000000004 otherwise.
    const rounded = Math.round(value * 1e6) / 1e6;
    if (rounded !== props.value) props.onChange(rounded);
  };
  /** What went out since the field took the caret: Return sends a number, and leaving the field says it once more. */
  let sent: number | undefined;
  const commit = () => {
    const value = typed();
    typed.set(undefined);
    if (value === null || value === undefined || value === sent) return;
    sent = value;
    send(value);
  };
  return (
    <Line label={props.label}>
      <NumberInput
        value={typed() === undefined ? props.value : typed()}
        step={props.step ?? 1}
        min={props.min}
        max={props.max}
        accessibilityLabel={props.label}
        onFocus={() => {
          focused = true;
          sent = undefined;
        }}
        onChange={({ value }) => {
          if (focused) return typed.set(value);
          haptics.selection();
          if (value !== null) send(value);
        }}
        onSubmit={commit}
        onBlur={() => {
          focused = false;
          commit();
        }}
        class="w-32 flex-none"
      />
    </Line>
  );
}

/** A value along a track. The number follows the thumb; the value goes out when it is let go. */
export function ValueSlider(props: { label: string; value: number; min?: number; max?: number; step?: number; onChange: (value: number) => void }) {
  const dragged = signal<number | null>(null);
  const shown = () => dragged() ?? props.value;
  return (
    <View class="gap-2">
      <View class="flex-row items-baseline justify-between gap-3">
        <Text class={`flex-1 ${labelText} text-foreground`}>{props.label}</Text>
        <Text class={`${labelText} tabular-nums text-muted-foreground`}>{String(shown())}</Text>
      </View>
      <Slider
        value={shown()}
        min={props.min ?? 0}
        max={props.max ?? 100}
        step={props.step ?? 1}
        onChange={({ value }) => dragged.set(Number(value))}
        onChangeEnd={({ value }) => {
          props.onChange(Number(value));
          dragged.set(null);
        }}
        accessibilityLabel={props.label}
      />
    </View>
  );
}

/** A day, chosen from a calendar that opens at its button (a sheet on phones). Its value is an ISO date. */
export function DateField(props: { label: string; value: string | null; onChange: (value: string | null) => void }) {
  const words = () => (props.value ? new Date(`${props.value}T00:00:00Z`).toLocaleDateString(formatLocale(), { weekday: "short", year: "numeric", month: "short", day: "numeric", timeZone: "UTC" }) : t("control.chooseDate"));
  return (
    <Line label={props.label}>
      <DatePicker
        value={props.value}
        onChange={({ value }) => {
          haptics.selection();
          props.onChange(typeof value === "string" ? value.slice(0, 10) : null);
        }}
        align="end"
        accessibilityLabel={`${props.label}: ${words()}`}
        // Its own trigger, so the day reads as the app writes days in either language. The picker around it has the name.
        trigger={
          <Button variant="outline" size="sm">
            <Icon name="calendar" size={14} tone="muted" />
            {words()}
          </Button>
        }
      />
    </Line>
  );
}
