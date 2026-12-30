// Fields over the library's `Field`, `Input`, `InputGroup` and `Textarea`: the label, the control and its help or error in
// one (`TextField`), a search field, a line that adds an item, and text of several lines. And what the library has none of:
// the native field a key is typed into (`KeyField`), and a document's text that scrolls by itself (`PageEditor`).

import type { InputRef as BaseInputRef, JSX, NativeComponentRef, ViewRef } from "nsh";
import { keyboardFrame, nativeComponent, signal, token, View, windowSize } from "nsh";
import { Input as BaseInput } from "nsh/base";
import { t } from "nsh/i18n";
import { Field, FieldDescription, FieldError, FieldLabel, Icon as LibraryIcon, Input, InputGroup, InputGroupAddon, InputGroupButton, type InputRef, Textarea, type TextareaRef } from "nsh-ui";
import { hostText } from "../errors";
import { Icon, type IconName } from "./Icon";
import { transition } from "./motion";
import { pointer } from "./size";
import { focusesAtOnce } from "./standing";

/** On Android an input's cursor and selection take the system theme's color unless given the app's; Apple's take its tint. */
const accentCaret = "android:caret-primary android:selection:bg-primary/40";

/** A control with its label over it and one line under it: the error, or else the help. */
export function Labelled(props: { label: string; error?: string | null; help?: string; disabled?: boolean; children: JSX.Element; class?: string; ref?: (view: ViewRef) => void }) {
  return (
    <Field ref={props.ref} invalid={!!props.error} disabled={props.disabled} class={props.class}>
      <FieldLabel>{props.label}</FieldLabel>
      {props.children}
      <If when={!props.error && props.help}>
        <FieldDescription>{props.help ?? ""}</FieldDescription>
      </If>
      <If when={props.error}>
        <FieldError>{props.error ?? ""}</FieldError>
      </If>
    </Field>
  );
}

/** A labelled text field: the label above, the input, and its help or error line under it. */
export function TextField(props: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  /** Shown under the field once the app has checked the value; marks it invalid. */
  error?: string | null;
  help?: string;
  placeholder?: string;
  keyboardType?: "default" | "url";
  autoComplete?: "url" | "off";
  autoCapitalize?: "none" | "sentences";
  returnKeyType?: "next" | "done" | "go";
  autoFocus?: boolean;
  onSubmit?: () => void;
  ref?: (input: InputRef) => void;
  testID?: string;
}) {
  let input: InputRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  return (
    <Labelled label={props.label} error={props.error} help={props.help}>
      <Input
        ref={(node) => {
          input = node;
          props.ref?.(node);
        }}
        value={props.value}
        onChange={({ value }) => props.onChange(value)}
        onSubmit={() => props.onSubmit?.()}
        placeholder={props.placeholder}
        keyboardType={props.keyboardType}
        autoComplete={props.autoComplete}
        autoCapitalize={props.autoCapitalize}
        autoCorrect={props.keyboardType === undefined || props.keyboardType === "default"}
        returnKeyType={props.returnKeyType}
        autoFocus={autoFocus}
        testID={props.testID}
        accessibilityLabel={props.label}
        class={accentCaret}
      />
    </Labelled>
  );
}

/** The native secure key field (`divergent-native`): what is typed into it goes straight to the space and
 * never reaches JavaScript. It reports only whether it holds anything, Return, and how a save went. */
const NativeKeyField = nativeComponent<
  { service: string; origin?: string; placeholder?: string; label?: string; fontSize?: number; returnKey?: "done" | "go"; color?: string; hintColor?: string; caretColor?: string },
  { filled: { filled: boolean }; editing: { active: boolean }; submit: null; saved: { service: string }; failed: { message: string } }
>("divergent.key-field", {
  props: ["service", "origin", "placeholder", "label", "fontSize", "returnKey", "color", "hintColor", "caretColor"],
  events: ["filled", "editing", "submit", "saved", "failed"],
});

/** What a key field's owner can ask of it. */
export interface KeyFieldControl {
  /** Saves what it holds as the service's key (asking for device authentication first);
   * `onSaved` or `onFailed` follows. */
  save(): void;
  focus(): void;
  /** Whether it holds anything. */
  filled(): boolean;
}

/** A labelled secure key field: the native secure input in a frame drawn as the library's fields are. */
export function KeyField(props: {
  service: string;
  /** For an MCP server's token: the address it is saved for; the host sends it nowhere else. */
  origin?: string;
  label: string;
  placeholder?: string;
  error?: string | null;
  returnKeyType?: "done" | "go";
  onSubmit?: () => void;
  /** It became empty or started holding something. */
  onFilledChange?: (filled: boolean) => void;
  onSaved: () => void;
  onFailed: (message: string) => void;
  control?: (control: KeyFieldControl) => void;
  testID?: string;
}) {
  const filled = signal(false);
  const editing = signal(false);
  let node: NativeComponentRef | undefined;
  let box: ViewRef | undefined;
  // A native field isn't one of NSH's inputs, so it is brought above the keyboard here, once the keyboard is up: the
  // scroll view runs on behind the keyboard, so "nearest" would see it as shown already.
  const clearKeyboard = async () => {
    const measured = await box?.measure();
    const keyboard = keyboardFrame().height;
    if (!measured || keyboard === 0) return;
    if (measured.pagePosition.y + measured.bounds.size.height > windowSize().height - keyboard - 12) box?.reveal({ vertical: "center" });
  };
  props.control?.({
    save: () => node?.command("save"),
    focus: () => node?.focus(),
    filled: () => filled(),
  });
  return (
    <Labelled ref={(r) => (box = r)} label={props.label} error={props.error}>
      <View
        class={`flex-row items-center rounded-(--input-radius) border bg-input-background px-2.5 ${pointer ? "h-(--control-height)" : "h-10"} ${transition.wash} ${
          props.error ? "border-destructive" : editing() ? "border-ring outline-(length:--ring-width) outline-ring" : "border-input"
        }`}
      >
        <NativeKeyField
          ref={(n) => (node = n)}
          focusable
          service={props.service}
          origin={props.origin ?? ""}
          placeholder={props.placeholder}
          label={props.label}
          fontSize={pointer ? 14 : 16}
          returnKey={props.returnKeyType ?? "done"}
          color={token("foreground")}
          hintColor={token("muted-foreground")}
          caretColor={token("primary")}
          onFilled={({ filled: value }) => {
            filled.set(value);
            props.onFilledChange?.(value);
          }}
          onEditing={({ active }) => {
            editing.set(active);
            if (active && !pointer) setTimeout(() => void clearKeyboard(), 400);
          }}
          onSubmit={() => props.onSubmit?.()}
          onSaved={() => {
            node?.command("clear");
            props.onSaved();
          }}
          onFailed={({ message: text }) => props.onFailed(hostText(text))}
          testID={props.testID}
          accessibilityHint={props.error ?? undefined}
          class={pointer ? "flex-1" : "flex-1 self-stretch"}
        />
      </View>
    </Labelled>
  );
}

/** A search field: a magnifier, the input, and a clear button while it holds text. */
export function SearchField(props: {
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  /** What is searched, for screen readers. */
  label: string;
  autoFocus?: boolean;
  ref?: (input: InputRef) => void;
  /** On a glass bar, which is its frame (iOS 26's search). */
  bare?: boolean;
  /** `lg`: a page's one field (the search page's), a step taller with larger text. */
  size?: "md" | "lg";
  testID?: string;
  class?: string;
}) {
  let input: InputRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  return (
    // A capsule of glass curves in at its ends, so what is in it starts further from them than in a field's frame.
    <InputGroup size={props.size ?? "md"} variant={props.bare ? "unstyled" : "default"} class={`${props.bare ? "ps-2" : ""} ${props.class ?? ""}`}>
      <InputGroupAddon>
        <LibraryIcon name="search" />
      </InputGroupAddon>
      <Input
        ref={(node) => {
          input = node;
          props.ref?.(node);
        }}
        role="search"
        value={props.value}
        onChange={({ value }) => props.onChange(value)}
        // The keyboard's Search key puts the keyboard away, as iOS's search does: the results are there.
        onSubmit={() => {
          if (!pointer) input?.blur();
        }}
        placeholder={props.placeholder}
        returnKeyType="search"
        submitBehavior="submit"
        autoCapitalize="none"
        autoCorrect={false}
        autoFocus={autoFocus}
        accessibilityLabel={props.label}
        testID={props.testID}
        class={accentCaret}
      />
      <If when={props.value}>
        <InputGroupAddon align="inlineEnd">
          <InputGroupButton iconOnly icon="x" accessibilityLabel={t("common.clearSearch")} onPress={() => props.onChange("")} />
        </InputGroupAddon>
      </If>
    </InputGroup>
  );
}

/** One line that adds an item as Return is pressed. */
export function InlineField(props: { placeholder: string; onSubmit: (text: string) => void; icon?: IconName }) {
  const value = signal("");
  const send = () => {
    const text = value().trim();
    if (!text) return;
    props.onSubmit(text);
    value.set("");
  };
  return (
    <InputGroup>
      <InputGroupAddon>
        <Icon name={props.icon ?? "plus"} size={pointer ? 14 : 18} tone="muted" />
      </InputGroupAddon>
      <Input value={value()} onChange={({ value: text }) => value.set(text)} onSubmit={send} placeholder={props.placeholder} accessibilityLabel={props.placeholder} returnKeyType="done" submitBehavior="submit" class={accentCaret} />
    </InputGroup>
  );
}

/** Several lines of text in the library's field, or `bare` on a surface that is its frame. Grows with its text up to
 * `maxHeight`, then scrolls. */
export function TextArea(props: {
  value: string;
  onChange: (value: string) => void;
  /** What it holds: over the field, and for screen readers. A `bare` one shows none. */
  label: string;
  /** What is around it says already what it holds (a section's title): the label is for screen readers alone. */
  hideLabel?: boolean;
  placeholder?: string;
  bare?: boolean;
  /** Return sends (`"submit"`; Shift+Return still breaks the line on the desktops) or breaks the line. */
  submitBehavior?: "submit" | "newline";
  onSubmit?: () => void;
  autoFocus?: boolean;
  ref?: (input: TextareaRef) => void;
  testID?: string;
  /** In points. */
  maxHeight?: number;
  /** `title`: the first line of a document, large. */
  textSize?: "title";
  /** Layout only: flex, min and max heights. */
  class?: string;
}) {
  let input: TextareaRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  const field = () => (
    <Textarea
      ref={(node) => {
        input = node;
        props.ref?.(node);
      }}
      variant={props.bare ? "unstyled" : "default"}
      value={props.value}
      onChange={({ value }) => props.onChange(value)}
      onSubmit={() => props.onSubmit?.()}
      submitBehavior={props.submitBehavior ?? "newline"}
      autoFocus={autoFocus}
      placeholder={props.placeholder}
      accessibilityLabel={props.label}
      testID={props.testID}
      style={props.maxHeight !== undefined ? { maxHeight: props.maxHeight } : undefined}
      class={`${accentCaret} ${props.bare ? "min-h-0" : ""} ${props.textSize === "title" ? `font-semibold tracking-tight ${pointer ? "text-xl" : "text-2xl"}` : ""} ${props.class ?? ""}`}
    />
  );
  return props.bare || props.hideLabel ? field() : <Labelled label={props.label}>{field()}</Labelled>;
}

/** A document's text, at the size a phone reads it: it takes the height its layout gives it and scrolls by itself, with
 * `gutter` points at its sides, so a long text stays drawn as it scrolls. */
export function PageEditor(props: {
  value: string;
  onChange: (value: string) => void;
  label: string;
  placeholder?: string;
  gutter: number;
  ref?: (input: BaseInputRef) => void;
  onFocus?: () => void;
  onBlur?: () => void;
  /** The caret or the selection moved (UTF-16 units). */
  onSelectionChange?: (selection: { start: number; end: number }) => void;
  /** Before the text changes: what was typed, `Backspace` or `Enter`. */
  onKeyPress?: (key: string) => void;
  /** An input method started or ended composing: until it ends, the text isn't the caller's to change. */
  onComposing?: (composing: boolean) => void;
  testID?: string;
  class?: string;
}) {
  return (
    <BaseInput
      ref={(node) => props.ref?.(node)}
      multiline
      submitBehavior="newline"
      scrollbar
      value={props.value}
      onChange={({ value }) => props.onChange(value)}
      onFocus={props.onFocus}
      onBlur={props.onBlur}
      onSelectionChange={props.onSelectionChange}
      onKeyPress={({ key }) => props.onKeyPress?.(key)}
      onCompositionChange={({ composing }) => props.onComposing?.(composing)}
      placeholder={props.placeholder}
      accessibilityLabel={props.label}
      testID={props.testID}
      style={{ paddingHorizontal: props.gutter }}
      class={`bg-transparent font-sans text-foreground placeholder:text-muted-foreground ${accentCaret} ${pointer ? "text-sm leading-relaxed" : "text-[17px] leading-[1.55]"} ${props.class ?? ""}`}
    />
  );
}
