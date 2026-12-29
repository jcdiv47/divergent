import type { InputRef, NativeComponentRef, ViewRef } from "nsh";
import type { PasteEvent } from "nsh/types";
import { createMotion, effect, keyboardFrame, nativeComponent, signal, Text, token, View, windowSize } from "nsh";
import { Button as BaseButton, Input } from "nsh/base";
import { t } from "nsh/i18n";
import { glass, glassFill, liquidGlass } from "./glass";
import { Icon } from "./Icon";
import { hostText } from "../errors";
import { duration, ease, transition } from "./motion";
import { pointer } from "./size";
import { focusesAtOnce } from "./standing";

/** On Android an input's cursor and selection take the system theme's color unless given the app's; Apple's take its tint. */
export const accentCaret = "android:caret-primary android:selection:bg-primary/40";

const inputBox = pointer ? "min-h-8 px-2.5 text-sm" : "min-h-11 px-3 text-base";

/** A labelled text field: the label above, the input, and its help or error line under it. */
export function Field(props: {
  label: string;
  value: string;
  onChange: (value: string) => void;
  /** Shown under the field once the app has checked the value; marks it invalid. */
  error?: string | null;
  help?: string;
  placeholder?: string;
  masked?: boolean;
  keyboardType?: "default" | "email-address" | "url";
  autoComplete?: "username" | "current-password" | "url" | "off";
  autoCapitalize?: "none" | "sentences";
  returnKeyType?: "next" | "done" | "go";
  disabled?: boolean;
  autoFocus?: boolean;
  onSubmit?: () => void;
  /** The field lost the focus: the user moved on from it. */
  onBlur?: () => void;
  ref?: (input: InputRef) => void;
  testID?: string;
  class?: string;
}) {
  const line = signal<ViewRef>();
  const message = () => props.error ?? props.help;
  let input: InputRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  return (
    <View class={`gap-1.5 ${props.class ?? ""}`}>
      <Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>{props.label}</Text>
      <Input
        ref={(node) => {
          input = node;
          props.ref?.(node);
        }}
        value={props.value}
        onChange={({ value }) => props.onChange(value)}
        onSubmit={() => props.onSubmit?.()}
        onBlur={() => props.onBlur?.()}
        placeholder={props.placeholder}
        masked={props.masked}
        keyboardType={props.keyboardType}
        autoComplete={props.autoComplete}
        autoCapitalize={props.autoCapitalize}
        autoCorrect={props.keyboardType === undefined || props.keyboardType === "default"}
        returnKeyType={props.returnKeyType}
        readonly={props.disabled}
        autoFocus={autoFocus}
        testID={props.testID}
        accessibilityLabel={props.label}
        accessibilityState={{ invalid: !!props.error, disabled: !!props.disabled }}
        accessibilityDescribedBy={message() ? line() ?? null : null}
        style={pointer ? undefined : { borderCurve: "continuous" }}
        class={`${pointer ? "rounded-(--radius) bg-field placeholder:text-faint" : "rounded-(--radius-card) bg-card placeholder:text-muted-foreground"} border text-foreground ${accentCaret} ${inputBox} ${transition.wash} ${
          props.error ? "border-destructive" : "border-input focus:border-ring/75 focus:outline-3 focus:outline-ring/15"
        } ${props.disabled ? "opacity-60" : ""}`}
      />
      <If when={message()}>
        <FieldMessage error={!!props.error} line={line.set}>
          {message()!}
        </FieldMessage>
      </If>
    </View>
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

/** A labelled secure key field, styled as `Field`: the label, the native secure input in the field's well, and its
 * help or error line. */
export function KeyField(props: {
  service: string;
  /** For an MCP server's token: the address it is saved for; the host sends it nowhere else. */
  origin?: string;
  label: string;
  placeholder?: string;
  help?: string;
  error?: string | null;
  returnKeyType?: "done" | "go";
  autoFocus?: boolean;
  onSubmit?: () => void;
  /** It became empty or started holding something. */
  onFilledChange?: (filled: boolean) => void;
  onSaved: () => void;
  onFailed: (message: string) => void;
  control?: (control: KeyFieldControl) => void;
  testID?: string;
  class?: string;
}) {
  const line = signal<ViewRef>();
  const filled = signal(false);
  const editing = signal(false);
  let node: NativeComponentRef | undefined;
  let box: ViewRef | undefined;
  let focused = false;
  const message = () => props.error ?? props.help;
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
    <View ref={(r) => (box = r)} class={`gap-1.5 ${props.class ?? ""}`}>
      <Text class={`font-medium text-foreground ${pointer ? "text-[13px]" : "text-sm"}`}>{props.label}</Text>
      <View
        class={`flex-row items-center ${pointer ? "rounded-(--radius) bg-field" : "rounded-(--radius-card) bg-card"} border ${inputBox} ${transition.wash} ${
          props.error ? "border-destructive" : editing() ? "border-ring/75 outline-3 outline-ring/15" : "border-input"
        }`}
        style={pointer ? undefined : { borderCurve: "continuous" }}
      >
        <NativeKeyField
          ref={(n) => (node = n)}
          focusable
          service={props.service}
          origin={props.origin ?? ""}
          placeholder={props.placeholder}
          label={props.label}
          fontSize={pointer ? 13 : 16}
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
          onLayout={() => {
            // Focus once it is on screen: a native view can only take the focus inside a window.
            if (props.autoFocus && !focused) {
              focused = true;
              node?.focus();
            }
          }}
          testID={props.testID}
          accessibilityDescribedBy={message() ? line() ?? null : null}
          class={pointer ? "flex-1" : "flex-1 self-stretch"}
        />
      </View>
      <If when={message()}>
        <FieldMessage error={!!props.error} line={line.set}>
          {message()!}
        </FieldMessage>
      </If>
    </View>
  );
}

/** A field's help or error line; an error eases in, dropping 2 points into place, so it reads as new without a jolt. */
function FieldMessage(props: { error: boolean; line: (ref: ViewRef) => void; children: string }) {
  const enter = createMotion();
  // Each time the line becomes an error (first shown as one, or replacing the help), it eases in.
  effect(() => {
    if (props.error) void enter.play({ keyframes: { opacity: [0, 1], translateY: [-2, 0] }, duration: duration.fast, easing: ease.enter });
  });
  return (
    <Text ref={props.line} class={`text-xs ${props.error ? "text-destructive" : "text-muted-foreground"}`} style={enter.style}>
      {props.children}
    </Text>
  );
}

/** A clear button that settles in as text arrives (0.85 to 1, quickly) and presses down crisply. */
function ClearButton(props: { onPress: () => void }) {
  const enter = createMotion({ enter: { keyframes: { opacity: [0, 1], scale: [0.85, 1] }, duration: duration.instant, easing: ease.enter } });
  return (
    <View style={enter.style}>
      <BaseButton
        accessibilityLabel={t("common.clearSearch")}
        onPress={props.onPress}
        // A small mark with a finger's 44 points around it.
        hitSlop={12}
        class={`size-5 items-center justify-center rounded-full ${pointer ? "bg-faint/30" : "bg-foreground/15"} hover:bg-faint/45 active:bg-faint/60 active:scale-90 motion-reduce:active:scale-100 transition duration-120 ease-out motion-reduce:transition-none focus-visible:outline-2 focus-visible:outline-ring`}
      >
        <Icon name="x" size={12} tone="default" class="opacity-75" />
      </BaseButton>
    </View>
  );
}

/** A search field: a magnifier, the input, and a clear button while it holds text. */
export function SearchField(props: {
  value: string;
  onChange: (value: string) => void;
  placeholder: string;
  /** What is searched, for screen readers. */
  label: string;
  onSubmit?: () => void;
  autoFocus?: boolean;
  ref?: (input: InputRef) => void;
  /** On a glass bar: no well of its own, the bar is the field (iOS 26's search). */
  bare?: boolean;
  /** `lg`: a page's one field (the search page's), a step taller with larger text. */
  size?: "md" | "lg";
  testID?: string;
  class?: string;
}) {
  const large = () => props.size === "lg";
  const focused = signal(false);
  let input: InputRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  return (
    <View
      // A page's field (`lg`) is a card-white field with an edge that turns to the focus color as it takes the keys.
      class={`flex-row items-center gap-2 ${pointer ? "rounded-(--radius)" : "rounded-full"} ${props.bare ? "" : large() ? `border bg-card ${transition.wash} ${focused() ? "border-ring/75 outline-3 outline-ring/15" : "border-input"}` : "bg-well"} ${large() ? (pointer ? "min-h-9 px-3" : "min-h-11 px-3.5") : pointer ? "min-h-8 px-2.5" : props.bare ? "min-h-10 px-3" : "min-h-10 px-3.5"} ${props.class ?? ""}`}
      style={{ borderCurve: "continuous" }}
    >
      <Icon name="search" size={large() || !pointer ? 16 : 14} tone="muted" />
      <Input
        ref={(node) => {
          input = node;
          props.ref?.(node);
        }}
        value={props.value}
        onChange={({ value }) => props.onChange(value)}
        onSubmit={() => {
          // The keyboard's Search key puts the keyboard away, as iOS's search does: the results are there.
          if (!pointer) input?.blur();
          props.onSubmit?.();
        }}
        placeholder={props.placeholder}
        returnKeyType="search"
        submitBehavior="submit"
        autoCapitalize="none"
        autoCorrect={false}
        autoFocus={autoFocus}
        onFocus={() => focused.set(true)}
        onBlur={() => focused.set(false)}
        accessibilityLabel={props.label}
        testID={props.testID}
        class={`flex-1 bg-transparent text-foreground ${accentCaret} ${pointer ? "placeholder:text-faint" : "placeholder:text-muted-foreground"} ${pointer ? (large() ? "text-[15px]" : "text-sm") : "text-base"}`}
      />
      <If when={props.value}>
        <ClearButton onPress={() => props.onChange("")} />
      </If>
    </View>
  );
}

/** What looks like a search field and opens the search page, on glass at the foot of a phone's list, where a thumb is. */
export function SearchTrigger(props: { label: string; onPress: () => void; testID?: string }) {
  return (
    <BaseButton
      onPress={props.onPress}
      accessibilityLabel={props.label}
      testID={props.testID}
      style={glass("regular", undefined, true)}
      class={`min-h-12 flex-row items-center gap-2.5 rounded-full px-4 ${glassFill} ${liquidGlass ? "" : "active:opacity-60"} focus-visible:outline-2 focus-visible:outline-ring`}
    >
      <Icon name="search" size={18} tone="default" />
      <Text class="flex-1 text-[17px] text-muted-foreground">{props.label}</Text>
    </BaseButton>
  );
}

/** Several lines of text: the composer's editor (`bare`, on its card) or a comment box (`field`). Grows with its
 * text between the heights its caller's layout gives it. */
export function TextArea(props: {
  value: string;
  onChange: (value: string) => void;
  /** What it holds, for screen readers. */
  label: string;
  placeholder?: string;
  variant?: "bare" | "field";
  /** Return sends (`"submit"`; Shift+Return still breaks the line on the desktops) or breaks the line. */
  submitBehavior?: "submit" | "newline";
  onSubmit?: () => void;
  onFocus?: () => void;
  onBlur?: () => void;
  autoFocus?: boolean;
  ref?: (input: InputRef) => void;
  testID?: string;
  /** Grows with its text up to this height in points, then scrolls (a height the caller measures from the window). */
  maxHeight?: number;
  /** Takes the height its layout gives it and scrolls its own text, with this much room at its sides: a long text stays
   * drawn as it scrolls, where one as tall as its text in a scrolling page is laid out only after the page moved. */
  scrolls?: { gutter: number };
  /** What the user pasted: its text still goes in; pictures and files are the caller's (`files`). */
  onPaste?: (e: PasteEvent) => void;
  /** The caret or the selection moved (UTF-16 units). */
  onSelectionChange?: (selection: { start: number; end: number }) => void;
  /** Before the text changes: what was typed, `Backspace` or `Enter`. */
  onKeyPress?: (key: string) => void;
  /** An input method started or ended composing: until it ends, the text isn't the caller's to change. */
  onComposing?: (composing: boolean) => void;
  /** `reading`: the size a phone reads memos at (17pt), so writing one looks as reading it does. */
  /** `title`: the first line of a document, large and bold. */
  textSize?: "reading" | "title";
  /** Layout only: flex, min and max heights. */
  class?: string;
}) {
  const field = () => props.variant === "field";
  let input: InputRef | undefined;
  const autoFocus = focusesAtOnce(props.autoFocus, () => input?.focus());
  return (
    <Input
      ref={(node) => {
        input = node;
        props.ref?.(node);
      }}
      multiline
      value={props.value}
      onChange={({ value }) => props.onChange(value)}
      onSubmit={() => props.onSubmit?.()}
      submitBehavior={props.submitBehavior ?? "newline"}
      onFocus={props.onFocus}
      onBlur={props.onBlur}
      onPaste={props.onPaste}
      onSelectionChange={props.onSelectionChange}
      onKeyPress={({ key }) => props.onKeyPress?.(key)}
      onCompositionChange={({ composing }) => props.onComposing?.(composing)}
      pasteMaxSize={32 * 1024 * 1024}
      autoFocus={autoFocus}
      placeholder={props.placeholder}
      accessibilityLabel={props.label}
      testID={props.testID}
      scrollbar={props.maxHeight !== undefined || props.scrolls !== undefined}
      style={props.scrolls ? { paddingHorizontal: props.scrolls.gutter } : props.maxHeight !== undefined ? { maxHeight: props.maxHeight, ...(!pointer && field() ? { borderCurve: "continuous" as const } : {}) } : !pointer && field() ? { borderCurve: "continuous" } : undefined}
      class={`${props.textSize === "reading" && !pointer ? "leading-[1.55]" : "leading-relaxed"} text-foreground ${accentCaret} ${pointer ? "placeholder:text-faint" : "placeholder:text-muted-foreground"} ${props.textSize === "title" ? `font-semibold tracking-tight ${pointer ? "text-xl" : "text-2xl"}` : pointer ? "text-sm" : props.textSize === "reading" ? "text-[17px]" : "text-base"} ${
        field()
          ? `${pointer ? "rounded-(--radius)" : "rounded-(--radius-card)"} border border-input bg-card px-3 py-2 focus:border-ring ${transition.wash}`
          : "bg-transparent px-1"
      } ${props.class ?? ""}`}
    />
  );
}
