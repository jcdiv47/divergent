// Passing messages: `toast(...)` from anywhere, shown by `<Toaster />` (placed once, by the app shell). A
// `ToastManager` keeps the toasts and their lifecycle, a `ToastStack` lays them out, each is a `Toast`.

import { cleanup, keyboardFrame, Overlay, safeArea, signal, Text, View } from "nsh";
import { isAvailable as desktopAvailable, Window } from "nsh/desktop";
import { Button as BaseButton, Toast as BaseToast, type ToastEntry, ToastManager, ToastStack } from "nsh/base";
import { glass, liquidGlass } from "./glass";
import { haptics } from "./haptics";
import { Icon } from "./Icon";
import { duration } from "./motion";
import { pointer } from "./size";

export interface ToastContent {
  title: string;
  description?: string;
  tone?: "default" | "error";
  /** A button that acts and closes it (Undo). */
  action?: { label: string; onPress: () => void };
  /** Milliseconds it stays (4000). */
  duration?: number;
}

const LIMIT = 3;
const TICK = 50;
/** On phones, the room a toast leaves for the floating capture bar under it. */
const BOTTOM_BAR = 72;

/** Toasts come, close ranks and go at the app's pace, not NSH's 400 ms. */
const pace = { duration: duration.base, exitDuration: duration.fast };
const manager = new ToastManager(pace);
const shown = signal<ToastEntry[]>([]);
const expanded = signal(false);
const contents = signal<Record<string, ToastContent & { window?: string }>>({});
/** The windows that draw toasts, oldest first. */
const windows: string[] = [];
let ticking: ReturnType<typeof setInterval> | undefined;
let count = 0;

function sync() {
  shown.set(manager.visible(LIMIT));
}

function tick() {
  const advanced = manager.advance(expanded());
  if (advanced.removed.length > 0) {
    const next = { ...contents() };
    for (const gone of advanced.removed) delete next[gone.id];
    contents.set(next);
  }
  if (advanced.changed) sync();
  if (manager.isEmpty() && ticking !== undefined) {
    clearInterval(ticking);
    ticking = undefined;
  }
}

/** The window a message belongs in: the one with the keyboard, else the one opened last. */
function currentToastWindow(): string | undefined {
  if (!desktopAvailable) return undefined;
  return windows.find((id) => Window.get(id)?.state()?.focused) ?? windows.at(-1);
}

/** Shows a passing message, on the desktops in the window it was asked from. */
export function toast(content: ToastContent): void {
  const id = `toast-${++count}`;
  contents.set({ ...contents(), [id]: { ...content, window: currentToastWindow() } });
  manager.push(id, id, { timeout: content.duration ?? 4000 });
  sync();
  ticking ??= setInterval(tick, TICK);
}

/** Shows a failure as a toast. */
export function toastError(title: string, description?: string): void {
  haptics.notify("error");
  toast({ title, description, tone: "error", duration: 6000 });
}

function dismiss(id: string) {
  manager.dismiss(id);
  sync();
  ticking ??= setInterval(tick, TICK);
}

function Item(props: { entry: ToastEntry }) {
  const content = () => contents()[props.entry.id] ?? { title: "" };
  const error = () => content().tone === "error";
  return (
    <BaseToast
      // Only a failure interrupts what a screen reader is saying.
      role={error() ? "alert" : "status"}
      transitionStatus={props.entry.status}
      accessibilityLabel={[content().title, content().description].filter(Boolean).join(". ")}
      onDismissRequest={() => dismiss(props.entry.id)}
      swipeDirection={pointer ? "right" : "down"}
      // Glass floating over the content, as every transient control.
      style={[{ borderCurve: "continuous" }, glass()]}
      // Classes rather than an inline transition, so `swipingClass` and reduced motion can switch it off: `transition`
      // covers opacity and transform (with colors and shadow), never layout, over `base` on the crisp `enter` curve, and leaves quicker on `exit`.
      class={`flex-row items-center gap-3 ${liquidGlass ? "" : "border border-border bg-popover shadow-lg shadow-shadow"} px-4 py-3 transition duration-240 ease-enter motion-reduce:transition-none ${pointer ? "rounded-(--radius-inner)" : "rounded-full"}`}
      // It rises in from the edge it sits on, and leaves the way a swipe takes it: right with a pointer, down on phones.
      startingClass="opacity-0 translate-y-3 scale-97"
      endingClass={`opacity-0 scale-97 duration-180 ease-exit ${pointer ? "translate-x-4" : "translate-y-3"}`}
      swipingClass="transition-none"
    >
      <If when={error()}>
        <Icon name="circle-alert" tone="destructive" />
      </If>
      <View class="flex-1 gap-0.5">
        <Text class="text-sm font-medium text-popover-foreground">{content().title}</Text>
        <If when={content().description}>
          <Text class="text-xs text-muted-foreground">{content().description}</Text>
        </If>
      </View>
      <If when={content().action}>
        <BaseButton
          onPress={() => {
            content().action?.onPress();
            dismiss(props.entry.id);
          }}
          style={{ borderCurve: "continuous" }}
          class="rounded-(--radius-tight) px-2 py-1 hover:bg-hover active:bg-pressed active:scale-97 motion-reduce:active:scale-100 transition duration-120 ease-out motion-reduce:transition-none focus-visible:outline-2 focus-visible:outline-ring"
        >
          <Text class="text-sm font-semibold text-primary">{content().action?.label}</Text>
        </BaseButton>
      </If>
    </BaseToast>
  );
}

/** Where toasts show: the bottom right corner with a pointer, across the bottom above the capture bar on phones. On the
 * desktops each window has its own, named by the window's id. */
export function Toaster(props: { window?: string }) {
  const id = props.window ?? "main";
  if (desktopAvailable) {
    windows.push(id);
    cleanup(() => windows.splice(windows.lastIndexOf(id), 1));
  }
  const mine = () => (desktopAvailable ? shown().filter((e) => (contents()[e.id]?.window ?? "main") === id) : shown());
  return (
    <Overlay
      style={
        pointer
          ? { pointerEvents: "box-none", left: 0, right: 0, bottom: 0, padding: 16, paddingBottom: safeArea().bottom + 16, alignItems: "flex-end" }
          : {
              pointerEvents: "box-none",
              left: 0,
              right: 0,
              bottom: 0,
              // Above the keyboard while it shows (a sheet's composer), else above the bottom bar.
              paddingBottom: Math.max(safeArea().bottom, keyboardFrame().height) + BOTTOM_BAR,
              paddingLeft: safeArea().left + 12,
              paddingRight: safeArea().right + 12,
              alignItems: "center",
            }
      }
    >
      <ToastStack
        placement={pointer ? "bottomRight" : "bottomCenter"}
        motion={pace}
        style={pointer ? { width: 340, maxWidth: "100%" } : { width: "100%", maxWidth: 480 }}
        onExpandedChange={({ expanded: open }) => expanded.set(open)}
        onCancel={() => {
          const newest = mine().filter((e) => e.status !== "ending").at(-1);
          if (newest) dismiss(newest.id);
        }}
      >
        <Each of={mine()} key={(e: ToastEntry) => e.id}>
          {(entry) => <Item entry={entry()} />}
        </Each>
      </ToastStack>
    </Overlay>
  );
}
