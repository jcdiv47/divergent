// Passing messages: the library's `toast()` from anywhere, drawn by `AppToaster` in the window in front, and `toastError`
// for what failed. The library draws one stack at a time and lets its time run while its window has the keyboard, so the
// stack is that of the window the person is in, and a message goes with the window it was shown in.

import { cleanup, computed, effect, keyboardFrame, safeArea, signal, untracked } from "nsh";
import { isAvailable as desktopAvailable, Window } from "nsh/desktop";
import { dismissToast, toast, Toaster } from "nsh-ui";
import { haptics } from "./haptics";
import { pointer } from "./size";

/** On phones, the room a toast leaves for the composer under it. */
const BOTTOM_BAR = 72;

/** How long dismissed toasts take to go, with room to spare: the library's 200 ms, checked every 50. */
const LEAVING = 300;

/** The windows that can draw the toasts, oldest first. */
const windows = signal<string[]>([]);

/** The window with the keyboard; while the app is behind others the one that had it last, else the one opened last. */
const front = computed<string | undefined>((previous) => {
  const open = windows();
  const focused = desktopAvailable ? open.find((id) => Window.get(id)?.state()?.focused) : undefined;
  return focused ?? (previous !== undefined && open.includes(previous) ? previous : open.at(-1));
});

/** The window that draws them. None for a moment as another takes over: a second `Toaster` beside the first draws nothing. */
const drawing = signal<string | undefined>(undefined);
effect(() => {
  const next = front();
  untracked(() => {
    if (drawing() === next) return;
    if (drawing() === undefined) return drawing.set(next);
    // Never over another window's own controls: Quick Ask is hardly taller than a message. The old ones finish leaving in
    // their own window first, or the next would draw what is left of them.
    dismissToast();
    setTimeout(() => {
      if (untracked(drawing) === untracked(front)) return;
      drawing.set(undefined);
      setTimeout(() => drawing.set(untracked(front)), 0);
    }, LEAVING);
  });
});

/** Where toasts show in a window, named by the window's id: once in each. */
export function AppToaster(props: { window?: string }) {
  const id = props.window ?? "main";
  windows.update((all) => [...all, id]);
  cleanup(() => windows.update((all) => all.filter((other) => other !== id)));
  /** Above the composer, and above the keyboard while it shows. */
  const offset = () => (pointer ? {} : { bottom: Math.max(0, keyboardFrame().height - safeArea().bottom) + BOTTOM_BAR });
  return (
    <If when={drawing() === id}>
      <Toaster offset={offset()} />
    </If>
  );
}

/** Shows a failure as a toast. */
export function toastError(title: string, description?: string): void {
  haptics.notify("error");
  void toast(title, { description, kind: "error", duration: 6000 });
}
