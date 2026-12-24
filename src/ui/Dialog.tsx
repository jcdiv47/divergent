// Decisions: `Dialog` for a short form, `confirm` for a consequential action (the platform's alert).

import { createMotion, effect, type JSX, platform, safeArea, signal, Text, untracked, View } from "nsh";
import { AlertDialog, Dialog as BaseDialog, Sheet as BaseSheet } from "nsh/base";
import { t } from "nsh/i18n";
import { Button, IconButton } from "./Button";
import { distance, duration, ease, scale } from "./motion";
import { pointer } from "./size";
import { Toaster } from "./Toast";

/** A titled dialog with a footer of actions (Cancel first, the commit last). It never outgrows its window: content that
 * may be taller goes in a `Scroll` with `shrink`, and the footer stays in view. */
export function Dialog(props: {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  title: string;
  description?: string;
  children: JSX.Element;
  /** The actions (Cancel first, the commit last); a form that holds its own leaves it out. */
  footer?: JSX.Element;
  testID?: string;
}) {
  // The layer only fades (and fades out again as it closes); the card also rises into place.
  const rise = createMotion();
  effect(() => {
    if (props.open) untracked(() => void rise.play({ keyframes: { translateY: [distance.row, 0], scale: [scale.enter, 1] }, duration: duration.slow, easing: ease.enter }));
  });
  return (
    <BaseDialog
      open={props.open}
      onOpenChange={(e) => props.onOpenChange(e.open)}
      style={{ transform: rise.transform }}
      accessibilityLabel={props.title}
      accessibilityDescription={props.description}
      animation="fade"
      presentation="formSheet"
      testID={props.testID}
      // The desktops do not dim the window behind a dialog: its edge and shadow set it apart. Phones dim.
      backdropClass={platform.desktop ? "bg-transparent" : "bg-scrim"}
      class="m-auto max-h-full w-105 max-w-full gap-4 rounded-(--radius-card) border border-border bg-popover p-5 shadow-xl shadow-shadow"
    >
      <View class="gap-1.5">
        <Text role="header" class="text-base font-semibold text-popover-foreground">{props.title}</Text>
        <If when={props.description}>
          <Text class="text-sm text-muted-foreground">{props.description}</Text>
        </If>
      </View>
      {props.children}
      <If when={props.footer}>
        <View class="flex-row justify-end gap-2">{props.footer}</View>
      </If>
    </BaseDialog>
  );
}

/** Asks before a consequential action with the platform's alert. Resolves true when the user chose `action`. */
export async function confirm(options: {
  title: string;
  description?: string;
  /** The verb of the action, e.g. "Delete". */
  action: string;
  destructive?: boolean;
}): Promise<boolean> {
  const { action } = await AlertDialog.show({
    title: options.title,
    description: options.description,
    actions: [
      { id: "cancel", label: t("common.cancel"), role: "cancel" },
      { id: "confirm", label: options.action, role: options.destructive ? "destructive" : "default" },
    ],
  });
  return action === "confirm";
}

/** A page of work over the page it came from, on phones: iOS's page sheet with its grabber (the screen behind it steps
 * back; a swipe down closes it). Its content draws its own head (the composer's ✕, title and ✓). */
export function PageSheet(props: {
  open: boolean;
  onClose: () => void;
  /** What it is, for screen readers. */
  label: string;
  children: JSX.Element;
  testID?: string;
}) {
  return (
    <BaseDialog
      open={props.open}
      onOpenChange={(e) => {
        if (!e.open) props.onClose();
      }}
      accessibilityLabel={props.label}
      presentation="pageSheet"
      grabber
      testID={props.testID}
      class="flex-1 bg-background"
      // Android has no page sheet: it covers the screen, its ground behind the status bar too.
      android={{ statusBarTranslucent: true }}
      style={platform.os === "android" ? { paddingTop: safeArea().top } : undefined}
    >
      {props.children}
      {/* An overlay draws over the root view it is in, so the app's own toasts sit under a sheet: the sheet shows them
          too (an upload that failed, the location that couldn't be found). */}
      <Toaster />
    </BaseDialog>
  );
}

/** A few things about what was pressed (a citation), on phones: a sheet as tall as what it holds. On iOS it is the
 * system's own, which comes up on its spring and follows a finger from any point of its way; Android has none, so there
 * it is drawn. */
export function ContentSheet(props: {
  open: boolean;
  onClose: () => void;
  /** What it is, for screen readers. */
  label: string;
  children: JSX.Element;
  testID?: string;
}) {
  const height = signal(0);
  const surface = "bg-grouped dark:bg-card";
  const body = () => (
    <View class="pt-4" style={{ paddingBottom: Math.max(safeArea().bottom, 20) }} onLayout={({ bounds }) => height.set(Math.ceil(bounds.size.height))}>
      {props.children}
    </View>
  );
  if (platform.os !== "ios")
    return (
      <BaseSheet
        open={props.open}
        onOpenChange={({ open }) => !open && props.onClose()}
        closeOnSwipe
        accessibilityLabel={props.label}
        popupClass={`rounded-t-(--radius-xl) ${surface}`}
        backdropClass="bg-scrim"
        testID={props.testID}
      >
        {body()}
      </BaseSheet>
    );
  return (
    <BaseDialog
      open={props.open}
      onOpenChange={(e) => {
        if (!e.open) props.onClose();
      }}
      accessibilityLabel={props.label}
      presentation="pageSheet"
      // UIKit adds the home indicator's room to a height of ours, and the content already ends above it.
      detents={[height() > 0 ? { height: height() - safeArea().bottom } : "medium"]}
      grabber
      testID={props.testID}
      class={`flex-1 ${surface}`}
    >
      {body()}
      <Toaster />
    </BaseDialog>
  );
}

/** A short form with one commit (name a view, make a token): a `Dialog` with Cancel and the commit at its foot on the
 * desktops; on phones a `PageSheet` with ✕, the title and a prominent ✓ at its head, as the composer's sheet, so the
 * keyboard never covers the actions. */
export function FormSheet(props: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: string;
  children: JSX.Element;
  /** The commit's verb ("Save view", "Create"): the desktop's button, the phone's ✓ for screen readers. */
  commitLabel: string;
  onCommit: () => void;
  busy?: boolean;
  disabled?: boolean;
  /** Only the commit (a result to acknowledge, "Done"): no Cancel. */
  commitOnly?: boolean;
  testID?: string;
  commitTestID?: string;
  cancelTestID?: string;
}) {
  if (pointer)
    return (
      <Dialog
        open={props.open}
        onOpenChange={(open) => !open && props.onClose()}
        title={props.title}
        description={props.description}
        testID={props.testID}
        footer={
          <>
            <If when={!props.commitOnly}>
              <Button label={t("common.cancel")} variant="secondary" onPress={props.onClose} testID={props.cancelTestID} />
            </If>
            <Button label={props.commitLabel} variant="primary" loading={props.busy} disabled={props.disabled} onPress={props.onCommit} testID={props.commitTestID} />
          </>
        }
      >
        {props.children}
      </Dialog>
    );
  return (
    <PageSheet open={props.open} onClose={props.onClose} label={props.title} testID={props.testID}>
      <View class="flex-1 gap-4 px-4 pt-5">
        {/* One 44-point row: ✕, the title, ✓, on one center line. */}
        <View class="min-h-11 flex-row items-center gap-2">
          <View class="w-12 items-start">
            <If when={!props.commitOnly}>
              <IconButton icon="x" label={t("common.cancel")} variant="glass" shape="round" onPress={props.onClose} testID={props.cancelTestID} />
            </If>
          </View>
          <Text role="header" class="flex-1 text-center text-[17px] font-semibold text-foreground">{props.title}</Text>
          <View class="w-12 items-end">
            <IconButton
              icon="check"
              label={props.commitLabel}
              variant="glassProminent"
              shape="round"
              loading={props.busy}
              disabled={props.disabled}
              onPress={props.onCommit}
              testID={props.commitTestID}
            />
          </View>
        </View>
        <If when={props.description}>
          <Text class="px-1 text-[15px] leading-snug text-muted-foreground">{props.description}</Text>
        </If>
        {props.children}
      </View>
    </PageSheet>
  );
}
