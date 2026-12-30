// Decisions and short work over a page: `TitledDialog` and `FormSheet` on the library's `Dialog`; `confirm`, the system's
// own alert; and the system's page sheets on phones (`PageSheet`, `ContentSheet`), which the library leaves to the app.

import { type JSX, platform, safeArea, signal, Text, View } from "nsh";
import { AlertDialog, Dialog as BaseDialog, Sheet as BaseSheet } from "nsh/base";
import { Button, Dialog, DialogContent, DialogDescription, DialogFooter, DialogHeader, DialogTitle, ToasterOutlet } from "nsh-ui";
import { t } from "nsh/i18n";
import { IconButton } from "./IconButton";
import { pointer } from "./size";

/** A titled dialog with a footer of actions (Cancel first, the commit last). It never outgrows its window: content that
 * may be taller goes in a `Scroll` with `shrink`, and the footer stays in view. */
export function TitledDialog(props: { open: boolean; onClose: () => void; title: string; description?: string; children: JSX.Element; footer?: JSX.Element; testID?: string }) {
  return (
    <Dialog open={props.open} onOpenChange={({ open }) => !open && props.onClose()}>
      <DialogContent class="max-w-110" testID={props.testID}>
        <DialogHeader>
          <DialogTitle>{props.title}</DialogTitle>
          <If when={props.description}>
            <DialogDescription>{props.description}</DialogDescription>
          </If>
        </DialogHeader>
        {props.children}
        <If when={props.footer}>
          <DialogFooter>{props.footer}</DialogFooter>
        </If>
      </DialogContent>
    </Dialog>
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
 * back; a swipe down closes it). Its content draws its own head. */
function PageSheet(props: { open: boolean; onClose: () => void; /** What it is, for screen readers. */ label: string; children: JSX.Element; testID?: string }) {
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
      {/* A sheet draws over the root view it is in, and the app's toasts with it. */}
      <ToasterOutlet />
    </BaseDialog>
  );
}

/** A few things about what was pressed (a citation), on phones: a sheet as tall as what it holds, with its title and a
 * close button. On iOS it is the system's own, which comes up on its spring and follows a finger from any point of its
 * way; Android has none, so there it is drawn. */
export function ContentSheet(props: { open: boolean; onClose: () => void; title: string; children: JSX.Element; testID?: string; closeTestID?: string }) {
  const height = signal(0);
  const body = () => (
    <View class="gap-3 px-4 pt-4" style={{ paddingBottom: Math.max(safeArea().bottom, 20) }} onLayout={({ bounds }) => height.set(Math.ceil(bounds.size.height))}>
      <View class="flex-row items-center gap-2">
        <View class="w-11" />
        <Text role="header" class="flex-1 truncate text-center text-lg font-semibold text-foreground">{props.title}</Text>
        <IconButton icon="x" label={t("common.close")} variant="secondary" onPress={props.onClose} testID={props.closeTestID} />
      </View>
      {props.children}
    </View>
  );
  if (platform.os !== "ios")
    return (
      <BaseSheet
        open={props.open}
        onOpenChange={({ open }) => !open && props.onClose()}
        closeOnSwipe
        accessibilityLabel={props.title}
        popupClass="rounded-t-(--dialog-radius) bg-sheet"
        backdropClass="bg-overlay"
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
      accessibilityLabel={props.title}
      presentation="pageSheet"
      // UIKit adds the home indicator's room to a height of ours, and the content already ends above it.
      detents={[height() > 0 ? { height: height() - safeArea().bottom } : "medium"]}
      grabber
      testID={props.testID}
      class="flex-1 bg-sheet"
    >
      {body()}
      <ToasterOutlet />
    </BaseDialog>
  );
}

/** A short form with one commit (name a bot, join a space): a dialog with Cancel and the commit at its foot on the
 * desktops; on phones a page sheet with ✕, the title and a prominent ✓ at its head, so the keyboard never covers the
 * actions. */
export function FormSheet(props: {
  open: boolean;
  onClose: () => void;
  title: string;
  description?: string;
  children: JSX.Element;
  /** The commit's verb ("Create Bot"): the desktop's button, the phone's ✓ for screen readers. */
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
      <TitledDialog
        open={props.open}
        onClose={props.onClose}
        title={props.title}
        description={props.description}
        testID={props.testID}
        footer={
          <>
            <If when={!props.commitOnly}>
              <Button variant="outline" onPress={props.onClose} testID={props.cancelTestID}>{t("common.cancel")}</Button>
            </If>
            <Button loading={props.busy} disabled={props.disabled} onPress={props.onCommit} testID={props.commitTestID}>{props.commitLabel}</Button>
          </>
        }
      >
        {props.children}
      </TitledDialog>
    );
  return (
    <PageSheet open={props.open} onClose={props.onClose} label={props.title} testID={props.testID}>
      <View class="flex-1 gap-4 px-4 pt-5">
        {/* One row: ✕, the title, ✓, on one center line. */}
        <View class="min-h-11 flex-row items-center gap-2">
          <View class="w-12 items-start">
            <If when={!props.commitOnly}>
              <IconButton icon="x" label={t("common.cancel")} variant="glass" onPress={props.onClose} testID={props.cancelTestID} />
            </If>
          </View>
          <Text role="header" class="flex-1 text-center text-lg font-semibold text-foreground">{props.title}</Text>
          <View class="w-12 items-end">
            <IconButton icon="check" label={props.commitLabel} variant="glassProminent" loading={props.busy} disabled={props.disabled} onPress={props.onCommit} testID={props.commitTestID} />
          </View>
        </View>
        <If when={props.description}>
          <Text class="px-1 text-sm text-muted-foreground">{props.description}</Text>
        </If>
        {props.children}
      </View>
    </PageSheet>
  );
}
