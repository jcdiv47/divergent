// The camera that reads a pairing code (ext/divergent-native/src/scanner.rs, scanner_android.rs), on phones and tablets: a square of the camera's
// picture, or in its place why there is none.

import { effect, lifecycle, nativeComponent, signal, Text, View } from "nsh";
import { AppSettings } from "nsh/mobile";
import { t } from "nsh/i18n";
import { Button } from "./Button";
import { transition } from "./motion";

type CameraState = "starting" | "scanning" | "denied" | "unavailable";

const NativeCodeScanner = nativeComponent<{ label?: string }, { state: { state: CameraState }; code: { text: string }; other: null }>("divergent.code-scanner", {
  props: ["label"],
  events: ["state", "code", "other"],
});

/** Shows the camera and calls `onCode` with a pairing code it sees, `onOther` for any other code. The system asks for the
 * camera the first time; the camera is on only while this is on screen. */
export function CodeScanner(props: { label: string; onCode: (text: string) => void; onOther: () => void; testID?: string }) {
  const camera = signal<CameraState>("starting");
  // Back from the system's settings, it looks again: Android doesn't restart an app whose permissions changed.
  let left = false;
  effect(() => {
    if (lifecycle() !== "active" || !left) return;
    left = false;
    camera.set("starting");
  });
  const settings = () => {
    left = true;
    AppSettings.open().catch(() => {
      left = false;
    });
  };
  const without = () => ["denied", "unavailable"].includes(camera());
  return (
    <If
      when={!without()}
      else={
        <View class="items-center gap-3 rounded-(--radius-card) bg-well p-5">
          <Text class="text-center text-[13px] text-muted-foreground">{camera() === "denied" ? t("scanner.denied") : t("scanner.unavailable")}</Text>
          <If when={camera() === "denied"}>
            <Button label={t("scanner.openSettings")} size="sm" variant="secondary" onPress={settings} testID="scanner-settings" />
          </If>
        </View>
      }
    >
      <View class="aspect-square w-full max-w-72 self-center overflow-hidden rounded-(--radius-card) bg-well">
        <NativeCodeScanner
          label={props.label}
          onState={(e) => camera.set(e.state)}
          onCode={(e) => props.onCode(e.text)}
          onOther={() => props.onOther()}
          class={`size-full ${transition.fade} ${camera() === "scanning" ? "opacity-100" : "opacity-0"}`}
          testID={props.testID}
        />
      </View>
    </If>
  );
}
