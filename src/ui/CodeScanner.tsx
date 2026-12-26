// The camera that reads a pairing code (ext/divergent-native/src/scanner.rs), on iPhone and iPad: a square of the camera's
// picture, or in its place why there is none.

import { nativeComponent, platform, signal, Text, View } from "nsh";
import { AppSettings } from "nsh/mobile";
import { t } from "nsh/i18n";
import { Button } from "./Button";
import { transition } from "./motion";

type CameraState = "starting" | "scanning" | "denied" | "unavailable" | "system";

const NativeCodeScanner = nativeComponent<{ label?: string }, { state: { state: CameraState }; code: { text: string }; other: null }>("divergent.code-scanner", {
  props: ["label"],
  events: ["state", "code", "other"],
});

/** Shows the camera and calls `onCode` with a pairing code it sees, `onOther` for any other code. The system asks for the
 * camera the first time; the camera is on only while this is on screen. */
export function CodeScanner(props: { label: string; onCode: (text: string) => void; onOther: () => void; testID?: string }) {
  // Android has no scanner of the app's own: its camera app opens the link.
  const camera = signal<CameraState>(platform.os === "android" ? "system" : "starting");
  const without = () => ["denied", "unavailable", "system"].includes(camera());
  return (
    <If
      when={!without()}
      else={
        <View class="items-center gap-3 rounded-(--radius-card) bg-well p-5">
          <Text class="text-center text-[13px] text-muted-foreground">{camera() === "denied" ? t("scanner.denied") : camera() === "system" ? t("scanner.system") : t("scanner.unavailable")}</Text>
          <If when={camera() === "denied"}>
            <Button label={t("scanner.openSettings")} size="sm" variant="secondary" onPress={() => void AppSettings.open().catch(() => {})} testID="scanner-settings" />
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
