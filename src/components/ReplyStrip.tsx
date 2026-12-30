// What a message being written replies to (docs/architecture/app.md "Replying to a message"): who wrote it and one line of
// it above the field, with a way to cancel. A Thread's composer and a room's share it.

import { Text, View } from "nsh";
import { t } from "nsh/i18n";
import { Icon, IconButton } from "../ui";

export function ReplyStrip(props: { /** "Replying to <who>: <text>". */ words: string; onCancel: () => void; disabled?: boolean; testID?: string }) {
	return (
		<View class="flex-row items-center gap-2 rounded-(--radius-lg) bg-fill px-3 py-1.5" style={{ borderCurve: "continuous" }} testID={props.testID}>
			<Icon name="corner-down-right" size={13} tone="muted" />
			<Text class="flex-1 text-xs text-muted-foreground line-clamp-1">{props.words}</Text>
			<IconButton icon="x" label={t("room.cancelReply")} size="sm" disabled={props.disabled} onPress={props.onCancel} testID="cancel-reply" />
		</View>
	);
}
