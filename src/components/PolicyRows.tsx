// Before Changing Anything (docs/DESIGN.md "Navigation and Settings"): what a connection does before it changes something, as
// rows with a check, each with a sentence. Part of an editor's draft, saved with the rest of it.

import type { JSX } from "nsh";
import { t } from "nsh/i18n";
import { Group, Row } from "../ui";

export type Policy = "read" | "allow" | "review" | "ask";

/** `options`: those the connection takes, in the order they show. `children`: more rows of the same group. */
export function PolicyRows<T extends Policy>(props: { value: T; options: readonly T[]; onChange: (value: T) => void; note: string; children?: JSX.Element }) {
	return (
		<Group title={t("policy.title")} note={props.note}>
			<Each of={props.options} key={(value) => value}>
				{(value, i) => <Row first={i() === 0} title={t(`policy.name.${value() as Policy}`)} detail={t(`policy.detail.${value() as Policy}`)} checked={props.value === value()} onPress={() => props.onChange(value())} testID={`policy-${value()}`} />}
			</Each>
			{props.children}
		</Group>
	);
}
