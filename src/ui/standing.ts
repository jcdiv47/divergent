// When a field takes the keys by itself. The keyboard is a motion of its own, as large as a page's: it rises once the
// page it is for has stopped, and never beside it (docs/DESIGN.md "The list, places and Settings").

import { context, effect, untracked } from "nsh";

/** Whether the page around stands still in full view. A page that comes in with motion provides it; without one,
 * nothing moves. */
export const StandingContext = context<{ stands: () => boolean } | null>(null);

/** For a field's `autoFocus`: whether it takes the focus as it is made. On a page still coming in it doesn't: `focus`
 * runs once that page stands. Call it in the field's body. */
export function focusesAtOnce(asked: boolean | undefined, focus: () => void): boolean {
	const page = StandingContext();
	if (!asked || !page || untracked(page.stands)) return asked === true;
	let taken = false;
	effect(() => {
		if (taken || !page.stands()) return;
		taken = true;
		untracked(focus);
	});
	return false;
}
