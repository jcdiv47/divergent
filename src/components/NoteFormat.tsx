// Writing Markdown in a note (docs/DESIGN.md "Writing a note"): what formats the text, from a bar over a phone's keyboard,
// a row of tools on the Mac and the keyboard's shortcuts, and lists that go on with Return. What a command does to the
// text is src/markdown-edit.ts; here it reaches the input, always as one edit of the user's, so it is undone as one.

import { cleanup, computed, effect, type InputRef, keymap, platform, Scroll, signal, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { applied, type Command, difference, type Edit, format, type Formatting, formattingAt, newline, type Selection } from "../markdown-edit";
import { Arrive, distance, GlassBar, type IconName, IconButton, pointer } from "../ui";

const TOOLS: { command: Command; icon: IconName; keys: string }[] = [
	{ command: "heading", icon: "heading", keys: "mod+shift+h" },
	{ command: "bold", icon: "bold", keys: "mod+b" },
	{ command: "italic", icon: "italic", keys: "mod+i" },
	{ command: "bulleted", icon: "list", keys: "mod+shift+8" },
	{ command: "numbered", icon: "list-ordered", keys: "mod+shift+7" },
	{ command: "checklist", icon: "list-todo", keys: "mod+shift+9" },
	{ command: "outdent", icon: "list-indent-decrease", keys: "shift+tab" },
	{ command: "indent", icon: "list-indent-increase", keys: "tab" },
	{ command: "link", icon: "link", keys: "mod+k" },
	{ command: "quote", icon: "text-quote", keys: "mod+shift+." },
	{ command: "code", icon: "code", keys: "mod+e" },
	{ command: "strikethrough", icon: "strikethrough", keys: "mod+shift+x" },
];

const moves = (command: Command) => command === "indent" || command === "outdent";

export type NoteFormat = {
	/** For the text's input. */
	input: {
		ref: (input: InputRef) => void;
		onChange: (value: string) => void;
		onSelectionChange: (selection: Selection) => void;
		onKeyPress: (key: string) => void;
		onComposing: (composing: boolean) => void;
		onFocus: () => void;
		onBlur: () => void;
	};
	focused: () => boolean;
	at: () => Formatting;
	run: (command: Command) => void;
	focus: () => void;
	hideKeyboard: () => void;
};

/** Formats the text an input holds. `onChange` hears the text as it changes, by hand or by a command; `shown` is whether
 * the input is there. */
export function noteFormat(text: () => string, onChange: (text: string) => void, shown: () => boolean): NoteFormat {
	let input: InputRef | undefined;
	let composing = false;
	/** Return was typed in a list: what the text is once the line is broken, and what it is to be. */
	let returned: { broken: string; edit: Edit; text: string } | undefined;
	const caretIn = signal(false);
	const focused = () => shown() && caretIn();
	const selected = signal<Selection | null>(null);
	/** Where the caret is, or the end of a text it was never in. */
	const selection = (): Selection => {
		const end = text().length;
		const { start, end: to } = selected() ?? { start: end, end };
		return { start: Math.min(start, end), end: Math.min(to, end) };
	};
	const at = computed(() => formattingAt(text(), selection()));

	/** Replaces a range as typing would. A new `value` would lose the undo history and move the page. */
	const write = (edit: Edit) => {
		if (!input) return;
		if (!untracked(focused)) input.focus();
		if (edit.insert !== "" || edit.from !== edit.to) {
			input.setSelection(edit.from, edit.to);
			input.insertText(edit.insert);
		}
		input.setSelection(edit.start, edit.end);
	};
	/** What an input method composes isn't text yet. Android composes every word, and takes it as typed first. */
	const busy = () => composing && platform.os !== "android";
	const run = (command: Command) =>
		untracked(() => {
			const edit = busy() ? null : format(text(), selection(), command);
			if (edit) write(edit);
		});

	effect(() => {
		if (!focused()) return;
		cleanup(keymap.bind(Object.fromEntries(TOOLS.filter(({ command }) => !moves(command)).map(({ command, keys }) => [keys, () => run(command)])), { when: "always" }));
	});
	// Tab goes on to the next field, and Return is the input's own, but in a list.
	const inList = computed(() => focused() && at().list);
	effect(() => {
		if (!inList()) return;
		cleanup(keymap.bind(Object.fromEntries(TOOLS.filter(({ command }) => moves(command)).map(({ command, keys }) => [keys, () => run(command)])), { when: "always", repeat: true }));
	});
	const continues = computed(() => platform.desktop && focused() && at().continues);
	effect(() => {
		if (!continues()) return;
		const enter = () =>
			untracked(() => {
				const edit = newline(text(), selection());
				if (edit) write(edit);
				else input?.insertText("\n");
			});
		cleanup(keymap.bind("enter", enter, { when: "always", repeat: true }));
	});

	return {
		input: {
			// The input before this one may have gone with the caret in it, which it doesn't say.
			ref: (node) => {
				input = node;
				composing = false;
				caretIn.set(false);
			},
			onChange: (value) => {
				onChange(value);
				const then = returned;
				returned = undefined;
				if (then?.broken === value) write({ ...then.edit, ...difference(value, then.text) });
			},
			onSelectionChange: selected.set,
			// A software keyboard has no key to take: the line is broken first, then the list goes on.
			onKeyPress: (key) => {
				returned = undefined;
				if (platform.desktop || key !== "Enter" || busy()) return;
				untracked(() => {
					const { start, end } = selection();
					const edit = newline(text(), { start, end });
					if (edit) returned = { broken: `${text().slice(0, start)}\n${text().slice(end)}`, edit, text: applied(text(), edit) };
				});
			},
			onComposing: (on) => (composing = on),
			onFocus: () => caretIn.set(true),
			onBlur: () => caretIn.set(false),
		},
		focused,
		at,
		run,
		focus: () => input?.focus(),
		hideKeyboard: () => input?.blur(),
	};
}

function Tools(props: { format: NoteFormat }) {
	return (
		<Each of={TOOLS} key={(tool) => tool.command}>
			{(tool) => {
				const { command, icon, keys } = untracked(tool);
				return (
					<IconButton
						icon={icon}
						label={t(`notes.format.${command}`)}
						size={pointer ? "sm" : "md"}
						selected={props.format.at().has.has(command)}
						// In a code block everything is shown as it is written.
						disabled={moves(command) ? !props.format.at().list : command !== "code" && props.format.at().block}
						// Its shortcut reaches it, so Tab goes from the tags to the text.
						focusable={pointer ? false : undefined}
						shortcut={pointer ? keymap.label(keys) : undefined}
						onPress={() => props.format.run(command)}
						testID={`format-${command}`}
					/>
				);
			}}
		</Each>
	);
}

/** The Mac's row of tools, above the text. */
export function FormatTools(props: { format: NoteFormat }) {
	return (
		<View role="toolbar" accessibilityLabel={t("notes.format.label")} class="flex-row items-center gap-0.5" testID="format-tools">
			<Tools format={props.format} />
		</View>
	);
}

/** The tools of a phone or a tablet, on glass over the keyboard while the text has the caret. */
export function FormatBar(props: { format: NoteFormat }) {
	return (
		<If when={props.format.focused()}>
			<Arrive from={distance.label} class="w-full max-w-[640px] self-center px-3 py-2">
				<GlassBar shape="capsule" testID="format-bar">
					{/* A tap on it never puts the keyboard away. */}
					<Scroll horizontal scrollbar={false} fadingEdgeLength={16} keyboardShouldPersistTaps="always" accessibilityLabel={t("notes.format.label")} class="flex-1 rounded-full" contentClass="flex-row gap-0.5">
						<Tools format={props.format} />
					</Scroll>
					<IconButton icon="keyboard-down" label={t("notes.format.hideKeyboard")} onPress={props.format.hideKeyboard} testID="format-hide-keyboard" />
				</GlassBar>
			</Arrive>
		</If>
	);
}
