// The Library's own part (docs/architecture/app.md "Library"): the links said in a Thread, and what you starred. Its photos
// and files are the vault's.

import { defineDoc } from "@earendil-works/pi-durable";
import type { RecallDoc } from "./recall.ts";
import { looksSecret } from "./vault.ts";

/** An address said in the Thread: when it last was, in which entry, and by whom. */
export type LibraryLink = { url: string; title?: string; at: number; entry: number; mine: boolean };

/** What you starred, by bot, the latest first: `file:<id>` or `link:<address>`. */
export type LibraryState = { starred: Record<string, string[]>; [key: string]: any };

export const LibraryDoc = defineDoc<LibraryState>({
	kind: "app.library",
	version: 1,
	scope: "session",
	initial: () => ({ starred: {} }),
	checkpointWhen: () => false,
});

/** Longer than any address worth opening: what is past it is no link. */
const ADDRESS_LIMIT = 4096;
/** The most links the Library shows, and the most stars a bot's keeps. */
export const LINK_LIMIT = 500;
export const STAR_LIMIT = 500;
/** The most photos and files it shows. */
export const FILE_LIMIT = 500;
/** What a star may be on, and how long its name may be: an address is the longest. A file without an ID goes by its path. */
export const starrable = (item: string) => item.length <= ADDRESS_LIMIT + 8 && /^(file|link):\S[^\n]*$/.test(item);

/** `[title](address)`, with balanced brackets in the address; or an address by itself, up to a space, a quote or CJK
 * punctuation. */
const LINK = /\[((?:[^[\]]|\[[^[\]]*\])*)\]\(<?(https?:\/\/(?:[^\s()<>]|\([^\s()<>]*\))+)>?(?:\s+(?:"[^"]*"|'[^']*'))?\s*\)|https?:\/\/[^\s<>"'`|，。、；：！？（）《》〈〉「」『』【】]+/gi;
/** Code holds addresses to run, not to open. */
const CODE = /^[ \t]*(```|~~~)[\s\S]*?(?:^[ \t]*\1|(?![\s\S]))|(`+)[^`][\s\S]*?\2/gm;

const OPENING: Record<string, string> = { ")": "(", "]": "[", "}": "{" };

/** An address without what the sentence around it added: its last full stop, a bracket it never opened, emphasis. */
function trimmed(url: string): string {
	const count: Record<string, number> = {};
	for (const c of url) count[c] = (count[c] ?? 0) + 1;
	let end = url.length;
	for (; end > 0; end--) {
		const last = url[end - 1]!;
		const opening = OPENING[last];
		if (opening ? count[last]! <= (count[opening] ?? 0) : !/[.,;:!?*_~]/.test(last)) break;
		count[last]!--;
	}
	return url.slice(0, end);
}

/** A link's words, when they say more than its address or a footnote's number does. */
function named(words: string | undefined): string | undefined {
	const title = (words ?? "").replace(/[*_`~]|!?\[|\]/g, "").replace(/\s+/g, " ").trim();
	return /\p{L}{2}/u.test(title) && !/^(https?:\/\/|www\.)/i.test(title) ? title.slice(0, 200) : undefined;
}

/** The web addresses in a text, in order. One that signs in by itself (`user:password@`) or holds a key is left out. */
export function linksIn(text: string): { url: string; title?: string }[] {
	const found: { url: string; title?: string }[] = [];
	for (const m of text.replace(CODE, " ").matchAll(LINK)) {
		const url = m[2] ?? trimmed(m[0]);
		if (!/^https?:\/\/[^/?#@]+(?:[/?#]|$)/i.test(url) || url.length > ADDRESS_LIMIT || looksSecret(url)) continue;
		const title = named(m[1]);
		found.push(title ? { url, title } : { url });
	}
	return found;
}

/** The same page however it was written: the case of its host, a `/` at its end. */
const same = (url: string) => url.replace(/^https?:\/\/[^/?#]+/i, (host) => host.toLowerCase()).replace(/\/$/, "");

/** Each link said in a Thread once, the latest first, from its messages in that order. */
export function linksSaid(docs: Iterable<RecallDoc>, limit = LINK_LIMIT): LibraryLink[] {
	const links = new Map<string, LibraryLink>();
	for (const doc of docs) {
		for (const { url, title } of linksIn(doc.text)) {
			const key = same(url);
			const known = links.get(key);
			if (known) known.title ??= title;
			else if (links.size < limit) links.set(key, { url, ...(title && { title }), at: doc.at, entry: doc.entry, mine: doc.who === "you" });
		}
	}
	return [...links.values()];
}
