// The picture of an HTML page on its card (docs/architecture/artifacts.md "HTML pages"): drawn off screen by the native
// module, one at a time, and kept only in memory, so nothing of a paired Mac's pages stays on this device.

import { colorScheme, platform, signal, untracked } from "nsh";
import { type Artifact, currentHub, drawPage, requestOf } from "./agent";
import { pageDocument } from "./page-document";
import { pageTheme } from "./page-theme";
import { pointer } from "./ui/size";

/** The part of the page a picture shows, in points: its top, as wide as the card is about to be. */
export const PICTURE = pointer ? { width: 640, height: 300 } : { width: 360, height: 210 };

/** The most pictures kept: those of the pages seen last. */
const KEPT = 24;

/** `uri` is null once drawing it failed. */
type Picture = { of: string; uri: string | null };
const pictures = signal<Record<string, Picture>>({});
const asked = new Map<string, string>();
let last: Promise<unknown> = Promise.resolve();

const keyOf = (artifact: Artifact) => `${currentHub() ?? ""}/${artifact.botId}/${artifact.id}`;
const versionOf = (artifact: Artifact) => `${artifact.rev}:${colorScheme()}`;

/** Whether this device can draw one: Android shows the native card. */
export const drawsPictures = platform.os === "ios" || platform.os === "macos";

/** The page's picture: an earlier one until its own is ready, undefined before the first, null when there is none. */
export function pictureOf(artifact: Artifact): string | null | undefined {
	return drawsPictures ? pictures()[keyOf(artifact)]?.uri : null;
}

/** Draws the page as it is now, unless it was already. */
export function wantPicture(artifact: Artifact): void {
	const [key, of] = [keyOf(artifact), versionOf(artifact)];
	if (!drawsPictures || asked.get(key) === of) return;
	asked.set(key, of);
	const theme = pageTheme();
	// Its own bot and device, whichever is on screen by its turn: another device has an artifact of the same ID.
	const hub = currentHub();
	last = last.then(async () => {
		// Changed again while it waited: only the latest is drawn.
		if (asked.get(key) !== of) return;
		let uri: string | null = null;
		try {
			const { html } = await requestOf<{ html: string }>(artifact.botId, hub, "artifact-page", { id: artifact.id });
			uri = await drawPage(pageDocument(artifact.title, html, { model: artifact.model, theme, readOnly: true }), PICTURE.width, PICTURE.height);
		} catch (error) {
			console.error("page picture", error);
		}
		const { [key]: earlier, ...others } = untracked(pictures);
		const kept = Object.entries(others).slice(-(KEPT - 1));
		for (const gone of Object.keys(others).slice(0, -(KEPT - 1))) asked.delete(gone);
		pictures.set({ ...Object.fromEntries(kept), [key]: { of, uri: uri ?? earlier?.uri ?? null } });
	});
}
