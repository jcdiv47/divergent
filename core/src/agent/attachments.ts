// What a message of yours carries (docs/architecture/app.md "Attachments"): photos, text documents and the text of PDFs. They come in parts
// before the message that names them, are saved in the vault when it is sent, and reach the model as untrusted content.

import { native } from "../host/native.ts";
import type { Citation } from "./citations.ts";
import { citedInput } from "./citations.ts";
import { refuse } from "./said.ts";
import { fence } from "./tools.ts";
import { type Asset, looksSecret, type Vault } from "./vault.ts";

export type AttachmentKind = "photo" | "document";
/** What the Thread keeps of one: its file in the vault, by the ID in its sidecar. */
export type Attached = { id: string; name: string; kind: AttachmentKind };

/** The most a message carries. */
export const ATTACHMENT_LIMIT = 4;
/** The largest photo, after the app resized it, and the largest text. */
export const PHOTO_BYTES = 1 << 20;
export const TEXT_BYTES = 32 * 1024;
/** The largest PDF kept beside its text. */
export const PDF_BYTES = 8 << 20;
/** One part of a file on its way, in base64: a line of the tunnel holds it whole (devices.md "The tunnel"). */
export const PART_CHARS = 256 * 1024;
/** Files that came and wait for their message, the latest kept. */
const WAITING = 8;

type Upload = { name: string; parts: string[]; received: number; /** Its file, once a message carried it. */ saved?: Attached };
type Ready = { attached: Attached; type: string; data: string; text?: string };

const bytesOf = (data: string) => Math.floor((data.length * 3) / 4) - (data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0);

/** The text of a document, or nothing when it isn't text. */
function textIn(data: string): string | undefined {
	const binary = atob(data);
	const text = native.utf8Decode(Uint8Array.from(binary, (c) => c.charCodeAt(0)), true);
	return text === null || text === undefined || text.includes("\0") ? undefined : text.replace(/^\uFEFF/, "").replace(/\r\n?/g, "\n");
}

export class Uploads {
	private readonly waiting = new Map<string, Upload>();

	/** Takes one part of a file. The same file sent again starts over, unless a message already carried it. */
	add(botId: string, m: Record<string, unknown>): void {
		const id = String(m.id ?? "");
		const [part, parts] = [Number(m.part), Number(m.parts)];
		const data = String(m.data ?? "");
		// A PDF comes beside the text of its chosen pages, which is all the model gets of it.
		const original = m.original === true;
		const most = Math.ceil(((original ? PDF_BYTES : PHOTO_BYTES) * 4) / 3 / PART_CHARS) + 1;
		if (!/^[\w-]{1,64}$/.test(id) || !Number.isInteger(part) || !Number.isInteger(parts) || parts < 1 || part < 0 || part >= parts) throw refuse("error.attachment");
		if (parts > most || data.length > PART_CHARS) throw refuse("error.attachmentSize");
		if (this.waiting.get(`${botId}/${id}`)?.saved) return;
		const key = `${botId}/${id}${original ? "/original" : ""}`;
		let upload = this.waiting.get(key);
		if (part === 0) {
			this.waiting.delete(key);
			this.waiting.set(key, (upload = { name: String(m.name ?? ""), parts: [], received: 0 }));
			for (const old of this.waiting.keys()) {
				if (this.waiting.size <= WAITING) break;
				this.waiting.delete(old);
			}
		}
		if (upload === undefined || upload.parts.length !== part) throw refuse("error.attachment");
		upload.parts.push(data);
		upload.received = upload.parts.length === parts ? parts : 0;
	}

	/** Checks the files a message names and saves those that aren't yet, so a message that is stored always has them. */
	take(botId: string, named: unknown, vault: Vault, images: boolean): { ready: Ready[]; undo: () => void } {
		if (named === undefined || named === null) return { ready: [], undo: () => {} };
		if (!Array.isArray(named)) throw refuse("error.attachment");
		const ids = [...new Set(named.map(String))];
		if (ids.length > ATTACHMENT_LIMIT) throw refuse("error.attachmentLimit", { count: ATTACHMENT_LIMIT });
		// Every one is checked before any is written.
		const checked = ids.map((id) => {
			const upload = this.waiting.get(`${botId}/${id}`);
			if (upload === undefined || upload.received === 0) throw refuse("error.attachment");
			const data = upload.parts.join("");
			const type = data.startsWith("/9j/") ? "image/jpeg" : data.startsWith("iVBORw0KGgo") ? "image/png" : "text/plain";
			if (type !== "text/plain") {
				if (!images) throw refuse("error.noPhotos");
				if (bytesOf(data) > PHOTO_BYTES) throw refuse("error.attachmentSize");
				return { upload, kind: "photo" as const, type, data, text: undefined };
			}
			if (bytesOf(data) > TEXT_BYTES) throw refuse("error.documentSize", { count: TEXT_BYTES / 1024 });
			const text = textIn(data);
			if (text === undefined) throw refuse("error.notText", { name: upload.name });
			if (looksSecret(text) || looksSecret(upload.name)) throw refuse("vault.secret");
			const original = this.waiting.get(`${botId}/${id}/original`);
			if (original === undefined) return { upload, kind: "document" as const, type, data, text };
			const pdf = original.parts.join("");
			if (original.received === 0 || !pdf.startsWith("JVBERi") || bytesOf(pdf) > PDF_BYTES) throw refuse("error.attachment");
			return { upload, kind: "document" as const, type: "application/pdf", data: pdf, text };
		});
		const written: { upload: Upload; asset: Asset }[] = [];
		const undo = () => {
			for (const { upload, asset } of written) {
				vault.removeAsset(asset);
				upload.saved = undefined;
			}
		};
		try {
			const ready = checked.map(({ upload, kind, type, data, text }) => {
				if (upload.saved === undefined) {
					const asset = vault.saveAsset(botId, { name: upload.name, type, data, text });
					written.push({ upload, asset });
					upload.saved = { id: asset.id, name: asset.name, kind };
				}
				return { attached: upload.saved, type, data, text };
			});
			// Saved, a PDF needn't be held: a message sent again brings it again.
			for (const id of ids) this.waiting.delete(`${botId}/${id}/original`);
			return { ready, undo };
		} catch (error) {
			undo();
			throw error;
		}
	}
}

/** What the model reads: your message with its citations, then each file in a fence, and the photos as pictures. */
export function attachedInput(text: string, citations: readonly Citation[], files: readonly Ready[]) {
	const words = citedInput(text, citations);
	if (files.length === 0) return words;
	const told = files.map(({ attached, text: body }) =>
		body === undefined
			? `The user attached a photo, kept in the vault as ${attached.id}:\n${fence("photo", attached.name)}`
			: `The user attached a document, kept in the vault as ${attached.id}:\n${fence("document", `${attached.name}\n\n${body}`)}`,
	);
	return [
		{ type: "text" as const, text: [words, ...told].filter(Boolean).join("\n\n") },
		...files.filter((f) => f.text === undefined).map((f) => ({ type: "image" as const, data: f.data, mimeType: f.type })),
	];
}
