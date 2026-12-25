// What a message will carry (docs/architecture/app.md "Attachments"): photos, text documents and the text of PDFs,
// picked, pasted or dropped, checked and kept beside the draft until it is sent, and the files of messages that were.

import { Buffer } from "buffer";
import { Picker, platform, signal, untracked } from "nsh";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";
import { appState, type Attached, currentBot, currentHub, request, requestId, requestOf } from "./agent";
import { errorText } from "./errors";
import { toastError } from "./ui";

/** One waiting in the composer, its bytes in base64. */
export type Draft = Attached & { type: string; data: string; text?: string; /** The PDF its text is from, kept on this device. */ original?: string };

export const ATTACHMENT_LIMIT = 4;
const PHOTO_SIDE = 1536;
/** The largest picture taken in: the app makes it small before it is sent. */
const PHOTO_SOURCE = 40 * 1024 * 1024;
export const TEXT_BYTES = 32 * 1024;
const PDF_BYTES = 8 * 1024 * 1024;
/** One part of a file on its way: whole groups of base64, and short enough for a line of the tunnel. */
const PART = 256 * 1024;
export const TEXT_TYPES = ["txt", "md", "markdown", "csv", "tsv", "json", "xml", "yaml", "yml", "log"];
/** The system reads a PDF's text on Apple's devices. */
const readsPdfs = platform.os === "ios" || platform.os === "macos";
const PDF_TYPE = /\.pdf$/i;
const PHOTO_TYPE = /\.(jpe?g|png|gif|webp)$/i;

/** Whether the model that answers can see photos. */
export const seesPhotos = () => appState()?.seesImages === true;

/** The files waiting in each Thread's composer, kept until the app quits, as its text is. */
const waiting = signal<Record<string, Draft[]>>({});
export const draftsOf = (thread: string) => waiting()[thread] ?? [];
export const setDrafts = (thread: string, drafts: Draft[]) => waiting.update((all) => ({ ...all, [thread]: drafts }));
export const removeDraft = (thread: string, id: string) => setDrafts(thread, untracked(() => draftsOf(thread)).filter((d) => d.id !== id));

function add(thread: string, draft: Draft) {
	const drafts = untracked(() => draftsOf(thread));
	if (drafts.length >= ATTACHMENT_LIMIT) throw new Error(t("attachment.limit", { count: ATTACHMENT_LIMIT }));
	setDrafts(thread, [...drafts, draft]);
}

async function addPhoto(thread: string, name: string, data: string) {
	if (!untracked(seesPhotos)) throw new Error(t("attachment.noPhotos"));
	const fitted = (await Agent.fitPhoto(data)) as { data: string; type: string };
	add(thread, { id: requestId("file"), name: name || t("attachment.photo"), kind: "photo", ...fitted });
}

function addDocument(thread: string, name: string, bytes: Uint8Array) {
	if (bytes.length > TEXT_BYTES) throw new Error(t("attachment.documentSize", { count: TEXT_BYTES / 1024 }));
	let text: string;
	try {
		text = new TextDecoder("utf-8", { fatal: true }).decode(bytes);
	} catch {
		throw new Error(t("attachment.notText", { name }));
	}
	if (text.includes("\0")) throw new Error(t("attachment.notText", { name }));
	add(thread, { id: requestId("file"), name, kind: "document", type: "text/plain", data: Buffer.from(bytes).toString("base64"), text });
}

export type PdfPage = { number: number; text: string; recognised?: boolean };
/** A PDF whose pages are being chosen: `pages` once it is read. `answer`: the pages to attach, or none to leave it. */
export type Review = { name: string; pages: PdfPage[] | null; skipped: number[]; chosen: number[]; answer: (chosen: number[] | null) => void };
export const reviewing = signal<Review | null>(null);

export const textBytes = (text: string) => Buffer.byteLength(text, "utf8");
/** What is sent of a PDF: the chosen pages in its order, each under its number. */
export const pagesText = (pages: PdfPage[], chosen: number[]) =>
	pages
		.filter((p) => chosen.includes(p.number))
		.map((p) => `[Page ${p.number}]\n${p.text}`)
		.join("\n\n");

/** The first pages that fit in a message. */
function firstThatFit(pages: PdfPage[]): number[] {
	const chosen: number[] = [];
	for (const { number } of pages) {
		if (textBytes(pagesText(pages, [...chosen, number])) > TEXT_BYTES) break;
		chosen.push(number);
	}
	return chosen;
}

async function addPdf(thread: string, name: string, data: string) {
	// One is reviewed at a time: another that comes meanwhile takes its place.
	untracked(reviewing)?.answer(null);
	let pages: PdfPage[] = [];
	const chosen = await new Promise<number[] | null>((resolve, reject) => {
		const done = (answer: number[] | null) => {
			reviewing.set(null);
			resolve(answer);
		};
		const review: Review = { name, pages: null, skipped: [], chosen: [], answer: done };
		reviewing.set(review);
		(Agent.readPdf(data) as Promise<{ pages: PdfPage[]; skipped: number[] }>).then(
			(read) => {
				// Left while it was read.
				if (untracked(reviewing) !== review) return;
				pages = read.pages;
				reviewing.set({ ...review, pages, skipped: read.skipped, chosen: firstThatFit(pages) });
			},
			(error) => {
				if (untracked(reviewing) !== review) return;
				reviewing.set(null);
				reject(error);
			},
		);
	});
	if (!chosen?.length) return;
	const text = pagesText(pages, chosen);
	add(thread, { id: requestId("file"), name, kind: "document", type: "application/pdf", data: Buffer.from(text).toString("base64"), text, original: data });
}

/** Runs one way of attaching, saying what kept a file out. */
async function attaching(work: () => Promise<void>) {
	try {
		await work();
	} catch (error) {
		toastError(t("attachment.failed"), errorText(error));
	}
}

/** Several files, each on its own: one that can't be attached doesn't keep the others out. */
async function each<T>(files: T[], attach: (file: T) => Promise<void>) {
	for (const file of files) await attaching(() => attach(file));
}

const room = (thread: string) => ATTACHMENT_LIMIT - untracked(() => draftsOf(thread)).length;

async function addFile(thread: string, file: File) {
	if (file.type.startsWith("image/") || PHOTO_TYPE.test(file.name)) {
		if (file.size > PHOTO_SOURCE) throw new Error(t("attachment.tooLarge", { name: file.name }));
		return addPhoto(thread, file.name, Buffer.from(await file.arrayBuffer()).toString("base64"));
	}
	addDocument(thread, file.name, await file.bytes());
}

export const pickPhotos = (thread: string) =>
	attaching(async () => {
		if (room(thread) <= 0) throw new Error(t("attachment.limit", { count: ATTACHMENT_LIMIT }));
		const photos = await Picker.pickImages({ multiple: true, limit: room(thread), maxDimension: PHOTO_SIDE });
		await each(photos, (photo) => addFile(thread, photo.file));
	});

export const pickDocuments = (thread: string) =>
	attaching(async () => {
		if (room(thread) <= 0) throw new Error(t("attachment.limit", { count: ATTACHMENT_LIMIT }));
		const files = await Picker.pickFiles({ multiple: true, limit: room(thread), maxSize: readsPdfs ? PDF_BYTES : TEXT_BYTES, filters: [{ name: t("attachment.documents"), extensions: readsPdfs ? ["pdf", ...TEXT_TYPES] : TEXT_TYPES }] });
		await each(files, async ({ file, name }) => {
			if (!file) throw new Error(PDF_TYPE.test(name) ? t("host.pdf.size") : t("attachment.documentSize", { count: TEXT_BYTES / 1024 }));
			if (readsPdfs && PDF_TYPE.test(name)) return addPdf(thread, name, Buffer.from(await file.arrayBuffer()).toString("base64"));
			addDocument(thread, name, await file.bytes());
		});
	});

/** Pictures pasted into the field (a screenshot). */
export const pasteFiles = (thread: string, files: File[]) => each(files, (file) => addFile(thread, file));

/** Files dropped on the Thread, by their addresses: the native side opens only regular files of the kinds a message takes. */
export const dropFiles = (thread: string, uris: string[]) =>
	each(uris.slice(0, 20), async (uri) => {
		const { name, data } = (await Agent.readDropped(uri)) as { name: string; data: string };
		if (PHOTO_TYPE.test(name)) await addPhoto(thread, name, data);
		else if (PDF_TYPE.test(name)) await addPdf(thread, name, data);
		else addDocument(thread, name, new Uint8Array(Buffer.from(data, "base64")));
	});

/** Sends the files ahead of the message that will name them, to the bot it goes to. */
export async function upload(to: { botId: string; hubId: string | null }, drafts: Draft[]): Promise<void> {
	const send = async (file: Record<string, unknown>, data: string) => {
		const parts = Math.max(1, Math.ceil(data.length / PART));
		for (let part = 0; part < parts; part++) await requestOf(to.botId, to.hubId, "attach", { ...file, part, parts, data: data.slice(part * PART, (part + 1) * PART) });
	};
	for (const { id, name, data, original } of drafts) {
		// A PDF itself stays on this device: a Mac's bot gets the text of its chosen pages alone.
		if (original && to.hubId === null) await send({ id, name, original: true }, original);
		await send({ id, name }, data);
	}
}

export const pictureUri = (type: string, data: string) => `data:${type};base64,${data}`;

type Shown = { kind: Attached["kind"]; uri?: string; text?: string };

/** The file whose sheet is open: one of the draft, or one of a message's by its ID. */
export type OpenFile = { name: string; load: () => Promise<Shown>; remove?: () => void };
export const openFile = signal<OpenFile | null>(null);

type Part = { kind: Attached["kind"]; type: string; parts: number; data?: string; text?: string };

async function read(id: string): Promise<Shown> {
	const first = await request<Part>("asset", { id, part: 0 });
	if (first.kind === "document") return { kind: "document", text: first.text ?? "" };
	let data = first.data ?? "";
	for (let part = 1; part < first.parts; part++) data += (await request<Part>("asset", { id, part })).data ?? "";
	return { kind: "photo", uri: pictureUri(first.type, data) };
}

export const showFile = (file: Attached) => openFile.set({ name: file.name, load: () => read(file.id) });
export const showDraft = (thread: string, draft: Draft) =>
	openFile.set({
		name: draft.name,
		load: async () => (draft.kind === "photo" ? { kind: "photo", uri: pictureUri(draft.type, draft.data) } : { kind: "document", text: draft.text ?? "" }),
		remove: () => removeDraft(thread, draft.id),
	});

/** The small pictures already read, by device, bot and file, the latest kept: a list drawn again asks for none twice. */
const thumbs = new Map<string, Promise<string | null>>();
const THUMBS = 200;

export function thumbOf(id: string): Promise<string | null> {
	const key = untracked(() => `${currentHub() ?? ""}/${currentBot()}/${id}`);
	let found = thumbs.get(key);
	if (!found) {
		found = request<{ data: string | null }>("asset", { id, thumb: true }).then(({ data }) => (data ? pictureUri("image/jpeg", data) : null));
		thumbs.set(key, found);
		found.catch(() => thumbs.delete(key));
		for (const old of thumbs.keys()) {
			if (thumbs.size <= THUMBS) break;
			thumbs.delete(old);
		}
	}
	return found;
}
