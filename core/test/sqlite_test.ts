// Blobs from the host's SQLite arrive as base64 (src/host/sqlite.ts).
import { expect, test } from "bun:test";
import "./support/host.ts";
import { decodeRow, encodeParams } from "../src/host/sqlite.ts";

const decode = (text: string) => decodeRow(JSON.stringify({ blob: { $b: text } }))!.blob as Uint8Array;

/** The decoder before its table, one character at a time: what padding and invalid text gave must stay. */
function reference(text: string): Uint8Array {
	const letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
	const clean = text.replace(/=+$/, "");
	const out = new Uint8Array(Math.floor((clean.length * 3) / 4));
	let bits = 0, value = 0, index = 0;
	for (const ch of clean) {
		value = (value << 6) | letters.indexOf(ch);
		bits += 6;
		if (bits >= 8) {
			bits -= 8;
			out[index++] = (value >> bits) & 0xff;
		}
	}
	return out;
}

test("a blob of any length and every byte comes back as it was", () => {
	const all = Uint8Array.from({ length: 1024 }, (_, i) => (i * 167 + (i >> 8)) & 0xff);
	for (const length of [0, 1, 2, 3, 4, 5, 255, 256, 257, 1024]) {
		const blob = all.slice(0, length);
		const text = Buffer.from(blob).toString("base64");
		expect(decode(text)).toEqual(blob);
		expect(encodeParams([blob])).toBe(JSON.stringify([{ $b: text }]));
	}
});

test("padding and text that isn't base64 give what they always did", () => {
	const odd = ["", "=", "====", "Q", "QQ", "QQ=", "QQ==", "QQ=====", "QUI", "QUI=", "QUJD", "QQ==QQ==", "=QUJD", "Q=Q=", "QUJD\n", "QU JD", "-_-_", "QUJ\u0000", "é€", "QU😀JD", "QU\ud83dJD", "QU\ude00JD", "QUJD\ud83d", "\ud83d=", "\u007f\u0080", "ſK"];
	for (const text of odd) expect([text, decode(text)]).toEqual([text, reference(text)]);
	const some = ["A", "z", "/", "+", "9", "=", " ", "\n", "-", "é", "😀", "\ud83d", "\ude00"];
	let seed = 7;
	const next = (n: number) => (seed = (Math.imul(seed, 1_103_515_245) + 12_345) >>> 0) % 65_521 % n;
	for (let i = 0; i < 3000; i++) {
		const text = Array.from({ length: next(14) }, () => some[next(some.length)]).join("");
		expect(decode(text)).toEqual(reference(text));
	}
});
