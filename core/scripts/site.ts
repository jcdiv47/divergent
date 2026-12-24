// Our own site for updates: a copy of the newest GitHub release in a Cloudflare R2 bucket, for where GitHub is hard to
// reach (docs/architecture/platforms.md "Updates"). Every release carries site.json, a second signed manifest whose files
// are beside it; on the site it is latest.json. Copying needs no signing key, and doing it again changes nothing.

import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

export type Bucket = { endpoint: string; bucket: string; accessKeyId: string; secretAccessKey: string };
type Upload = { file: string; as: string; type: string; cache: string };

const KEEP = 30 * 86_400_000;
const FIXED = "public, max-age=31536000, immutable";
const FRESH = "no-cache";
const APK = "application/vnd.android.package-archive";

/** What to upload of a release's files, in order: the manifest last, so no app finds it before what it names. */
export function uploads(files: string[]): Upload[] {
	if (!files.includes("site.json") || !files.includes("site.json.sig")) throw new Error("The release has no site.json: it is from before the site.");
	const archives = files.filter((f) => /\.(tar\.gz|apk|nshpkg)$/.test(f)).sort();
	const apk = archives.find((f) => f.endsWith("-android-aarch64.apk"));
	return [
		...archives.map((file) => ({ file, as: file, type: file.endsWith(".apk") ? APK : "application/octet-stream", cache: FIXED })),
		// One address that stays, for installing the app the first time.
		...(apk === undefined ? [] : [{ file: apk, as: "Divergent.apk", type: APK, cache: FRESH }]),
		{ file: "site.json.sig", as: "latest.json.sig", type: "application/octet-stream", cache: FRESH },
		{ file: "site.json", as: "latest.json", type: "application/json", cache: FRESH },
	];
}

/** The files of older releases to delete: a download that began before a release can still finish. */
export function outdated(objects: { key: string; lastModified?: string }[], kept: string[], now: number): string[] {
	return objects.filter((o) => /\.(tar\.gz|apk|nshpkg)$/.test(o.key) && !kept.includes(o.key) && o.lastModified !== undefined && now - Date.parse(o.lastModified) > KEEP).map((o) => o.key);
}

/** The bucket's address and key, or null when this Mac has none. */
export function bucketIn(keysDir: string): Bucket | null {
	const path = join(keysDir, "r2.json");
	if (!existsSync(path)) return null;
	const value = JSON.parse(readFileSync(path, "utf8")) as Partial<Bucket>;
	for (const name of ["endpoint", "bucket", "accessKeyId", "secretAccessKey"] as const) if (!value[name]) throw new Error(`${path} has no ${name}.`);
	return value as Bucket;
}

/** Makes the site the newest release of a GitHub repository. */
export async function copyToSite(repo: string, to: Bucket, site: string): Promise<void> {
	const gh = (...command: string[]) => {
		const { exitCode, stdout } = Bun.spawnSync(["gh", "release", ...command, "--repo", repo], { stdin: "ignore", stderr: "inherit" });
		if (exitCode !== 0) throw new Error(`gh release ${command[0]} failed`);
		return stdout.toString().trim();
	};
	const { tagName, assets } = JSON.parse(gh("view", "--json", "tagName,assets")) as { tagName: string; assets: { name: string }[] };
	const files = uploads(assets.map((a) => a.name));
	const client = new Bun.S3Client({ ...to, region: "auto" });
	const dir = mkdtempSync(join(tmpdir(), "divergent-site-"));
	try {
		// The manifest goes up last, so a site that has it has everything.
		gh("download", tagName, "--pattern", "site.json", "--dir", dir);
		const manifest = client.file("latest.json");
		if ((await manifest.exists()) && (await manifest.text()) === readFileSync(join(dir, "site.json"), "utf8")) return console.log(`${site} has ${tagName}`);
		gh("download", tagName, "--dir", dir, "--clobber");
		for (const { file, as, type, cache } of files) {
			const path = join(dir, file);
			console.log(`  ${as} (${(statSync(path).size / 1e6).toFixed(1)} MB)`);
			// Bun's client can't set Cache-Control, which a signed address takes as a header.
			const put = await fetch(client.presign(as, { method: "PUT", expiresIn: 3600 }), { method: "PUT", body: Bun.file(path), headers: { "content-type": type, "cache-control": cache } });
			if (!put.ok) throw new Error(`The bucket answered ${put.status} for ${as}.`);
		}
		const { contents = [] } = await client.list();
		for (const key of outdated(contents, files.map((f) => f.as), Date.now())) await client.delete(key);
	} finally {
		rmSync(dir, { recursive: true });
	}
	// As an app sees it, so a site that isn't public is noticed.
	const seen = await fetch(`${site}/latest.json`, { cache: "no-store" });
	if (!seen.ok) throw new Error(`${site}/latest.json answered ${seen.status}.`);
	console.log(`${site} has ${tagName} now`);
}
