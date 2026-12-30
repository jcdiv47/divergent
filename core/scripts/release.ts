// Releases the app: the iPhone and iPad app to TestFlight, the Mac app into /Applications on this Mac, and the Mac and
// Android apps to where installed ones look for updates.
//
//   bun run release               all, from core/
//   bun run release ios | mac     one of them; the Android app goes with the Mac app, since one feed offers both
//   bun run release ota           the UI's code alone, to installed apps, without a new app
//   bun run release site          copies the newest published release to our own site, when that failed or is new
//   bun run release changed       whether HEAD changed the app since the last one published, and how; needs no key
//   bun run release --dry-run     says what it would do, and changes nothing
//   bun run release ios --unless-released            nothing, when HEAD only records a release already on TestFlight
//   bun run release ios --since=<commit>             nothing, when HEAD makes the same app as that commit
//   bun run release mac --publish --if-changed       publishes the Mac app without closing the one open here, and only
//                                                    when HEAD has changed the app since the last one published
//   bun run release --publish --if-changed --since=<commit>    every app, unless none of them would change
//
// Released together, the apps have one version and build. daily.ts does that on a Mac after a push to main. Started by
// hand, GitHub releases one or the other (.github/workflows/testflight.yml and release.yml). None of them commits anything,
// so numbers follow from App Store Connect and the published releases too.
//
// The version is nsh.json's. A Mac takes a new app only for a higher version, so a release of the Mac app raises the last
// digit there, unless nsh.json already has a higher version than Macs were offered. The build number is above the highest
// used by any version, odd for TestFlight alone and even otherwise: an installed app runs an update only when its build is higher than the app's own, so the
// number never starts over. A record says what the last release of an app was: its version, build and commit, and what its
// native part was made from. release.json is that record, committed after a release by hand and attached to every
// published one; the newer of the two counts. An iPhone app or a code update takes the recorded version when nsh.json's
// is lower.
//
// `ota` ships TSX, its text, icons and the theme (docs/architecture/platforms.md "Updates"). It refuses when anything native
// changed since the last app: the agent core, the Rust module, or what nsh.json says of the installed app. When a new
// app changes the native part, the module's version goes up to the app's build number, so apps with an older one are
// never offered code that needs the newer, and no two native parts share a version, wherever they were built.
//
// `mac` and `ota` publish to the GitHub repository nsh.json's `updater` names, signed with the keys in
// ~/.config/divergent/update-keys (or DIVERGENT_UPDATE_KEYS), and copy the release to our own site (site.ts). The Android
// app is signed with android.jks there. Once the feed has offered an Android app, a release without one is refused:
// apps read only the newest.
//
// The Mac app isn't on TestFlight, which takes only sandboxed apps: SSH, local MCP programs, the local shell and Keep
// Running can't work in the sandbox.
//
// It needs NSH_APP_STORE_KEY_ID and NSH_APP_STORE_ISSUER_ID, the key in ~/.appstoreconnect/private_keys, an Apple
// Distribution certificate in the keychain, and the app's record in App Store Connect. A missing App Store provisioning
// profile is created.

import { createHash, createPrivateKey, sign } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { SITE } from "../../src/feeds.ts";
import { type Bucket, bucketIn, copyToSite } from "./site.ts";
import { atLeast, macVersion, nextBuild, withVersion } from "./version.ts";

const root = join(import.meta.dir, "../..");
const out = join(root, ".nsh/out");
const INSTALLED = "/Applications/Divergent.app";
const EXECUTABLE = `${INSTALLED}/Contents/MacOS/Divergent`;

const args = process.argv.slice(2);
const dryRun = args.includes("--dry-run");
const unlessReleased = args.includes("--unless-released");
const publishOnly = args.includes("--publish");
const ifChanged = args.includes("--if-changed");
const since = args.find((a) => a.startsWith("--since="))?.slice("--since=".length);
const targets = args.filter((a) => !a.startsWith("--since=") && !["--dry-run", "--unless-released", "--publish", "--if-changed"].includes(a));
const unknown = targets.find((t) => !["ios", "mac", "ota", "site", "changed"].includes(t));
if (unknown !== undefined) stop(`Unknown target "${unknown}": use ios, mac, ota, site, or none for every app.`);
const ota = targets.includes("ota");
if (ota && targets.length > 1) stop("Release ota by itself: a new app already has the UI's code.");
const site = targets.includes("site");
if (site && targets.length > 1) stop("Copy to the site by itself.");
const changed = targets.includes("changed");
if (changed && targets.length > 1) stop("Ask what changed by itself.");
const ios = targets.length === 0 || targets.includes("ios");
const mac = targets.length === 0 || targets.includes("mac");

if ((publishOnly || ifChanged) && !mac) stop("--publish and --if-changed are for mac, or every app.");
if (since !== undefined && !ios) stop("--since is for ios, or every app.");
if (unlessReleased && mac) stop("--unless-released is for ios.");

const CONFIG = join(root, "nsh.json");
const app = JSON.parse(readFileSync(CONFIG, "utf8")) as { id: string; name: string; version: string; updater: { github: string } } & Record<string, unknown>;

function stop(message: string): never {
	console.error(`release: ${message}`);
	process.exit(1);
}

/** Runs a command, showing its output, and stops the release when it fails. */
function run(command: string[], cwd = root, env: Record<string, string | undefined> = process.env) {
	console.log(`\n$ ${command.join(" ")}`);
	const { exitCode } = Bun.spawnSync(command, { cwd, env, stdin: "ignore", stdout: "inherit", stderr: "inherit" });
	if (exitCode !== 0) stop(`${command[0]} failed (exit ${exitCode}).`);
}

/** A command's output; "" when it fails. */
function read(...command: string[]): string {
	const { exitCode, stdout } = Bun.spawnSync(command, { stdin: "ignore", stderr: "ignore" });
	return exitCode === 0 ? stdout.toString().trim() : "";
}

// ---- App Store Connect ----------------------------------------------------------

type Resource = { type: string; id: string; attributes: Record<string, string>; relationships?: Record<string, { data?: { id: string } | { id: string }[] }> };
type Answer = { data: Resource[] | Resource; links?: { next?: string }; errors?: { code: string; detail: string }[] };

const API = "https://api.appstoreconnect.apple.com/v1/";

function token(): string {
	const kid = process.env.NSH_APP_STORE_KEY_ID;
	const iss = process.env.NSH_APP_STORE_ISSUER_ID;
	if (!kid || !iss) stop("Set NSH_APP_STORE_KEY_ID and NSH_APP_STORE_ISSUER_ID.");
	const path = process.env.NSH_APP_STORE_PRIVATE_KEY ?? join(homedir(), `.appstoreconnect/private_keys/AuthKey_${kid}.p8`);
	if (!existsSync(path)) stop(`No App Store Connect key at ${path}.`);
	const part = (value: unknown) => Buffer.from(JSON.stringify(value)).toString("base64url");
	const now = Math.floor(Date.now() / 1000);
	const body = `${part({ alg: "ES256", kid, typ: "JWT" })}.${part({ iss, iat: now, exp: now + 600, aud: "appstoreconnect-v1" })}`;
	const signature = sign("sha256", Buffer.from(body), { key: createPrivateKey(readFileSync(path)), dsaEncoding: "ieee-p1363" });
	return `${body}.${signature.toString("base64url")}`;
}

async function call(path: string, body?: unknown): Promise<Answer> {
	const response = await fetch(path.startsWith(API) ? path : API + path, {
		method: body === undefined ? "GET" : "POST",
		headers: { authorization: `Bearer ${token()}`, "content-type": "application/json" },
		body: body === undefined ? undefined : JSON.stringify(body),
	});
	const answer = (await response.json()) as Answer;
	if (!response.ok) stop(`App Store Connect answered ${response.status}: ${answer.errors?.map((e) => e.detail).join(" ") ?? ""}`);
	return answer;
}

/** Every page of a list. */
async function list(path: string): Promise<Resource[]> {
	const all: Resource[] = [];
	for (let next: string | undefined = path; next !== undefined; ) {
		const answer: Answer = await call(next);
		all.push(...(answer.data as Resource[]));
		next = answer.links?.next;
	}
	return all;
}

const idsOf = (resource: Resource, name: string) => [resource.relationships?.[name]?.data ?? []].flat().map((d) => d.id);

async function appId(): Promise<string> {
	// The filter matches identifiers that start with it too.
	const record = (await list(`apps?filter[bundleId]=${app.id}&fields[apps]=bundleId`)).find((a) => a.attributes.bundleId === app.id);
	return record?.id ?? stop(`${app.id} has no app record. Create it in App Store Connect: My Apps → + → New App.`);
}

/** The highest build number uploaded, of any version, one Apple rejected included; 0 when there is none. */
async function uploaded(id: string): Promise<number> {
	const builds = (await list(`builds?filter[app]=${id}&fields[builds]=version&limit=200`)).map((b) => b.attributes.version!);
	const uploads = (await list(`apps/${id}/buildUploads?limit=200`)).map((u) => u.attributes.cfBundleVersion!);
	return Math.max(0, ...[...builds, ...uploads].map((n) => Number.parseInt(n, 10) || 0));
}

/** Whether HEAD is the commit after a release, which records it, and that build is on TestFlight: what came before the
 * commit is in the build. */
async function recordsRelease(id: string): Promise<boolean> {
	const changed = read("git", "-C", root, "diff", "--name-only", "HEAD^", "HEAD").split("\n");
	const records = ["release.json", "nsh.json", ...VERSIONED];
	if (committed === null || !changed.includes("release.json") || !changed.every((f) => records.includes(f))) return false;
	return (await list(`builds?filter[app]=${id}&filter[version]=${committed.build}&filter[processingState]=VALID&fields[builds]=version`)).length > 0;
}

/** Waits until Apple has processed the build just uploaded, and stops with its reasons when it was rejected. */
async function processed(id: string, build: number) {
	console.log("\nWaiting for Apple to process it");
	type Upload = { cfBundleShortVersionString: string; cfBundleVersion: string; state: { state: string; errors?: { code: string; description: string }[] } };
	for (let minutes = 0; minutes < 90; minutes += 0.5) {
		const uploads = (await list(`apps/${id}/buildUploads?limit=200`)).map((u) => u.attributes as unknown as Upload);
		const states = uploads.filter((u) => u.cfBundleShortVersionString === app.version && u.cfBundleVersion === String(build)).map((u) => u.state);
		if (states.some((s) => s.state === "COMPLETE")) return console.log("It's on TestFlight");
		if (states.length > 0 && states.every((s) => s.state === "FAILED")) stop(`Apple rejected it:\n${states.flatMap((s) => s.errors ?? []).map((e) => `  ${e.code}: ${e.description.trim()}`).join("\n")}`);
		await Bun.sleep(30_000);
	}
	stop("Apple is still processing it after 90 minutes. Look in App Store Connect.");
}

/** The newest released Xcode on this Mac: App Store Connect takes nothing built with a beta. */
function releasedXcode(): string {
	// Spotlight can miss one, so Applications is read as well.
	const inApplications = readdirSync("/Applications").filter((f) => /^Xcode.*\.app$/.test(f)).map((f) => `/Applications/${f}`);
	const paths = new Set([...inApplications, ...read("mdfind", "kMDItemCFBundleIdentifier == 'com.apple.dt.Xcode'").split("\n").filter(Boolean)]);
	const found = [...paths].map((path) => {
		const value = (key: string) => read("/usr/libexec/PlistBuddy", "-c", `Print :${key}`, `${path}/Contents/version.plist`);
		return { path, version: value("CFBundleShortVersionString"), build: value("ProductBuildVersion") };
	});
	// A beta's build number ends in a letter (27C5020n); a release's doesn't (27C47).
	const released = found.filter((x) => /\d$/.test(x.build)).sort((a, b) => b.version.localeCompare(a.version, "en", { numeric: true }))[0];
	if (released !== undefined) return released.path;
	return stop(`TestFlight takes only apps built with a released Xcode. ${found.length === 0 ? "There is none on this Mac." : `This Mac has only a beta: ${found.map((x) => `${x.path} (${x.build})`).join(", ")}.`} Install Xcode from the App Store.`);
}

const sha1 = (content: string) => createHash("sha1").update(Buffer.from(content, "base64")).digest("hex").toUpperCase();

/** The SHA-1 of each code signing certificate whose private key is on this Mac. */
const identities = () => [...read("security", "find-identity", "-v", "-p", "codesigning").matchAll(/\) ([0-9A-F]{40}) "([^"]+)"/g)].map((m) => ({ hash: m[1]!, name: m[2]! }));

/** What is signed for iPhone and iPad: the app and its extension, each with a profile of its own. */
const SIGNED = [app.id, `${app.id}.NotificationService`];

/** The certificate to sign for the App Store with, and for each of `SIGNED` its App Store profile, or null when none
 * exists yet. */
async function storeSigning() {
	const local = new Set(identities().map((i) => i.hash));
	const certificates = (await list("certificates?filter[certificateType]=DISTRIBUTION&limit=200")).filter((c) => local.has(sha1(c.attributes.certificateContent!)));
	if (certificates.length === 0) stop("No Apple Distribution certificate with its private key on this Mac.");
	const registered = await list(`bundleIds?filter[identifier]=${app.id}&limit=200`);
	const bundles = SIGNED.map((id) => registered.find((b) => b.attributes.identifier === id) ?? stop(`${id} is not registered as an identifier.`));
	const soon = Date.now() + 7 * 86_400_000;
	const active = (await list("profiles?filter[profileType]=IOS_APP_STORE&filter[profileState]=ACTIVE&include=bundleId,certificates&limit=200")).filter((p) => Date.parse(p.attributes.expirationDate!) >= soon);
	const profileOf = (bundle: Resource, certificate: Resource) => active.find((p) => idsOf(p, "bundleId").includes(bundle.id) && idsOf(p, "certificates").includes(certificate.id)) ?? null;
	// One certificate signs both: the one with the most profiles already.
	const having = (certificate: Resource) => bundles.filter((bundle) => profileOf(bundle, certificate) !== null).length;
	const certificate = certificates.reduce((best, next) => (having(next) > having(best) ? next : best));
	return { certificate, profiles: bundles.map((bundle) => ({ bundle, profile: profileOf(bundle, certificate) })) };
}

async function createProfile(bundle: Resource, certificate: Resource): Promise<Resource> {
	const name = `${app.name}${bundle.attributes.identifier === app.id ? "" : " Notifications"} App Store ${new Date().toISOString().slice(0, 10)}`;
	console.log(`Creating the provisioning profile "${name}"`);
	const answer = await call("profiles", {
		data: {
			type: "profiles",
			attributes: { name, profileType: "IOS_APP_STORE" },
			relationships: { bundleId: { data: { type: "bundleIds", id: bundle.id } }, certificates: { data: [{ type: "certificates", id: certificate.id }] } },
		},
	});
	return answer.data as Resource;
}

// ---- the Mac app ------------------------------------------------------------------

const plist = (key: string) => read("/usr/libexec/PlistBuddy", "-c", `Print :${key}`, `${INSTALLED}/Contents/Info.plist`);

/** The certificate the installed app is signed with, so its keys in the Keychain and its macOS permissions carry over. */
function macIdentity(): string {
	const development = identities().filter((i) => i.name.startsWith("Apple Development:"));
	const dir = mkdtempSync(join(tmpdir(), "divergent-certificate-"));
	try {
		Bun.spawnSync(["codesign", "-d", `--extract-certificates=${dir}/c`, INSTALLED], { stderr: "ignore" });
		const current = existsSync(`${dir}/c0`) ? createHash("sha1").update(readFileSync(`${dir}/c0`)).digest("hex").toUpperCase() : null;
		const same = development.find((i) => i.hash === current);
		if (same !== undefined) return same.hash;
	} finally {
		rmSync(dir, { recursive: true });
	}
	if (development.length === 1) return development[0]!.hash;
	return process.env.DIVERGENT_MAC_IDENTITY ?? stop("Can't tell which certificate signs the Mac app: set DIVERGENT_MAC_IDENTITY to its SHA-1.");
}

const running = () => read("pgrep", "-f", `^${EXECUTABLE}`) !== "";

/** Replaces the installed app unless it is open: that one downloads the release by itself. A Mac can keep a launch agent from
 * changing apps (Privacy & Security → App Management), which is no reason to fail: the app then updates itself too. */
function installIfClosed() {
	if (!existsSync(INSTALLED)) return;
	if (running()) return console.log("\nDivergent is open here, so it updates itself: Settings → Advanced → Updates does it at once");
	const next = "/Applications/.Divergent-next.app";
	const previous = join(root, ".nsh/previous");
	try {
		rmSync(next, { recursive: true, force: true });
		for (const command of [["ditto", join(out, "Divergent.app"), next], ["codesign", "--verify", "--deep", "--strict", next]]) {
			if (Bun.spawnSync(command, { stdin: "ignore", stderr: "inherit" }).exitCode !== 0) throw new Error(`${command[0]} failed`);
		}
		rmSync(previous, { recursive: true, force: true });
		mkdirSync(previous, { recursive: true });
		renameSync(INSTALLED, join(previous, "Divergent.app"));
		try {
			renameSync(next, INSTALLED);
		} catch (error) {
			renameSync(join(previous, "Divergent.app"), INSTALLED);
			throw error;
		}
		console.log(`\nInstalled it in ${INSTALLED}`);
	} catch (error) {
		rmSync(next, { recursive: true, force: true });
		console.log(`\nNot installed in ${INSTALLED}, which updates itself: ${error instanceof Error ? error.message : String(error)}`);
	}
}

/** Replaces the installed app, asking a running one to quit first and opening the new one after. The app it replaces
 * stays in .nsh/previous. */
async function install() {
	const wasRunning = running();
	if (wasRunning) {
		console.log("Quitting Divergent");
		// Its own result says little: the app can report the request cancelled and still quit.
		read("osascript", "-e", `tell application id "${app.id}" to quit`);
		for (let i = 0; i < 60 && running(); i++) await Bun.sleep(500);
		if (running()) stop(`Divergent is still running, so nothing was installed. Quit it and run: bun run release mac`);
	}
	const previous = join(root, ".nsh/previous");
	if (existsSync(INSTALLED)) {
		rmSync(previous, { recursive: true, force: true });
		run(["ditto", INSTALLED, join(previous, "Divergent.app")]);
		rmSync(INSTALLED, { recursive: true });
	}
	run(["ditto", join(out, "Divergent.app"), INSTALLED]);
	run(["codesign", "--verify", "--deep", "--strict", INSTALLED]);
	if (wasRunning) run(["open", INSTALLED]);
}

// ---- updates of installed apps ---------------------------------------------------------

const RECORD = join(root, "release.json");
type Release = { version: string; build: number; commit?: string; native: { version: string; hash: string } };
const committed = existsSync(RECORD) ? (JSON.parse(readFileSync(RECORD, "utf8")) as Release) : null;

/** The newest published release, or null when there is none: what installed apps are offered, and the record of the app
 * they run. */
function published(): { version: string; build: number; android: boolean; record: Release | null } | null {
	const newest = read("gh", "release", "view", "--repo", app.updater.github, "--json", "tagName,assets");
	if (newest === "") return null;
	const { tagName: name, assets } = JSON.parse(newest) as { tagName: string; assets: { name: string }[] };
	const tag = /^v(.+)-(\d+)$/.exec(name);
	if (tag === null) return null;
	const record = read("gh", "release", "download", name, "--repo", app.updater.github, "--pattern", "release.json", "--output", "-");
	return { version: tag[1]!, build: Number(tag[2]), android: assets.some((a) => ANDROID.test(a.name)), record: record === "" ? null : (JSON.parse(record) as Release) };
}
const ANDROID = /-android-[^-]+\.apk$/;
const offered = published();
const last = [committed, offered?.record ?? null].filter((r) => r !== null).sort((a, b) => b.build - a.build)[0] ?? null;

const text = (record: Release) => `${JSON.stringify(record, null, 2)}\n`;

const CRATE = "ext/divergent-native/Cargo.toml";
/** The files that carry the native module's own version. */
const VERSIONED = [CRATE, "ext/divergent-native/Cargo.lock", "nsh.lock"];
/** The module's version in each of them: after its name, however the file writes the pair. */
const OWN_VERSION = /("?name"?\s*[:=]\s*"divergent-native",?\s*"?version"?\s*[:=]\s*")([^"]+)(")/;
const nativeVersion = () => OWN_VERSION.exec(readFileSync(join(root, CRATE), "utf8"))?.[2] ?? stop(`No version in ${CRATE}.`);

/** What an installed app has that an update of the UI's code can't change, as one hash. The module's own version is
 * left out: it follows from the rest. */
function nativeHash(): string {
	const hash = createHash("sha256");
	const files = read("git", "-C", root, "ls-files", "-co", "--exclude-standard", "ext", "server/divergent-host", "assets/app-icon", "nsh.lock").split("\n").filter((f) => existsSync(join(root, f))).sort();
	for (const file of files) {
		const content = readFileSync(join(root, file));
		hash.update(`${file}\0`).update(VERSIONED.includes(file) ? content.toString().replace(OWN_VERSION, "$1$3") : content).update("\0");
	}
	// The parts of nsh.json a package brings with it, or that only name a release.
	const { version: _version, build: _build, theme: _theme, tailwind: _tailwind, store: _store, ...installed } = app;
	return hash.update(JSON.stringify(installed)).digest("hex");
}

/** Gives the native module its version: the last app's when it is the same module, and one of its own otherwise, so an
 * update made for this app isn't offered to one with another module. */
function setNativeVersion(hash: string, build: number) {
	const [major, minor] = nativeVersion().split(".");
	const next = last === null ? nativeVersion() : hash === last.native.hash ? last.native.version : `${major}.${minor}.${build}`;
	if (next === nativeVersion()) return;
	for (const file of VERSIONED) {
		const text = readFileSync(join(root, file), "utf8");
		if (!OWN_VERSION.test(text)) stop(`No version of divergent-native in ${file}.`);
		writeFileSync(join(root, file), text.replace(OWN_VERSION, `$1${next}$3`));
	}
	console.log(`divergent-native is ${next} now`);
}

/** Writes the version this release has into nsh.json, which the app is packaged from. */
function setVersion() {
	const text = readFileSync(CONFIG, "utf8");
	if ((JSON.parse(text) as { version: string }).version !== app.version) writeFileSync(CONFIG, withVersion(text, app.version));
}

/** Whether HEAD makes the same app as a commit: nothing the app carries differs but its version numbers. */
function sameApp(commit: string): boolean {
	if (read("git", "-C", root, "cat-file", "-t", commit) !== "commit") return false;
	const apart = /^(docs|relay|helper|test|\.github|core\/(test|scripts)|server\/(divergent-server|prototypes))\/|^server\/Cargo\.|^[^/]+\.(md|test\.tsx?)$|^release\.json$/;
	const at = (ref: string, file: string) => {
		const text = read("git", "-C", root, "show", `${ref}:${file}`);
		return file === "nsh.json" ? JSON.stringify({ ...JSON.parse(text), version: "" }) : text.replace(OWN_VERSION, "$1$3");
	};
	const changed = read("git", "-C", root, "diff", "--name-only", "--no-renames", commit, "HEAD").split("\n").filter((f) => f !== "" && !apart.test(f));
	return changed.every((f) => (f === "nsh.json" || VERSIONED.includes(f)) && at(commit, f) === at("HEAD", f));
}

const keysDir = process.env.DIVERGENT_UPDATE_KEYS ?? join(homedir(), ".config/divergent/update-keys");
function key(name: string): string {
	const path = join(keysDir, name);
	return existsSync(path) ? path : stop(`No ${name} in ${keysDir}. Installed apps take only updates signed with it.`);
}

/** Why updates can't be published, or null when they can: installed apps download them without signing in. */
function feedProblem(): string | null {
	const visibility = read("gh", "repo", "view", app.updater.github, "--json", "visibility", "--jq", ".visibility");
	if (visibility === "PUBLIC") return null;
	return visibility === "" ? `the repository ${app.updater.github} doesn't exist (nsh.json's updater.github)` : `the repository ${app.updater.github} isn't public, so apps can't download from it`;
}

const archives = (dir: string) => (existsSync(dir) ? readdirSync(dir).filter((f) => f.startsWith(`${app.name}-`) && ((f.includes("-macos-") && f.endsWith(".tar.gz")) || ANDROID.test(f))).map((f) => join(dir, f)) : []);

/** Why the Android app can't be released from this Mac, or null when it can. */
function androidProblem(): string | null {
	if (SITE === null) return "src/feeds.ts has no SITE, and an app keeps the addresses it ships with";
	const missing = ["android.jks", "android.password"].find((f) => !existsSync(join(keysDir, f)));
	if (missing !== undefined) return `there is no ${missing} in ${keysDir}`;
	const unset = ["ANDROID_HOME", "JAVA_HOME"].find((name) => !process.env[name]);
	return unset === undefined ? null : `${unset} isn't set`;
}

/** The site's bucket, or null when there is no site yet. */
function siteBucket(): Bucket | null {
	if (SITE === null) return null;
	return bucketIn(keysDir) ?? stop(`No r2.json in ${keysDir}, so ${SITE} can't be updated.`);
}

/** Copies the newest release to the site. The release is out by then, so a failure says how to try again. */
async function updateSite() {
	const bucket = siteBucket();
	if (SITE === null || bucket === null) return;
	console.log(`\nCopying the release to ${SITE}`);
	try {
		await copyToSite(app.updater.github, bucket, SITE);
	} catch (error) {
		stop(`The site wasn't updated: ${error instanceof Error ? error.message : String(error)} GitHub has the release. Try again with: bun run release site`);
	}
}

/** Publishes one release for installed apps: the apps' archives, a package of the UI's code, or both, with the record of
 * the app they are for. */
async function publish(build: number, record: Release, files: { archives: string[]; package?: string }) {
	const dist = join(out, "update");
	const tag = `v${app.version}-${build}`;
	const manifest = ["nsh", "update-manifest", ...files.archives, ...(files.package === undefined ? [] : ["--package", files.package]), "--key", key("update.secret")];
	// The site's manifest names the files beside it; GitHub's names this release's, which a newer one doesn't move.
	run([...manifest, "-o", dist]);
	for (const end of ["", ".sig"]) renameSync(join(dist, `latest.json${end}`), join(dist, `site.json${end}`));
	run([...manifest, "--base-url", `https://github.com/${app.updater.github}/releases/download/${tag}`, "-o", dist]);
	writeFileSync(join(dist, "release.json"), text(record));
	const assets = [...files.archives, ...(files.package === undefined ? [] : [files.package]), ...["release.json", "site.json", "site.json.sig", "latest.json", "latest.json.sig"].map((f) => join(dist, f))];
	// The tag goes on the commit it was built from, once GitHub has that commit.
	const head = read("git", "-C", root, "rev-parse", "HEAD");
	const target = read("git", "-C", root, "branch", "-r", "--contains", head) === "" ? [] : ["--target", head];
	// gh uploads the files to a draft and publishes it last, so no app finds a manifest before its files.
	run(["gh", "release", "create", tag, ...assets, ...target, "--repo", app.updater.github, "--title", `${app.name} ${app.version} (${build})`, "--notes", ""]);
	await updateSite();
}

/** An empty folder for what `publish` uploads. */
function freshDist(): string {
	const dist = join(out, "update");
	rmSync(dist, { recursive: true, force: true });
	mkdirSync(dist, { recursive: true });
	return dist;
}

const buildCore = () => run(["bun", "build.ts"], join(root, "core"));

async function releaseOta(): Promise<never> {
	if (last === null) stop("No release.json: release the apps first (bun run release). Apps from before updates can't take one.");
	const build = nextBuild(Math.max(await uploaded(await appId()), last.build, offered?.build ?? 0), false);
	app.version = atLeast(app.version, last.version);
	if (!dryRun) buildCore();
	const problems = [
		...(app.version === last.version ? [] : [`nsh.json says ${app.version}, but the installed app is ${last.version}: a new version is a new app`]),
		...(nativeHash() === last.native.hash ? [] : ["the native part changed since the last app: release the apps instead"]),
		...[feedProblem()].filter((p) => p !== null),
	];
	console.log(`${app.name} ${app.version} (${build}), the UI's code → ${app.updater.github}`);
	if (problems.length > 0) stop(`It can't be an update: ${problems.join("; ")}.`);
	siteBucket();
	if (dryRun) process.exit(0);
	setVersion();
	setNativeVersion(last.native.hash, build);
	run(["nsh", "check"]);
	const dist = freshDist();
	const file = join(dist, `${app.id}-${build}.nshpkg`);
	run(["nsh", "publish", "--key", key("release.secret"), "--cert", key("release.cert"), "--build", String(build), "-o", file]);
	// Apps read only the newest release, so this one still offers the apps to devices that don't have them yet.
	if (offered !== null) run(["gh", "release", "download", `v${offered.version}-${offered.build}`, "--repo", app.updater.github, "--pattern", "*-macos-*.tar.gz", "--pattern", "*-android-*.apk", "--dir", dist]);
	await publish(build, last, { archives: archives(dist), package: file });
	console.log(`\nReleased ${app.name} ${app.version} (${build}). Apps download it within six hours and run it from their next start.`);
	process.exit(0);
}

// ---- the release --------------------------------------------------------------------

if (site) {
	if (SITE === null) stop("src/feeds.ts has no SITE yet.");
	if (!dryRun) await updateSite();
	process.exit(0);
}
if (changed) {
	const base = offered?.record?.commit;
	const isNew = base === undefined || !sameApp(base);
	const commits = isNew && base !== undefined ? read("git", "-C", root, "log", "--first-parent", "--format=- %s", `${base}..HEAD`) : "";
	console.log(isNew ? `The app changed since ${offered?.version ?? "the start"}\n${commits}` : `Nothing to release: the app is the one published as ${offered?.version} (${offered?.build}).`);
	// For release.yml: whether to go on, and what the run's page lists.
	if (process.env.GITHUB_OUTPUT) appendFileSync(process.env.GITHUB_OUTPUT, `changed=${isNew}\n`);
	if (process.env.GITHUB_STEP_SUMMARY) appendFileSync(process.env.GITHUB_STEP_SUMMARY, isNew ? `### To release, since ${offered?.version ?? "the start"}\n\n${commits}\n` : "Nothing to release.\n");
	process.exit(0);
}
if (ota) await releaseOta();

const id = await appId();
if (unlessReleased && (await recordsRelease(id))) {
	console.log(`Nothing to release: this commit records build ${committed?.build}, which is on TestFlight.`);
	process.exit(0);
}
const sameIos = since !== undefined && sameApp(since);
const sameMac = ifChanged && offered?.record?.commit !== undefined && sameApp(offered.record.commit);
// One that changed takes the other along, so both keep one number.
if ((!ios || sameIos) && (!mac || sameMac)) {
	// Said first: daily.ts looks for it. An earlier run may have reached GitHub and not the site.
	console.log(`Nothing to release: the app is the one ${mac ? `published as ${offered?.version} (${offered?.build})` : `of ${since?.slice(0, 7)}`}.`);
	if (mac && !dryRun) await updateSite();
	process.exit(0);
}
const installed = mac ? Number.parseInt(plist("CFBundleVersion"), 10) || 0 : 0;
// The record and the installed app count only once they have been released with this script: earlier builds were all 1.
const build = nextBuild(Math.max(await uploaded(id), last === null ? 0 : Math.max(last.build, installed), offered?.build ?? 0), !mac);
const store = ios ? await storeSigning() : null;
const xcode = ios ? releasedXcode() : null;
const identity = mac ? macIdentity() : null;
const feed = mac ? feedProblem() : null;
const noAndroid = mac ? (feed ?? androidProblem()) : null;

// What Macs were offered decides, not the record: when an earlier try raised the version and stopped, it stays.
const before = app.version;
app.version = mac ? macVersion(before, offered?.version ?? last?.version ?? null) : atLeast(before, last?.version ?? before);

console.log(`${app.name} ${app.version} (${build})`);
if (app.version !== before) console.log(`  The version goes up from ${before}${mac ? ", or Macs wouldn't be offered it" : ", to the last release's"}`);
if (store !== null) console.log(`  iPhone and iPad → TestFlight, ${store.profiles.map(({ profile }) => (profile === null ? "with a new App Store profile" : `with the profile "${profile.attributes.name}"`)).join(" and ")}`);
if (identity !== null) console.log(`  Mac → ${INSTALLED}${publishOnly ? " unless it is open" : ""}, signed by ${identity.slice(0, 8)}`);
if (mac) console.log(feed === null ? `  Installed Macs → ${app.updater.github}` : `  Installed Macs get no update: ${feed}`);
if (mac) console.log(noAndroid === null ? "  Android → the same, as an APK" : `  Android → not released: ${noAndroid}`);
if (mac && feed === null && noAndroid !== null && offered?.android) stop("Installed Android apps would no longer be offered the last one. Fix that first.");
if (mac && feed === null) siteBucket();
if (publishOnly && feed !== null) stop(`Nothing to publish to: ${feed}.`);
if (dryRun) process.exit(0);

setVersion();
// Both apps carry the agent core as it is now, and both are built before anything leaves this Mac.
buildCore();
const hash = nativeHash();
setNativeVersion(hash, build);
run(["nsh", "check"]);
if (store !== null) {
	const env = { ...process.env, DEVELOPER_DIR: `${xcode}/Contents/Developer` };
	const dir = mkdtempSync(join(tmpdir(), "divergent-profile-"));
	try {
		const paths: string[] = [];
		for (const [i, { bundle, profile }] of store.profiles.entries()) {
			const made = profile ?? (await createProfile(bundle, store.certificate));
			paths.push(join(dir, `store-${i}.mobileprovision`));
			writeFileSync(paths[i]!, Buffer.from(made.attributes.profileContent!, "base64"));
		}
		run(["nsh", "package", "--target", "ios", "--build", String(build), "--sign", sha1(store.certificate.attributes.certificateContent!), ...paths.flatMap((path) => ["--profile", path])], root, env);
	} finally {
		rmSync(dir, { recursive: true });
	}
}
if (identity !== null) {
	for (const old of archives(out)) rmSync(old);
	run(["nsh", "package", "--target", "macos", "--build", String(build), "--sign", identity]);
}
if (mac && noAndroid === null) {
	const env = { ...process.env, NSH_KEYSTORE_PASSWORD: readFileSync(key("android.password"), "utf8").trim() };
	run(["nsh", "package", "--target", "android", "--abi", "arm64-v8a", "--build", String(build), "--keystore", key("android.jks"), "--key-alias", "divergent"], root, env);
}

const made: Release = { version: app.version, build, commit: read("git", "-C", root, "rev-parse", "HEAD"), native: { version: nativeVersion(), hash } };
const record = () => writeFileSync(RECORD, text(made));
if (ios) {
	run(["nsh", "publish", "ios", join(out, "Divergent.ipa"), "--app-id", id, "--testflight-only", "--no-wait"]);
}
if (mac) {
	if (!publishOnly) await install();
	record();
	if (feed === null) {
		freshDist();
		await publish(build, made, { archives: archives(out) });
	}
	// Once it is published, so this Mac never has a version that others weren't offered.
	if (publishOnly) installIfClosed();
}
// Last, since Apple can take long and the other apps needn't wait for it. What it refuses at once stopped the upload.
if (ios) {
	await processed(id, build);
	record();
}
console.log(`\nReleased ${app.name} ${app.version} (${build}). Commit release.json and what else it changed (git status).`);
