// Releases the apps from this Mac when main changed them: the iPhone and iPad app to TestFlight soon after each push, the
// Mac and Android apps once a day. Installed apps download the release by themselves (docs/architecture/platforms.md
// "Updates"), and nothing here closes the one in use.
//
//   bun run daily on       ios: looks at main every 5 minutes; mac: every day at 05:00, or when this Mac next wakes
//   bun run daily off      no more; the copies of the repository stay
//   bun run daily now      starts a run at once, and tries again what failed
//   bun run daily status   whether they are on, and how the last runs ended
//
// Each takes ios or mac after it, to mean one of the two.
//
// A launch agent runs each in a copy of the repository of its own, so unfinished work here never ships, nothing here is
// disturbed, and one can build while the other does. Each run takes GitHub's main and stops when the app is the one
// released last. Before release.ts builds, signs and publishes, the Mac's runs every test, and the iPhone's the core's:
// pull requests ran the others. They commit nothing. The keys stay on this Mac (DEVELOPMENT.md "Release").

import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, dirname, join } from "node:path";

type Job = { name: "ios" | "mac"; label: string; log: string; copy: string; when: string; schedule: string };
const job = (name: Job["name"], id: string, title: string, when: string, schedule: string): Job => ({
	name,
	label: `dev.divergent.${id}`,
	log: join(homedir(), `Library/Logs/Divergent ${title}.log`),
	copy: join(homedir(), `.local/share/divergent-${id}`),
	when,
	schedule,
});
const JOBS = [
	job("ios", "testflight", "TestFlight", "within 5 minutes of a push to main", "<key>StartInterval</key><integer>300</integer><key>RunAtLoad</key><true/>"),
	job("mac", "release", "Release", "every day at 05:00, or when this Mac next wakes", "<key>StartCalendarInterval</key><dict><key>Hour</key><integer>5</integer><key>Minute</key><integer>0</integer></dict>"),
];
const plistOf = ({ label }: Job) => join(homedir(), `Library/LaunchAgents/${label}.plist`);
const DOMAIN = `gui/${process.getuid!()}`;
const MINUTE = 60_000;

function stop(message: string): never {
	console.error(`daily: ${message}`);
	process.exit(1);
}

/** A command's output, or null when it fails. */
function read(...command: string[]): string | null {
	const { exitCode, stdout } = Bun.spawnSync(command, { stdin: "ignore", stderr: "ignore" });
	return exitCode === 0 ? stdout.toString().trim() : null;
}

const now = () => new Date().toISOString();

// What the iPhone's runs remember, as refs in their copy: the commit they last finished with, released or not, and the
// one last released.
const TRIED = "refs/daily/tried";
const RELEASED = "refs/daily/released";
const commitAt = ({ copy }: Job, ref: string) => read("git", "-C", copy, "rev-parse", "--verify", "--quiet", ref);
function remember({ copy }: Job, ref: string, commit: string) {
	if (read("git", "-C", copy, "update-ref", ref, commit) === null) stop(`Couldn't write ${ref} in ${copy}.`);
}

type Options = { cwd?: string; minutes?: number; env?: Record<string, string>; failed?: () => void };

/** Runs one step of a job, in its copy. A step that hangs, on a Keychain question nobody sees say, is stopped. */
function step(job: Job, command: string[], { cwd = job.copy, minutes = 10, env = {}, failed }: Options = {}): string {
	console.log(`\n$ ${command.join(" ")}`);
	const { exitCode, stdout } = Bun.spawnSync(command, { cwd, env: { ...process.env, ...env }, stdin: "ignore", stdout: "pipe", stderr: "inherit", timeout: minutes * MINUTE, killSignal: "SIGKILL" });
	console.log(stdout.toString().trimEnd());
	if (exitCode === 0) return stdout.toString();
	const why = `${command.slice(0, 4).join(" ")} ${exitCode === null ? `took over ${minutes} minutes` : `failed (exit ${exitCode})`}`;
	read("osascript", "-e", `display notification ${JSON.stringify(`${why}. See ${basename(job.log)} in Console.`)} with title "Divergent wasn't released"`);
	console.log(`${now()} failed: ${why}`);
	failed?.();
	process.exit(1);
}

/** Makes the copy what was just fetched. Ignored files stay: they are the build's caches. */
function checkOut(job: Job, options?: Options) {
	step(job, ["git", "reset", "--hard", "FETCH_HEAD"], options);
	step(job, ["git", "clean", "-fd"], options);
}

function runMac(job: Job) {
	console.log(`\n${now()} started`);
	step(job, ["git", "fetch", "origin", "main"]);
	checkOut(job);
	const core = { cwd: join(job.copy, "core") };
	const release = ["bun", "run", "release", "mac", "--publish", "--if-changed"];
	step(job, ["bun", "install", "--frozen-lockfile"], core);
	if (step(job, [...release, "--dry-run"], core).includes("Nothing to release")) {
		// Brings the site up to date when the last run couldn't.
		step(job, release, core);
	} else {
		step(job, ["bun", "run", "check"], core);
		step(job, ["bun", "test"], core);
		step(job, ["nsh", "test"], { minutes: 40 });
		step(job, release, { ...core, minutes: 60 });
	}
	console.log(`${now()} finished`);
}

function runIos(job: Job) {
	// Every 5 minutes, so it says nothing while there is nothing new, and a Mac that is offline isn't a failure.
	if (read("git", "-C", job.copy, "fetch", "origin", "main") === null) return console.log(`${now()} couldn't reach GitHub`);
	const head = commitAt(job, "FETCH_HEAD") ?? stop("The fetch brought no commit.");
	if (head === commitAt(job, TRIED)) return;
	console.log(`\n${now()} started`);
	// A commit that failed waits for the next push, or for `now`. One whose run was cut off, by a restart say, is tried again.
	const failed = () => remember(job, TRIED, head);
	checkOut(job, { failed });
	const core = { cwd: join(job.copy, "core"), failed };
	const released = commitAt(job, RELEASED);
	const release = ["bun", "run", "release", "ios", "--unless-released", ...(released === null ? [] : [`--since=${released}`])];
	step(job, ["bun", "install", "--frozen-lockfile"], core);
	if (!step(job, [...release, "--dry-run"], core).includes("Nothing to release")) {
		step(job, ["bun", "run", "check"], core);
		step(job, ["bun", "test"], core);
		// As in testflight.yml: a third of the time to link, for an app about 10 MB larger. Waiting for Apple can take 90 minutes.
		step(job, release, { ...core, minutes: 150, env: { CARGO_PROFILE_RUNNER_LTO: "thin", CARGO_PROFILE_RUNNER_CODEGEN_UNITS: "16" } });
	}
	remember(job, RELEASED, head);
	remember(job, TRIED, head);
	console.log(`${now()} finished`);
}

function on(job: Job) {
	const { name, label, log, copy, when, schedule } = job;
	const plist = plistOf(job);
	const tools = ["bun", "nsh", "cargo", "go", "gh", "git"].map((tool) => dirname(Bun.which(tool) ?? stop(`${tool} isn't installed.`)));
	const env: Record<string, string> = { PATH: [...new Set([...tools, "/usr/bin", "/bin", "/usr/sbin", "/sbin"])].join(":") };
	for (const name of ["NSH_APP_STORE_KEY_ID", "NSH_APP_STORE_ISSUER_ID"]) env[name] = process.env[name] ?? stop(`Set ${name}.`);
	// The Android app's; release.ts says when one is missing.
	for (const name of ["ANDROID_HOME", "JAVA_HOME"]) if (process.env[name]) env[name] = process.env[name];
	if (read("gh", "auth", "status") === null) stop("Sign in to GitHub first: gh auth login");
	if (!existsSync(copy)) {
		const origin = read("git", "-C", import.meta.dir, "remote", "get-url", "origin") ?? stop("This repository has no origin.");
		mkdirSync(dirname(copy), { recursive: true });
		if (read("git", "clone", origin, copy) === null) stop(`Couldn't clone ${origin}.`);
	}
	// An older script there would take one job for the other.
	if (read("git", "-C", copy, "fetch", "origin", "main") === null) stop("Couldn't fetch GitHub's main.");
	if (!read("git", "-C", copy, "show", "FETCH_HEAD:core/scripts/daily.ts")?.includes("function runIos(")) stop("GitHub's main doesn't have this script yet: push it first.");
	const entry = join(copy, "core/scripts/daily.ts");
	// caffeinate keeps the Mac awake until the run ends. Interactive, since macOS delays a background job's timers, and
	// tests that wait on them run out of time.
	const string = (value: string) => `<string>${value.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</string>`;
	mkdirSync(dirname(plist), { recursive: true });
	writeFileSync(
		plist,
		`<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
	<key>Label</key>${string(label)}
	<key>ProgramArguments</key><array>${["/usr/bin/caffeinate", "-i", process.execPath, entry, "run", name].map(string).join("")}</array>
	<key>EnvironmentVariables</key><dict>${Object.entries(env).map(([k, v]) => `<key>${k}</key>${string(v)}`).join("")}</dict>
	${schedule}
	<key>ProcessType</key><string>Interactive</string>
	<key>StandardOutPath</key>${string(log)}
	<key>StandardErrorPath</key>${string(log)}
</dict>
</plist>
`,
		{ mode: 0o600 },
	);
	read("launchctl", "bootout", `${DOMAIN}/${label}`);
	if (read("launchctl", "bootstrap", DOMAIN, plist) === null) stop("launchd didn't take the job.");
	console.log(`${name}: on, ${when}. Log: ${log}`);
}

function off(job: Job) {
	read("launchctl", "bootout", `${DOMAIN}/${job.label}`);
	rmSync(plistOf(job), { force: true });
	console.log(`${job.name}: off. The copy of the repository stays in ${job.copy}.`);
}

function start(job: Job) {
	if (read("launchctl", "print", `${DOMAIN}/${job.label}`) === null) stop(`${job.name} is off: bun run daily on ${job.name}`);
	if (job.name === "ios") read("git", "-C", job.copy, "update-ref", "-d", TRIED);
	if (read("launchctl", "kickstart", `${DOMAIN}/${job.label}`) === null) stop(`launchd didn't start ${job.name}.`);
	console.log(`${job.name}: started. Log: ${job.log}`);
}

function status({ name, label, log, when }: Job) {
	const job = read("launchctl", "print", `${DOMAIN}/${label}`);
	console.log(`${name}: ${job === null ? "off" : /\bstate = running/.test(job) ? "on, and running now" : `on, ${when}`}`);
	const lines = existsSync(log) ? readFileSync(log, "utf8").split("\n") : [];
	const last = lines.filter((l) => /^\d{4}-\d\d-\d\dT\S+ (started|finished|failed|couldn't)|^Nothing to release|^Released /.test(l)).slice(-3);
	console.log(last.length === 0 ? "  It hasn't run yet." : last.map((l) => `  ${l}`).join("\n"));
}

const [command, only, ...rest] = process.argv.slice(2);
const chosen = JOBS.filter(({ name }) => only === undefined || only === name);
const act = { on, off, now: start, status, run: (job: Job) => (job.name === "ios" ? runIos(job) : runMac(job)) }[command ?? ""];
if (act === undefined || chosen.length === 0 || rest.length > 0 || (command === "run" && only === undefined)) stop("Use on, off, now or status, and ios or mac after it for one of the two.");
for (const job of chosen) act(job);
