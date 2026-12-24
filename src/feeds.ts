// Where installed apps look for updates, in order (docs/architecture/platforms.md "Updates"). The release script reads
// this too. An installed app keeps the addresses it was built with, so SITE must stay ours once an app has shipped with it.

/** Our own site, `https://…` without a slash at the end, for where GitHub is hard to reach. With null there is
 * only GitHub, and no Android app is published. */
export const SITE: string | null = "https://divergent-updates.jiaqicai.com";

/** The newest release of the repository nsh.json's `updater.github` names. */
const GITHUB = "https://github.com/jcdiv47/divergent/releases/latest/download";

/** The signed manifests to ask. The next one is asked only when one can't be reached or its download fails. */
export const FEEDS: readonly string[] = [SITE, GITHUB].filter((at) => at !== null).map((at) => `${at}/latest.json`);
