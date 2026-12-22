// The app's version, which a release of the Mac app raises (release.ts).

const parts = (version: string): [number, number, number] => {
	const match = /^(\d+)\.(\d+)\.(\d+)$/.exec(version);
	if (match === null) throw new Error(`"${version}" is not a version like 0.0.2`);
	return [Number(match[1]), Number(match[2]), Number(match[3])];
};

/** The version of a new Mac app. Macs that run `published` are offered only a higher one: `current` when it already is,
 * the next patch of `published` otherwise. */
export function macVersion(current: string, published: string | null): string {
	const now = parts(current);
	if (published === null) return current;
	const before = parts(published);
	const at = now.findIndex((n, i) => n !== before[i]);
	return at >= 0 && now[at]! > before[at]! ? current : `${before[0]}.${before[1]}.${before[2] + 1}`;
}

/** nsh.json's text with `next` as the app's version, and nothing else changed. */
export function withVersion(text: string, next: string): string {
	const { version } = JSON.parse(text) as { version: string };
	const changed = text.replace(`"version": ${JSON.stringify(version)}`, `"version": ${JSON.stringify(next)}`);
	if ((JSON.parse(changed) as { version: string }).version !== next) throw new Error("Can't find the version in nsh.json");
	return changed;
}
