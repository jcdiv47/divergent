// The app's version, which a release of the Mac app raises (release.ts).

const parts = (version: string): [number, number, number] => {
	const match = /^(\d+)\.(\d+)\.(\d+)$/.exec(version);
	if (match === null) throw new Error(`"${version}" is not a version like 0.0.2`);
	return [Number(match[1]), Number(match[2]), Number(match[3])];
};

/** The higher of two versions. */
export function atLeast(version: string, floor: string): string {
	const [a, b] = [parts(version), parts(floor)];
	const at = a.findIndex((n, i) => n !== b[i]);
	return at >= 0 && a[at]! < b[at]! ? floor : version;
}

/** The version of a new Mac app. Macs that run `published` are offered only a higher one: `current` when it already is,
 * the next patch of `published` otherwise. */
export function macVersion(current: string, published: string | null): string {
	parts(current);
	if (published === null) return current;
	const [major, minor, patch] = parts(published);
	return atLeast(published, current) !== published ? current : `${major}.${minor}.${patch + 1}`;
}

/** The build number after the highest used. TestFlight alone takes odd ones and everything else even ones, so the two
 * workflows can run at once without giving two apps one number. */
export function nextBuild(highest: number, testFlightOnly: boolean): number {
	const next = highest + 1;
	return (next % 2 === 1) === testFlightOnly ? next : next + 1;
}

/** nsh.json's text with `next` as the app's version, and nothing else changed. */
export function withVersion(text: string, next: string): string {
	const { version } = JSON.parse(text) as { version: string };
	const changed = text.replace(`"version": ${JSON.stringify(version)}`, `"version": ${JSON.stringify(next)}`);
	if ((JSON.parse(changed) as { version: string }).version !== next) throw new Error("Can't find the version in nsh.json");
	return changed;
}
