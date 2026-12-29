// Photo Search on iPhone and iPad (capabilities.md "Device tools"): the photos themselves, which only this device shows. A
// bot's search opens here with its words; the person can search for themselves too. Nothing leaves the device.

import { AppSettings } from "nsh/mobile";
import { cleanup, effect, Image, lifecycle, resource, signal, Text, untracked, View } from "nsh";
import { t } from "nsh/i18n";
import { Agent } from "divergent-native";
import { Page } from "../components/Page";
import { errorText } from "../errors";
import { formatLocale } from "../language";
import type { PhotoAsk } from "../nav";
import { Button, ContentSheet, Empty, IconButton, Progress, SearchField, Spinner } from "../ui";

type Hit = { id: string; date: number | null };
type Result = { status: string; looked: number; total: number; photos: Hit[] };

/** Small pictures drawn already, by photo: a page scrolled or opened again doesn't draw them anew. */
const drawn = new Map<string, Promise<string | null>>();
const pictureOf = (id: string, side: number): Promise<string | null> => Agent.photosPicture(id, side).then((data) => (data ? `data:image/jpeg;base64,${data as string}` : null));
function smallOf(id: string) {
	let found = drawn.get(id);
	if (found === undefined) {
		found = pictureOf(id, 300).catch(() => null);
		drawn.set(id, found);
		if (drawn.size > 200) drawn.delete(drawn.keys().next().value!);
	}
	return found;
}

const count = (n: number) => n.toLocaleString(formatLocale());
const dated = (hit: Hit) => (hit.date === null ? t("photos.undated") : new Date(hit.date).toLocaleDateString(formatLocale(), { year: "numeric", month: "short", day: "numeric" }));

function Tile(props: { hit: Hit; onPress: () => void }) {
	const uri = resource(() => props.hit.id, smallOf);
	return (
		<View role="button" accessibilityLabel={t("photos.of", { date: dated(props.hit) })} onPress={props.onPress} class="aspect-square overflow-hidden rounded-(--radius-md) bg-muted active:opacity-80" style={{ width: "31.5%" }} testID={`photo-${props.hit.id}`}>
			<If when={uri()}>{(src) => <Image src={src()} accessibilityElementsHidden class="size-full object-cover" />}</If>
		</View>
	);
}

function Preview(props: { hit: Hit }) {
	const uri = resource(() => props.hit.id, (id) => pictureOf(id, 1600).then((src) => ({ src }), () => ({ src: null })));
	return (
		<If when={uri()} else={<View class="h-60 items-center justify-center"><Spinner size={20} /></View>}>
			<If when={uri()?.src} else={<Text class="py-10 text-center text-base text-muted-foreground">{t("photos.away")}</Text>}>
				{(src) => <Image src={src()} accessibilityLabel={t("photos.of", { date: dated(props.hit) })} class="w-full rounded-(--radius-md) object-contain" style={{ height: 460 }} testID="photo-preview" />}
			</If>
		</If>
	);
}

export function PhotoSearchPage(props: { ask?: PhotoAsk }) {
	const query = signal(props.ask?.query ?? "");
	const result = signal<Result | null>(null);
	const failed = signal<string | null>(null);
	const open = signal<Hit | null>(null);
	let asked = 0;
	const look = async (permit = false) => {
		const mine = ++asked;
		const words = untracked(query).trim();
		// The bot's other words and its dates belong to its own search.
		const ask = props.ask && words === props.ask.query.trim() ? props.ask : { query: words };
		try {
			const found = (await Agent.photosPage({ ...ask, ask: permit })) as Result;
			if (mine === asked) (result.set(found), failed.set(null));
		} catch (error) {
			if (mine === asked) failed.set(errorText(error));
		}
	};
	effect(() => {
		query();
		const timer = setTimeout(() => void look(), 250);
		cleanup(() => clearTimeout(timer));
	});
	const working = () => {
		const now = result();
		return now !== null && (now.status === "granted" || now.status === "limited") && now.looked < now.total;
	};
	// While photos are being looked at, more may match.
	effect(() => {
		if (!working() || lifecycle() !== "active") return;
		const timer = setInterval(() => void look(), 3_000);
		cleanup(() => clearInterval(timer));
	});
	const status = () => result()?.status;
	return (
		<Page title={t("photos.title")} grouped testID="photo-search">
			<If when={status() !== "default" && status() !== "denied"} else={
				<Empty
					icon="image"
					title={t(status() === "denied" ? "photos.denied" : "photos.ask")}
					description={t(status() === "denied" ? "photos.deniedDetail" : "photos.askDetail")}
					action={<Button label={t(status() === "denied" ? "settings.notifications.openSettings" : "photos.allow")} variant="primary" onPress={() => void (status() === "denied" ? AppSettings.open().catch(() => {}) : look(true))} testID="photos-allow" />}
				/>
			}>
				<SearchField value={query()} onChange={query.set} placeholder={t("photos.search")} label={t("photos.search")} testID="photos-query" />
				<If when={working()}>
					<View class="gap-2" testID="photos-progress">
						<Progress value={(result()?.looked ?? 0) / Math.max(1, result()?.total ?? 1)} label={t("photos.progress", { looked: count(result()?.looked ?? 0), total: count(result()?.total ?? 0) })} />
						<Text class="text-[13px] text-muted-foreground">{t("photos.progress", { looked: count(result()?.looked ?? 0), total: count(result()?.total ?? 0) })}</Text>
					</View>
				</If>
				<If when={status() === "limited"}>
					<Text class="text-[13px] text-muted-foreground">{t("photos.limited")}</Text>
				</If>
				<If when={failed()}>
					<Text class="text-[13px] text-destructive" testID="photos-failed">{failed()}</Text>
				</If>
				<If when={result()} else={<View class="items-center py-10"><Spinner size={20} /></View>}>
					<If when={(result()?.photos.length ?? 0) > 0} else={
						<Empty icon="image" title={t(query().trim() ? "photos.none" : "photos.start")} description={t(query().trim() ? "photos.noneDetail" : "photos.startDetail")} />
					}>
						<View class="flex-row flex-wrap gap-2">
							<Each of={result()?.photos ?? []} key={(hit) => hit.id}>{(hit) => <Tile hit={hit()} onPress={() => open.set(hit())} />}</Each>
						</View>
					</If>
				</If>
			</If>
			<ContentSheet open={open() !== null} onClose={() => open.set(null)} label={open() ? dated(open()!) : ""} testID="photo-sheet">
				<View class="gap-3 px-4">
					<View class="flex-row items-center gap-2">
						<View class="w-11" />
						<Text role="header" class="flex-1 truncate text-center text-[17px] font-semibold text-foreground">{open() ? dated(open()!) : ""}</Text>
						<IconButton icon="x" label={t("common.close")} variant="secondary" shape="round" onPress={() => open.set(null)} testID="photo-close" />
					</View>
					<If when={open()}>{(hit) => <Preview hit={hit()} />}</If>
				</View>
			</ContentSheet>
		</Page>
	);
}
