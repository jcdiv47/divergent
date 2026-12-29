// The user's own limits (runtime.md "Cost controls"): a day's for all routines, a month's for each. They stop new
// unattended work and nothing else.
import { expect, test } from "bun:test";
import { BACKGROUND_CONTEXT as context } from "@earendil-works/chord/context";
import { UsageDoc } from "@earendil-works/pi-durable";
import { emitted, keyed } from "./support/host.ts";
import { start, until } from "./support/live.ts";
import { RoutinesDoc, SpendDoc } from "../src/agent/state.ts";

async function begin() {
	const a = await start();
	const state = () => emitted.filter((m) => m.type === "state").at(-1)!;
	return {
		...a,
		state,
		titles: () => a.items().map((i) => (i.card?.title as { key?: string } | undefined)?.key).filter((key) => key !== undefined),
		/** As if the bot's own answers had cost this much more. */
		spend: (usd: number) =>
			a.app.harness.commit(async (tx) => {
				const usage = await tx.doc(UsageDoc, a.app.threadOf("jarvis") as never);
				usage.models["faux/x"] = { cost: { total: ((usage.models["faux/x"] as unknown as { cost: { total: number } } | undefined)?.cost.total ?? 0) + usd } } as never;
			}, context),
	};
}

test("at the daily limit routines that need a model wait for tomorrow, and nothing else does", async () => {
	const a = await begin();
	await a.make({ name: "Brief", instruction: "Say something" });
	await a.spend(3);
	expect((await a.ask({ type: "limits-save", dailyUsd: 0 })).ok).toBe(false);
	expect((await a.ask({ type: "limits-save", dailyUsd: 2 })).ok).toBe(true);
	// What was spent before it was turned on doesn't count.
	expect(await a.due()).toBe("outcome.delivered");
	await a.spend(2.5);
	const sent = a.sent.length;
	expect(await a.due()).toBe("outcome.dayLimit");
	expect(await a.due()).toBe("outcome.dayLimit");
	expect(a.sent.length).toBe(sent);
	await until("the notice", () => a.titles().includes("notice.dayLimit"));
	expect(a.titles().filter((key) => key === "notice.dayLimit").length).toBe(1);
	expect((await a.routine())!.status).toBe("enabled");
	expect(a.state().spending).toMatchObject({ today: 2.5, dailyUsd: 2 });

	// A check that only posts a text costs nothing; a message of the user's own runs.
	const change = (to: object) => a.app.harness.commit(async (tx) => void Object.assign((await tx.doc(RoutinesDoc)).routines.r1!, to), context);
	await change({ check: "return 1", action: { kind: "notify", text: "Look" } });
	expect(await a.due()).toBe("outcome.reminded");
	await change({ screen: "Is it?" });
	expect(await a.due()).toBe("outcome.dayLimit");
	await a.ask({ type: "submit", text: "Hello" });
	await until("the answer", () => a.sent.length > sent);

	// Another day, or a higher limit.
	await a.app.harness.commit(async (tx) => void ((await tx.doc(SpendDoc)).day!.key = "2020-01-01"), context);
	a.verdicts.push("YES", "YES");
	expect(await a.due()).toBe("outcome.reminded");
	await a.spend(2);
	expect(await a.due()).toBe("outcome.dayLimit");
	expect((await a.ask({ type: "limits-save", dailyUsd: 20 })).ok).toBe(true);
	expect(await a.due()).toBe("outcome.reminded");
	await a.app.close();
	keyed.clear();
}, 30_000);

test("a routine pauses at its limit for the month, until the limit is raised", async () => {
	const a = await begin();
	await a.make({ name: "Brief", instruction: "Say something" });
	const cost = a.app.costOf.bind(a.app);
	a.app.costOf = async () => 3;
	expect(await a.due()).toBe("outcome.delivered");
	expect((await a.routine())!).toMatchObject({ status: "enabled", month: { usd: 3 } });
	expect(await a.due()).toBe("outcome.delivered");
	expect((await a.routine())!).toMatchObject({ status: "paused", month: { usd: 6, reached: true } });
	await until("the notice", () => a.titles().includes("notice.routineLimit"));
	expect((await a.ask({ type: "routine", id: "r1", op: "resume" })).ok).toBe(false);
	// Still too low.
	expect((await a.ask({ type: "routine", id: "r1", op: "limit", capUsd: 5.5 })).ok).toBe(true);
	expect((await a.routine())!.status).toBe("paused");
	expect((await a.ask({ type: "routine", id: "r1", op: "limit", capUsd: 10 })).ok).toBe(true);
	expect((await a.routine())!).toMatchObject({ status: "enabled", capUsd: 10 });
	expect((await a.routine())!.month!.reached).toBeUndefined();

	// Last month's cost doesn't count, but doesn't resume one either.
	expect(await a.due()).toBe("outcome.delivered");
	await a.app.harness.commit(async (tx) => void Object.assign((await tx.doc(RoutinesDoc)).routines.r1!, { status: "paused", month: { key: "2020-01", usd: 50, reached: true } }), context);
	expect((await a.ask({ type: "routine", id: "r1", op: "resume" })).ok).toBe(true);
	expect(await a.due()).toBe("outcome.delivered");
	expect((await a.routine())!.month).toEqual({ key: a.app.month(), usd: 3 });
	a.app.costOf = cost;
	expect(await a.app.costOf(a.app.threadOf("jarvis"))).toBe(0);
	await a.app.close();
	keyed.clear();
}, 30_000);
