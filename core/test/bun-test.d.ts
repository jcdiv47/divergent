// The few `bun:test` functions the core's tests use (the core type-checks without Bun's own types).
declare module "bun:test" {
	export function test(name: string, body: () => void | Promise<void>): void;
	export function expect(value: unknown): {
		toBe(expected: unknown): void;
		toEqual(expected: unknown): void;
		toContain(expected: unknown): void;
		toThrow(message?: string | RegExp): void;
		not: { toContain(expected: unknown): void; toThrow(): void };
	};
}
