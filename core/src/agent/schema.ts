// A JSON Schema checker for the subset typed results, artifact data and tool arguments use: type, properties,
// required, items, enum, const, minimum/maximum, minItems/maxItems, oneOf/anyOf. It reports the first failing field by
// path, so a refused report or artifact names exactly what to fix (orchestration.md "Reports and typed results").

type Schema = {
	type?: string | string[];
	properties?: Record<string, Schema>;
	required?: string[];
	items?: Schema;
	enum?: unknown[];
	const?: unknown;
	minimum?: number;
	maximum?: number;
	minItems?: number;
	maxItems?: number;
	minLength?: number;
	maxLength?: number;
	oneOf?: Schema[];
	anyOf?: Schema[];
	additionalProperties?: boolean | Schema;
};

function typeOf(value: unknown): string {
	if (value === null) return "null";
	if (Array.isArray(value)) return "array";
	if (typeof value === "number") return Number.isInteger(value) ? "integer" : "number";
	return typeof value;
}

function matchesType(value: unknown, type: string): boolean {
	const actual = typeOf(value);
	if (type === "number") return actual === "number" || actual === "integer";
	return actual === type;
}

/** The first problem as `path: message`, or undefined when `value` matches. */
export function firstError(schema: unknown, value: unknown, path = "$"): string | undefined {
	if (schema === undefined || schema === null || schema === true) return undefined;
	if (typeof schema !== "object") return undefined;
	const s = schema as Schema;
	if (s.anyOf !== undefined || s.oneOf !== undefined) {
		const options = s.anyOf ?? s.oneOf ?? [];
		const errors = options.map((option) => firstError(option, value, path));
		if (!errors.some((e) => e === undefined)) return errors[0] ?? `${path}: does not match any allowed shape`;
	}
	if (s.const !== undefined && JSON.stringify(s.const) !== JSON.stringify(value)) return `${path}: must be ${JSON.stringify(s.const)}`;
	if (s.enum !== undefined && !s.enum.some((option) => JSON.stringify(option) === JSON.stringify(value))) {
		return `${path}: must be one of ${s.enum.map((o) => JSON.stringify(o)).join(", ")}`;
	}
	if (s.type !== undefined) {
		const types = Array.isArray(s.type) ? s.type : [s.type];
		if (!types.some((type) => matchesType(value, type))) return `${path}: expected ${types.join(" or ")}, got ${typeOf(value)}`;
	}
	if (typeof value === "number") {
		if (s.minimum !== undefined && value < s.minimum) return `${path}: must be at least ${s.minimum}`;
		if (s.maximum !== undefined && value > s.maximum) return `${path}: must be at most ${s.maximum}`;
	}
	if (typeof value === "string") {
		if (s.minLength !== undefined && value.length < s.minLength) return `${path}: must have at least ${s.minLength} characters`;
		if (s.maxLength !== undefined && value.length > s.maxLength) return `${path}: must have at most ${s.maxLength} characters`;
	}
	if (Array.isArray(value)) {
		if (s.minItems !== undefined && value.length < s.minItems) return `${path}: needs at least ${s.minItems} items`;
		if (s.maxItems !== undefined && value.length > s.maxItems) return `${path}: allows at most ${s.maxItems} items`;
		if (s.items !== undefined) {
			for (let index = 0; index < value.length; index++) {
				const error = firstError(s.items, value[index], `${path}[${index}]`);
				if (error !== undefined) return error;
			}
		}
	}
	if (value !== null && typeof value === "object" && !Array.isArray(value)) {
		const object = value as Record<string, unknown>;
		for (const key of s.required ?? []) {
			if (object[key] === undefined) return `${path}.${key}: is required`;
		}
		for (const [key, child] of Object.entries(s.properties ?? {})) {
			if (object[key] === undefined) continue;
			const error = firstError(child, object[key], `${path}.${key}`);
			if (error !== undefined) return error;
		}
		if (s.additionalProperties === false) {
			for (const key of Object.keys(object)) {
				if (!(key in (s.properties ?? {}))) return `${path}.${key}: is not allowed`;
			}
		}
	}
	return undefined;
}

/** Whether `schema` looks like a JSON Schema object at all. */
export function isSchema(value: unknown): boolean {
	return value !== null && typeof value === "object" && !Array.isArray(value);
}
