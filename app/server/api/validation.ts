import { ServerError } from "../../shared/inference/errors.ts";
import type { GenerationOptions, Message } from "../../shared/inference/types.ts";
import { messageParts, messages as validateMessages } from "../sessions/validation.ts";

export function object(
  value: unknown,
  allowed?: readonly string[],
): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value))
    throw new ServerError(400, "invalid_object", "Expected a JSON object");
  const result = value as Record<string, unknown>;
  if (allowed)
    for (const key of Object.keys(result)) {
      if (!allowed.includes(key))
        throw new ServerError(400, "unknown_field", `Unknown field: ${key}`);
    }
  return result;
}

export function string(value: unknown, name: string, max = 4096): string {
  if (
    typeof value !== "string" ||
    !value.trim() ||
    value.length > max ||
    value.includes("\0")
  )
    throw new ServerError(
      400,
      "invalid_field",
      `${name} must be a non-empty string of at most ${max} characters`,
    );
  return value;
}

export function integer(
  value: unknown,
  name: string,
  min = 0,
  max = Number.MAX_SAFE_INTEGER,
): number {
  if (
    !Number.isSafeInteger(value) ||
    Number(value) < min ||
    Number(value) > max
  )
    throw new ServerError(
      400,
      "invalid_field",
      `${name} must be an integer from ${min} to ${max}`,
    );
  return Number(value);
}

export function messages(value: unknown): Message[] {
  validateMessages(value);
  return value;
}

export function decision(value: unknown) {
  const input = object(value);
  if (input.media !== undefined) messageParts(input.media);
  return input;
}

const OPTIONS = [
  "systemPrompt",
  "includeReasoningHistory",
  "maxTokens",
  "temperature",
  "topP",
  "topK",
  "presencePenalty",
  "frequencyPenalty",
  "repetitionPenalty",
  "seed",
  "tools",
  "toolChoice",
  "responseFormat",
  "reasoningFormat",
  "template",
  "enableVision",
  "enableMtp",
  "mtpMaxDraftTokens",
  "prefixCache",
] as const;

export function generationOptions(value: unknown): GenerationOptions {
  const input = value === undefined ? {} : object(value, OPTIONS);
  for (const field of ["maxTokens", "topK", "seed", "mtpMaxDraftTokens"])
    if (input[field] !== undefined)
      integer(input[field], field, field === "maxTokens" ? 1 : 0);
  for (const field of [
    "temperature",
    "topP",
    "presencePenalty",
    "frequencyPenalty",
    "repetitionPenalty",
  ]) {
    const n = input[field];
    if (n !== undefined && (typeof n !== "number" || !Number.isFinite(n)))
      throw new ServerError(400, "invalid_sampling", `${field} must be finite`);
  }
  if (
    (input.temperature !== undefined && Number(input.temperature) < 0) ||
    (input.topP !== undefined &&
      (Number(input.topP) < 0 || Number(input.topP) > 1))
  )
    throw new ServerError(
      400,
      "invalid_sampling",
      "temperature must be non-negative; topP must be from 0 to 1",
    );
  if (
    input.systemPrompt !== undefined &&
    typeof input.systemPrompt !== "string"
  )
    throw new ServerError(400, "invalid_field", "systemPrompt must be text");
  for (const field of [
    "enableVision",
    "enableMtp",
    "prefixCache",
    "includeReasoningHistory",
  ])
    if (input[field] !== undefined && typeof input[field] !== "boolean")
      throw new ServerError(400, "invalid_field", `${field} must be boolean`);
  if (input.tools !== undefined && !Array.isArray(input.tools))
    throw new ServerError(400, "invalid_tools", "tools must be an array");
  if (Array.isArray(input.tools))
    for (const tool of input.tools) {
      const definition = object(tool, ["type", "function"]);
      if (definition.type !== "function")
        throw new ServerError(
          400,
          "invalid_tools",
          "Only function tools are supported",
        );
      const fn = object(definition.function, [
        "name",
        "description",
        "parameters",
        "strict",
      ]);
      string(fn.name, "tool name", 256);
      if (fn.parameters !== undefined) object(fn.parameters);
    }
  if (input.responseFormat !== undefined) object(input.responseFormat);
  if (input.template !== undefined) object(input.template);
  return input as GenerationOptions;
}
