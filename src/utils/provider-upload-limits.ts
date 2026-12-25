import {
  LLM_AUTH_TYPE_SUBSCRIPTION,
  OPENAI_SUBSCRIPTION_VENDOR,
  resolveLlmAuthType,
} from "#/constants/llm-subscription";

/**
 * Maximum attachment size per LLM provider.
 *
 * The ceiling is a property of the provider API that receives the image, so it
 * is expressed per provider rather than as one global number. Provider ids are
 * the LiteLLM-style ids Canvas already uses (`src/utils/map-provider.ts`), so
 * no id mapping is needed.
 *
 * These limits describe **images**. A non-image attachment (a PDF, a video, an
 * archive) is uploaded to the workspace and read from there by the agent, so
 * the provider never receives its bytes and the provider's image limit says
 * nothing about it. Those attachments are bounded by
 * {@link DEFAULT_ATTACHMENT_LIMIT_MB} instead.
 */

/** Megabytes. */
const MB = 1024 * 1024;

/**
 * Window global the static server injects with a deployment's provider limit
 * overrides, as JSON: `{"anthropic": 10}`.
 */
const PROVIDER_LIMITS_WINDOW_KEY = "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__";

/**
 * Deployment-level overrides for the provider image limits, in megabytes.
 *
 * A provider listed here uses the operator's value instead of the documented
 * one, so a deployment whose provider accepts more (or less) than the public
 * limit does not need a rebuilt bundle.
 */
function getProviderLimitOverrides(): Record<string, number> {
  if (typeof window === "undefined") return {};

  const raw = (window as unknown as Record<string, unknown>)[
    PROVIDER_LIMITS_WINDOW_KEY
  ];
  if (typeof raw !== "string" || raw.length === 0) return {};

  try {
    const parsed = JSON.parse(raw) as unknown;
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed))
      return {};

    const overrides: Record<string, number> = {};
    for (const [provider, value] of Object.entries(
      parsed as Record<string, unknown>,
    )) {
      if (typeof value === "number" && Number.isFinite(value) && value > 0) {
        overrides[provider] = value;
      }
    }
    return overrides;
  } catch {
    return {};
  }
}

/**
 * Fallback ceiling for a provider with no documented image limit, and the
 * ceiling for attachments that are not images.
 *
 * It matches the historical Canvas limit, so an unknown provider and a
 * non-image attachment keep today's behaviour instead of silently accepting
 * more than they used to.
 */
export const DEFAULT_ATTACHMENT_LIMIT_MB = 3;

/**
 * Largest WebSocket frame the agent server will emit
 * (`openhands.agent_server.session_protocol.MAX_FRAME_BYTES`). A frame above
 * it drops the connection, and the event is already persisted by then, so
 * every later replay of the conversation drops the connection again.
 */
export const MAX_FRAME_BYTES = 4 * MB;

/** Room a frame needs for the event envelope, the prompt and the JSON keys. */
export const FRAME_RESERVE_BYTES = 64 * 1024;

/**
 * Largest amount of raw image bytes one message may embed.
 *
 * Embedded images are base64-encoded into the chat event, which the agent
 * server forwards to the browser as a WebSocket frame. Base64 inflates the
 * payload by 4/3 and the serialized frame adds the envelope and the prompt on
 * top, so the raw bytes have to fit in
 * `(MAX_FRAME_BYTES - FRAME_RESERVE_BYTES) * 3/4`.
 *
 * Sizing this off the frame rather than picking a round 3 MiB matters: 3 MiB
 * of raw image encodes past 4 MiB once the data-URL prefix is added, which is
 * already beyond the whole frame.
 *
 * The budget is rounded *down* to the nearest 0.1 MB so the number shown to
 * the user (`.toFixed(1)`) is the number enforced. Rounding up — or keeping a
 * longer fraction — would reject a file at the advertised limit.
 *
 * This bound applies to the embed path only. An image uploaded to the
 * workspace travels over HTTP and is bounded by the provider's limit.
 */
const EMBEDDED_IMAGE_BUDGET_BYTES = Math.floor(
  ((MAX_FRAME_BYTES - FRAME_RESERVE_BYTES) * 3) / 4,
);
export const MAX_EMBEDDED_IMAGE_BYTES = Math.floor(
  (Math.floor((EMBEDDED_IMAGE_BUDGET_BYTES / MB) * 10) / 10) * MB,
);

/**
 * Documented per-provider image ceilings, in **base64-encoded** megabytes.
 *
 * Every provider publishes this number for the encoded payload it receives,
 * while every check in this codebase compares `File.size` — the raw file. This
 * table therefore stores the vendor's number verbatim and converts it with
 * {@link rawBytesForEncodedMb}; putting a vendor's encoded number directly into
 * a raw-bytes comparison accepts files a third larger than the provider takes.
 *
 * - anthropic 5 — docs.claude.com vision: "5 MB (base64-encoded) on Amazon
 *   Bedrock"; the Claude API allows 10 MB, the 5 MB one is the floor across
 *   the surfaces Canvas can be pointed at.
 * - gemini 20 — ai.google.dev image-understanding: "Inline image data limits
 *   your total request size (text prompts, system instructions, and inline
 *   bytes) to 20MB" — request-wide, so a prompt reserve is subtracted.
 * - azure 20 — Azure OpenAI "gpt-with-vision": "maximum size for input images
 *   is restricted to 20 MB".
 * - vertex_ai 7 — Vertex AI image-understanding: "7 MiB inline".
 *
 * OpenAI publishes no per-image cap (only "512 MB total payload per request"
 * and "1,500 images per request"), so it is deliberately absent: the fallback
 * is stricter than the provider, and the settings note says the limit is a
 * fallback rather than passing a guess off as the provider's number.
 */
const PROVIDER_ENCODED_IMAGE_LIMIT_MB: Record<string, number> = {
  anthropic: 5,
  gemini: 20,
  azure: 20,
  vertex_ai: 7,
};

/**
 * Room a provider that budgets the whole request (prompt + image) needs left
 * over for the text. Gemini is the only such provider in the table.
 */
const REQUEST_PROMPT_RESERVE_MB = 1;

/** Providers whose published ceiling covers the whole request, not one image. */
const REQUEST_SCOPED_PROVIDERS = new Set(["gemini"]);

/**
 * Data-URL prefix a converted image carries in front of its base64 body.
 * `convertImageToBase64` calls `FileReader.readAsDataURL`, which emits
 * `data:<mime>;base64,` (22 bytes for `image/png`).
 */
const DATA_URL_PREFIX_BYTES = "data:image/png;base64,".length;

/**
 * Convert a vendor's base64-encoded ceiling into the raw byte count that may be
 * accepted, on a 0.1MB grid so the number shown to the user is the number
 * enforced.
 *
 * Base64 maps 3 raw bytes onto 4 characters, so `encoded = 4/3 * raw`. The raw
 * budget is derived from that, then floored to a tenth of a megabyte and
 * re-checked against the encoded budget: an image exactly at the displayed
 * limit must still encode within what the provider accepts.
 */
function rawBytesForEncodedMb(provider: string, encodedMb: number): number {
  const budgetMb = REQUEST_SCOPED_PROVIDERS.has(provider)
    ? encodedMb - REQUEST_PROMPT_RESERVE_MB
    : encodedMb;
  const encodedBudget = budgetMb * MB - DATA_URL_PREFIX_BYTES;

  let tenths = Math.floor(((encodedBudget * 3) / 4 / MB) * 10);
  while (tenths > 0 && encodedBytesFor((tenths / 10) * MB) > encodedBudget) {
    tenths -= 1;
  }
  return (tenths / 10) * MB;
}

/** Bytes a raw length becomes behind a data URL once base64-encoded. */
function encodedBytesFor(rawBytes: number): number {
  return DATA_URL_PREFIX_BYTES + Math.ceil(rawBytes / 3) * 4;
}

/**
 * The image limit for a provider, in bytes of the **raw** file.
 *
 * The vendor table holds encoded ceilings; this returns the raw size that stays
 * within one, so the comparison against `File.size` is meaningful. A provider
 * with no documented limit falls back to {@link DEFAULT_ATTACHMENT_LIMIT_MB},
 * so an incomplete table can only make the limit stricter than the provider
 * allows, never more permissive.
 */
export function getProviderImageLimitBytes(provider?: string | null): number {
  if (provider) {
    const override = getProviderLimitOverrides()[provider];
    if (override !== undefined) return override * MB;
  }

  const encodedMb =
    provider && PROVIDER_ENCODED_IMAGE_LIMIT_MB[provider] !== undefined
      ? PROVIDER_ENCODED_IMAGE_LIMIT_MB[provider]
      : null;

  return encodedMb === null
    ? DEFAULT_ATTACHMENT_LIMIT_MB * MB
    : rawBytesForEncodedMb(provider as string, encodedMb);
}

/**
 * The image limit for a provider, in megabytes of the raw file.
 *
 * The underlying byte count sits on a 0.1MB grid, so this value prints as
 * `{{limitMb}}MB` without a rounding step that would show more than is enforced.
 */
export function getProviderImageLimitMb(provider?: string | null): number {
  return getProviderImageLimitBytes(provider) / MB;
}

/**
 * Whether a provider has a documented image limit.
 *
 * Used by the settings UI to distinguish a known ceiling from the fallback.
 */
export function hasProviderImageLimit(provider?: string | null): boolean {
  if (!provider) return false;
  if (getProviderLimitOverrides()[provider] !== undefined) return true;
  return PROVIDER_ENCODED_IMAGE_LIMIT_MB[provider] !== undefined;
}

/**
 * Every provider with a documented image limit, with its enforced raw limit in
 * megabytes.
 */
export function listProviderImageLimits(): {
  provider: string;
  limitMb: number;
}[] {
  return Object.keys(PROVIDER_ENCODED_IMAGE_LIMIT_MB).map((provider) => ({
    provider,
    limitMb: getProviderImageLimitMb(provider),
  }));
}

/**
 * Whether a file is an image, which decides which limit applies to it.
 *
 * The composer accepts every file type, so this is the boundary between the
 * provider's image limit and the generic attachment limit.
 */
export function isImageAttachment(file: File): boolean {
  return file.type.startsWith("image/");
}

/**
 * The ceiling for the images embedded in one message.
 *
 * Base64 inflates the payload by ~4/3, and the agent server drops any
 * WebSocket frame above `MAX_FRAME_BYTES` (4 MiB). The raw bytes of the
 * embedded images therefore have to fit in {@link MAX_EMBEDDED_IMAGE_BYTES}
 * *in total*, not just one file at a time: two 2.5MB images each pass the
 * per-file check but leave as a single ~6.7MB request.
 */
export function getEmbeddedImagePayloadLimitBytes(limits: {
  imageLimitBytes: number;
}): number {
  return Math.min(limits.imageLimitBytes, MAX_EMBEDDED_IMAGE_BYTES);
}

/**
 * Resolve the provider for a model id, for the callers that only have the id.
 *
 * A prefixed id (`anthropic/claude-sonnet-4-5`) names its provider. A bare id
 * does not, so the provider cannot be recovered from the id alone — the caller
 * that knows the selection must pass it in. This helper therefore returns null
 * for a bare id instead of guessing.
 */
export function providerForModelId(model: string | null): string | null {
  if (!model) return null;
  const separator = model.indexOf("/");
  if (separator <= 0) return null;
  return model.slice(0, separator);
}

/** The bits of a persisted LLM configuration that name its provider. */
export interface LlmProviderSelection {
  model?: string | null;
  authType?: unknown;
  subscriptionVendor?: unknown;
}

/**
 * Resolve the provider for a persisted LLM configuration.
 *
 * A prefixed model id is authoritative. When the id is bare — subscription
 * profiles and the advanced-view custom model input store the id verbatim,
 * without a provider prefix — the auth type still names the provider: a
 * subscription runs against its vendor (OpenAI today), so the bare id is not
 * ambiguous. Only an api-key profile with a bare custom model genuinely lacks
 * a provider, and it returns null so the caller falls back instead of guessing.
 */
export function providerForLlmSelection(
  selection: LlmProviderSelection | null | undefined,
): string | null {
  const fromModel = providerForModelId(selection?.model ?? null);
  if (fromModel) return fromModel;

  if (resolveLlmAuthType(selection?.authType) === LLM_AUTH_TYPE_SUBSCRIPTION) {
    const vendor = selection?.subscriptionVendor;
    return typeof vendor === "string" && vendor.length > 0
      ? vendor
      : OPENAI_SUBSCRIPTION_VENDOR;
  }

  return null;
}
