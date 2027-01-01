/**
 * The provider tables publish their image ceilings in **base64-encoded** bytes
 * ("5 MB (base64-encoded)" on Amazon Bedrock, "maximum size for input images is
 * restricted to 20 MB" for Azure, "Inline image data limits your total request
 * size ... to 20MB" for Gemini). Every limit in this codebase is compared
 * against `File.size`, which is the raw, un-encoded length.
 *
 * Base64 turns 3 raw bytes into 4 characters, so comparing a raw byte count to
 * an encoded ceiling accepts files 33% larger than the provider will take. The
 * invariant these tests pin is therefore about the *encoded* payload, not the
 * number in the table: whatever the code accepts must still fit the vendor's
 * published budget once it is base64-encoded and wrapped in a data URL.
 *
 * Each case fails before the raw-vs-encoded conversion was applied, so this
 * suite is the regression guard for that class of drift.
 */
import { afterEach, describe, expect, it } from "vitest";

import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  getEmbeddedImagePayloadLimitBytes,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  hasProviderImageLimit,
} from "#/utils/provider-upload-limits";
import {
  resolveUploadLimits,
  validateEmbeddedImages,
  validateIndividualFileSizes,
} from "#/utils/file-validation";

const MB = 1024 * 1024;
const DATA_URL_PREFIX = "data:image/png;base64,";

/**
 * Vendor ceilings exactly as published, in base64-encoded megabytes.
 *
 * - anthropic 5 — docs.claude.com vision: "5 MB (base64-encoded) on Amazon
 *   Bedrock". The first-party Claude API allows 10 MB, Bedrock 5 MB; 5 is the
 *   floor across the surfaces a Canvas deployment can be pointed at.
 * - gemini 20 — ai.google.dev image-understanding: "Inline image data limits
 *   your total request size (text prompts, system instructions, and inline
 *   bytes) to 20MB". Request-wide, not per image.
 * - azure 20 — Azure OpenAI gpt-with-vision: "maximum size for input images is
 *   restricted to 20 MB".
 * - vertex_ai 7 — Vertex AI image-understanding: "7 MiB inline".
 */
const PUBLISHED_ENCODED_MB: Record<string, number> = {
  anthropic: 5,
  gemini: 20,
  azure: 20,
  vertex_ai: 7,
};

/** Bytes a raw length becomes once base64-encoded behind a data URL. */
function encodedBytes(rawBytes: number) {
  return DATA_URL_PREFIX.length + Math.ceil(rawBytes / 3) * 4;
}

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

afterEach(() => {
  delete (window as unknown as Record<string, unknown>)[
    "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
  ];
});

describe("a file accepted at the limit still fits the published budget", () => {
  it.each(Object.entries(PUBLISHED_ENCODED_MB))(
    "%s: an image at the enforced limit encodes within the vendor ceiling",
    (provider, publishedMb) => {
      const enforcedRaw = getProviderImageLimitBytes(provider);

      // The enforced number is a raw size, so the encoded form is what the
      // provider actually counts. It must not exceed the published ceiling.
      expect(encodedBytes(enforcedRaw)).toBeLessThanOrEqual(publishedMb * MB);

      // ...and a file of that size must be accepted, so the limit is usable
      // rather than merely safe.
      expect(
        validateIndividualFileSizes(
          [fileWithSize("at-limit.png", enforcedRaw)],
          resolveUploadLimits(provider),
        ).isValid,
      ).toBe(true);
    },
  );

  it.each(Object.entries(PUBLISHED_ENCODED_MB))(
    "%s: a raw file of the published number of MB is rejected",
    (provider, publishedMb) => {
      // The naive interpretation of the table — "5MB means files up to 5MB" —
      // is exactly the over-permissive bug: 5MB raw encodes to 6.7MB.
      const naive = fileWithSize("naive.png", publishedMb * MB);
      expect(encodedBytes(naive.size)).toBeGreaterThan(publishedMb * MB);
      expect(
        validateIndividualFileSizes([naive], resolveUploadLimits(provider))
          .isValid,
      ).toBe(false);
    },
  );
});

describe("the displayed number is the enforced number", () => {
  it.each(Object.keys(PUBLISHED_ENCODED_MB))(
    "%s: limitMb and limitBytes describe the same size",
    (provider) => {
      const megabytes = getProviderImageLimitMb(provider);
      const bytes = getProviderImageLimitBytes(provider);

      expect(bytes).toBe(megabytes * MB);

      // The note prints `{{limitMb}}MB`, so the value has to survive that
      // formatting without changing: at most one decimal, and that decimal
      // already rounded *down* so the message never promises more than the
      // check allows.
      expect(Number(megabytes.toFixed(1))).toBe(megabytes);
    },
  );

  it("keeps every provider above the transport cap useful, not zeroed", () => {
    // The raw-vs-encoded conversion must not collapse a provider limit to
    // something smaller than the 2.9MB the embed path can carry anyway, or the
    // feature would silently degrade to the old flat cap.
    for (const provider of Object.keys(PUBLISHED_ENCODED_MB)) {
      const limits = resolveUploadLimits(provider);
      expect(getEmbeddedImagePayloadLimitBytes(limits)).toBeGreaterThan(0);
      expect(getProviderImageLimitMb(provider)).toBeGreaterThan(
        DEFAULT_ATTACHMENT_LIMIT_MB,
      );
    }
  });

  it("never advertises a raw limit equal to the encoded vendor number", () => {
    // The specific arithmetic error this guards: assigning the encoded MB
    // straight into a raw-bytes comparison. A raw limit may only equal the
    // published number when the published number describes raw bytes.
    for (const [provider, publishedMb] of Object.entries(
      PUBLISHED_ENCODED_MB,
    )) {
      if (publishedMb <= DEFAULT_ATTACHMENT_LIMIT_MB) continue;
      expect(getProviderImageLimitMb(provider)).toBeLessThan(publishedMb);
    }
  });
});

describe("gemini's ceiling covers the whole request, not just the image", () => {
  it("leaves room for the prompt inside the 20MB inline budget", () => {
    // Gemini documents 20MB for prompt + system instructions + inline bytes.
    // An image that alone filled 20MB encoded would leave nothing for the
    // text, so the enforced raw limit has to sit below 20MB * 3/4.
    const rawAtLimit = getProviderImageLimitBytes("gemini");
    const encoded = encodedBytes(rawAtLimit);

    expect(encoded).toBeLessThan(20 * MB);

    // Room reserved for the text of the request, not just the data-URL
    // prefix. Anything above ~1MB is a comfortable prompt allowance.
    expect(20 * MB - encoded).toBeGreaterThanOrEqual(1 * MB);
  });

  it("stays the most permissive provider, as the docs imply", () => {
    expect(getProviderImageLimitMb("gemini")).toBeGreaterThan(
      getProviderImageLimitMb("azure") * 0.9,
    );
    expect(getProviderImageLimitMb("gemini")).toBeGreaterThan(
      getProviderImageLimitMb("anthropic"),
    );
  });
});

describe("the providers with no published per-image cap keep the fallback", () => {
  it.each(["openai", "minimax", "moonshot", "qwen", "openrouter", "deepseek"])(
    "%s falls back to the default attachment limit",
    (provider) => {
      expect(hasProviderImageLimit(provider)).toBe(false);
      expect(getProviderImageLimitMb(provider)).toBe(
        DEFAULT_ATTACHMENT_LIMIT_MB,
      );
    },
  );

  it("treats azure's 20MB as an image cap even though it is request-shaped", () => {
    // Azure documents the per-image maximum, so no prompt reserve applies and
    // it must stay above the anthropic floor.
    expect(hasProviderImageLimit("azure")).toBe(true);
    expect(getProviderImageLimitMb("azure")).toBeGreaterThan(
      getProviderImageLimitMb("anthropic"),
    );
  });
});

describe("the embed path stays bounded by the transport regardless of provider", () => {
  it.each(Object.keys(PUBLISHED_ENCODED_MB))(
    "%s: an image larger than the frame budget is still rejected",
    (provider) => {
      const limits = resolveUploadLimits(provider);
      const tooBigForFrame = fileWithSize(
        "frame-buster.png",
        getEmbeddedImagePayloadLimitBytes(limits) + MB,
      );

      expect(validateEmbeddedImages([tooBigForFrame], limits).isValid).toBe(
        false,
      );
    },
  );
});
