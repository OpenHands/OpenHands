import { afterEach, describe, expect, it, vi } from "vitest";

import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  MAX_EMBEDDED_IMAGE_BYTES,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  hasProviderImageLimit,
  isImageAttachment,
  providerForModelId,
} from "#/utils/provider-upload-limits";
import {
  resolveUploadLimits,
  validateEmbeddedImages,
  validateFiles,
  validateIndividualFileSizes,
} from "#/utils/file-validation";

const MB = 1024 * 1024;
/** The raw limit anthropic resolves to (its 5MB encoded budget, inverted). */
const ENFORCED_ANTHROPIC_MB = getProviderImageLimitMb("anthropic");
const ENFORCED_ANTHROPIC_BYTES = getProviderImageLimitBytes("anthropic");
// Mirrors openhands.agent_server.session_protocol.MAX_FRAME_BYTES.
const MAX_FRAME_BYTES = 4 * MB;
const DATA_URL_PREFIX_BYTES = "data:image/png;base64,".length;

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

/** Bytes a single embedded image contributes to the chat payload. */
function encodedImageBytes(rawBytes: number) {
  return DATA_URL_PREFIX_BYTES + Math.ceil(rawBytes / 3) * 4;
}

function setOverrides(value: unknown) {
  (window as unknown as Record<string, unknown>)[
    "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
  ] = value;
}

afterEach(() => {
  delete (window as unknown as Record<string, unknown>)[
    "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
  ];
  vi.restoreAllMocks();
});

describe("audit: embedded payload vs the 4 MiB WebSocket frame", () => {
  it("leaves headroom in the frame for one image at the cap", () => {
    // The cap is raw bytes and base64 inflates by 4/3, so a flat 3 MiB cap
    // would encode to exactly the whole frame with nothing left for the
    // data-URL prefix or the prompt. The cap has to sit below that.
    expect(encodedImageBytes(MAX_EMBEDDED_IMAGE_BYTES)).toBeLessThan(
      MAX_FRAME_BYTES,
    );
    expect(encodedImageBytes(3 * MB)).toBeGreaterThanOrEqual(MAX_FRAME_BYTES);
  });

  it("has room for the JSON envelope that carries the image", () => {
    // Every frame is a serialized event: id, seq, role, text, timestamp and
    // the surrounding JSON syntax all share the 4 MiB budget with the image.
    const envelopeBudgetBytes = 4 * 1024;
    const usable =
      MAX_FRAME_BYTES - encodedImageBytes(MAX_EMBEDDED_IMAGE_BYTES);
    expect(usable).toBeGreaterThanOrEqual(envelopeBudgetBytes);
  });

  it("rejects an image the send path would turn into an oversized frame", () => {
    // 3MB is the old flat cap: its base64 payload already exceeds one frame
    // once the data-URL prefix is added, and the raw cap has to reject what
    // the frame cannot carry.
    const limits = resolveUploadLimits("anthropic");
    const oversized = fileWithSize("shot.png", 3 * MB);
    expect(encodedImageBytes(oversized.size)).toBeGreaterThan(MAX_FRAME_BYTES);
    expect(validateEmbeddedImages([oversized], limits).isValid).toBe(false);
  });
});

describe("audit: combined embedded payload on the composer path", () => {
  it("rejects a selection that overflows one frame", () => {
    // Each image passes on its own, so only an aggregate check can catch it.
    const limits = resolveUploadLimits("anthropic");
    const images = [
      fileWithSize("first.png", Math.floor(2.5 * MB)),
      fileWithSize("second.png", Math.floor(2.5 * MB)),
    ];

    for (const image of images) {
      expect(validateEmbeddedImages([image], limits).isValid).toBe(true);
    }

    const totalEncoded = images.reduce(
      (sum, image) => sum + encodedImageBytes(image.size),
      0,
    );
    expect(totalEncoded).toBeGreaterThan(MAX_FRAME_BYTES);
    expect(validateEmbeddedImages(images, limits).isValid).toBe(false);
  });

  it("accepts a selection that fits together", () => {
    const limits = resolveUploadLimits("anthropic");
    const images = [
      fileWithSize("first.png", Math.floor(1.2 * MB)),
      fileWithSize("second.png", Math.floor(1.2 * MB)),
    ];
    expect(validateEmbeddedImages(images, limits)).toEqual({ isValid: true });
  });

  it("keeps the frame bound independent of the provider's larger limit", () => {
    // A provider that accepts a 20MB image still cannot carry one in a frame.
    for (const provider of ["gemini", "azure", "anthropic", "openai"]) {
      const limits = resolveUploadLimits(provider);
      expect(
        validateEmbeddedImages([fileWithSize("big.png", 5 * MB)], limits)
          .isValid,
      ).toBe(false);
    }
  });
});

describe("audit: provider table against published limits", () => {
  // Sources (fetched 2026-12-08):
  //  - Anthropic vision docs: 10 MB per image base64 on the Claude API,
  //    5 MB on Amazon Bedrock.
  //  - Azure OpenAI vision docs: maximum input image size 20 MB.
  //  - Gemini API image docs: inline data limits the TOTAL request (prompt +
  //    instructions + bytes) to 20 MB.
  //  - Vertex AI docs: 7 MB per file inline, 30 MB from Cloud Storage.
  //  - OpenAI vision docs: 512 MB request payload, 1500 images, 30000
  //    patches-per-image; no per-image megabyte cap is published.
  const documented: Record<string, { mb: number; note: string }> = {
    anthropic: { mb: 10, note: "10MB base64 on the API (5MB on Bedrock)" },
    azure: { mb: 20, note: "20MB maximum input image size" },
    gemini: { mb: 20, note: "20MB total inline request, not per image" },
    vertex_ai: { mb: 7, note: "7MB inline, 30MB from Cloud Storage" },
    openai: { mb: 512, note: "512MB request payload; no per-image MB cap" },
  };

  it("never advertises a limit above what the provider documents", () => {
    const tooPermissive = Object.entries(documented)
      .filter(([provider, { mb }]) => getProviderImageLimitMb(provider) > mb)
      .map(
        ([provider]) =>
          `${provider}=${getProviderImageLimitMb(provider)}MB > ${documented[provider].mb}MB`,
      );

    expect(tooPermissive).toEqual([]);
  });
});

describe("audit: deployment overrides", () => {
  it("applies a numeric override to a known provider", () => {
    setOverrides(JSON.stringify({ anthropic: 10 }));
    expect(getProviderImageLimitMb("anthropic")).toBe(10);
  });

  it("applies an override to a provider with no published limit", () => {
    setOverrides(JSON.stringify({ bedrock: 5 }));
    expect(getProviderImageLimitMb("bedrock")).toBe(5);
    expect(hasProviderImageLimit("bedrock")).toBe(true);
  });

  it("ignores malformed values without throwing", () => {
    const cases: unknown[] = [
      "{not json",
      "[]",
      '["anthropic"]',
      '"anthropic"',
      JSON.stringify({ anthropic: "10" }),
      JSON.stringify({ anthropic: -5 }),
      JSON.stringify({ anthropic: 0 }),
      JSON.stringify({ anthropic: null }),
      42,
      null,
    ];

    for (const value of cases) {
      setOverrides(value);
      expect(getProviderImageLimitMb("anthropic")).toBe(ENFORCED_ANTHROPIC_MB);
    }
  });

  it("lets an override raise the ceiling above the documented limit", () => {
    // Documented behaviour: an operator whose account allows more may raise
    // it. Nothing clamps the override, so the number the settings note shows
    // is whatever the operator typed.
    setOverrides(JSON.stringify({ azure: 500 }));
    expect(getProviderImageLimitMb("azure")).toBe(500);
  });
});

describe("audit: model id to provider", () => {
  it("splits on the first separator only", () => {
    expect(providerForModelId("openrouter/anthropic/claude-3")).toBe(
      "openrouter",
    );
    expect(providerForModelId("anthropic/")).toBe("anthropic");
    expect(providerForModelId("/gpt-4o")).toBeNull();
    expect(providerForModelId("gpt-4o")).toBeNull();
    expect(providerForModelId("   ")).toBeNull();
  });

  it("falls back to the default limit for an aggregator provider", () => {
    const limits = resolveUploadLimits(
      providerForModelId("openrouter/anthropic/claude-3"),
    );
    expect(limits.imageLimitMb).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);
  });
});

describe("audit: boundaries and file types", () => {
  it("accepts a file exactly at the limit and rejects one byte more", () => {
    const limits = resolveUploadLimits("anthropic");
    expect(
      validateIndividualFileSizes(
        [fileWithSize("a.png", ENFORCED_ANTHROPIC_BYTES)],
        limits,
      ).isValid,
    ).toBe(true);
    expect(
      validateIndividualFileSizes(
        [fileWithSize("a.png", ENFORCED_ANTHROPIC_BYTES + 1)],
        limits,
      ).isValid,
    ).toBe(false);
  });

  it("treats a file with no mime type as a non-image", () => {
    expect(isImageAttachment(fileWithSize("shot.png", 1, ""))).toBe(false);
    const limits = resolveUploadLimits("openai");
    expect(
      validateFiles([fileWithSize("shot.png", 4 * MB, "")], [], limits).isValid,
    ).toBe(false);
  });

  it("treats SVG as an image, which the provider cannot render", () => {
    // `image/svg+xml` starts with `image/`, so it is held to the provider's
    // image limit rather than the generic attachment limit.
    expect(isImageAttachment(fileWithSize("d.svg", 1, "image/svg+xml"))).toBe(
      true,
    );
  });

  it("reports one message per distinct limit", () => {
    const limits = resolveUploadLimits("anthropic");
    const result = validateIndividualFileSizes(
      [
        fileWithSize("big.png", 6 * MB),
        fileWithSize("big.pdf", 4 * MB, "application/pdf"),
      ],
      limits,
    );

    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain(`${ENFORCED_ANTHROPIC_MB}MB`);
    expect(result.errorMessage).toContain("3MB");
    expect(result.errorMessage).toContain("big.png");
    expect(result.errorMessage).toContain("big.pdf");
  });
});
