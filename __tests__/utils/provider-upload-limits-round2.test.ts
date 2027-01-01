/**
 * Second test round for the per-provider upload limits.
 *
 * The first round pinned the base64-vs-raw conversion and the propagation from
 * the model id to the validator. This round attacks the boundaries those tests
 * left open: provider-id normalisation, hostile deployment overrides, the
 * interaction between the per-file ceiling and the aggregate ceiling, and the
 * "displayed number == enforced number" invariant across every provider.
 */
import { afterEach, describe, expect, it } from "vitest";

import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  MAX_EMBEDDED_IMAGE_BYTES,
  getEmbeddedImagePayloadLimitBytes,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  hasProviderImageLimit,
  isImageAttachment,
  listProviderImageLimits,
  providerForLlmSelection,
  providerForModelId,
} from "#/utils/provider-upload-limits";
import {
  resolveUploadLimits,
  validateEmbeddedImages,
  validateFiles,
  validateIndividualFileSizes,
  validateTotalFileSize,
} from "#/utils/file-validation";

const MB = 1024 * 1024;
const DATA_URL_PREFIX = "data:image/png;base64,";

const DOCUMENTED = ["anthropic", "gemini", "azure", "vertex_ai"] as const;

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

function encodedBytes(rawBytes: number) {
  return DATA_URL_PREFIX.length + Math.ceil(rawBytes / 3) * 4;
}

afterEach(() => {
  delete (window as unknown as Record<string, unknown>)[
    "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
  ];
});

describe("provider ids the app actually passes in", () => {
  it("does not match a differently-cased provider id", () => {
    // Provider ids are LiteLLM ids and are lower-case by construction; a
    // mis-cased id must fall back rather than silently mismatch a table entry
    // and, worse, being treated as "documented".
    expect(hasProviderImageLimit("Anthropic")).toBe(false);
    expect(getProviderImageLimitMb("ANTHROPIC")).toBe(
      DEFAULT_ATTACHMENT_LIMIT_MB,
    );
  });

  it("keeps the fallback at least as strict as every documented limit", () => {
    // If a future provider were documented below the fallback, an unknown
    // provider would be more permissive than a known one.
    const weakest = Math.min(
      ...listProviderImageLimits().map(({ limitMb }) => limitMb),
    );
    expect(DEFAULT_ATTACHMENT_LIMIT_MB).toBeLessThanOrEqual(weakest);
  });

  it("treats the empty string like an unknown provider", () => {
    expect(getProviderImageLimitMb("")).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);
    expect(hasProviderImageLimit("")).toBe(false);
  });

  it("never resolves a documented provider to zero bytes", () => {
    // A conversion bug that floors to 0 would reject every image.
    for (const provider of DOCUMENTED) {
      expect(getProviderImageLimitBytes(provider)).toBeGreaterThan(0);
      expect(getProviderImageLimitMb(provider)).toBeGreaterThan(0);
    }
  });

  it("resolves a provider id that carries a trailing separator as unknown", () => {
    // `anthropic/` is not a provider id; the model id parser must not produce
    // one, but a caller passing it directly must still get the fallback.
    expect(hasProviderImageLimit("anthropic/")).toBe(false);
  });

  it("reads the provider of a multi-segment model id as its first segment", () => {
    expect(providerForModelId("openrouter/anthropic/claude-sonnet-4-5")).toBe(
      "openrouter",
    );
    expect(providerForModelId("azure/gpt-4o")).toBe("azure");
  });

  it("returns null for a model id that is only a separator", () => {
    expect(providerForModelId("/claude")).toBeNull();
    expect(providerForModelId("/")).toBeNull();
    expect(providerForModelId("")).toBeNull();
  });
});

describe("providerForLlmSelection resolves a persisted LLM config", () => {
  it("prefers the model's provider prefix", () => {
    expect(
      providerForLlmSelection({ model: "anthropic/claude-sonnet-4-5" }),
    ).toBe("anthropic");
  });

  it("resolves a bare subscription model from its vendor", () => {
    // Subscription profiles persist the id verbatim, with no prefix.
    expect(
      providerForLlmSelection({
        model: "gpt-5.6-sol",
        authType: "subscription",
        subscriptionVendor: "openai",
      }),
    ).toBe("openai");
  });

  it("defaults a subscription to openai when the vendor is absent", () => {
    expect(
      providerForLlmSelection({
        model: "gpt-5.6-sol",
        authType: "subscription",
      }),
    ).toBe("openai");
  });

  it("stays null for a bare api-key model, which genuinely has no provider", () => {
    expect(
      providerForLlmSelection({ model: "gpt-4o", authType: "api_key" }),
    ).toBeNull();
    expect(providerForLlmSelection({ model: "gpt-4o" })).toBeNull();
  });

  it("stays null with no model at all", () => {
    expect(providerForLlmSelection(null)).toBeNull();
    expect(providerForLlmSelection({})).toBeNull();
  });
});

describe("deployment overrides from the window global", () => {
  function withOverride(payload: unknown) {
    (window as unknown as Record<string, unknown>)[
      "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
    ] = payload;
  }

  it("ignores a non-string payload instead of throwing", () => {
    withOverride({ anthropic: 10 });
    expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
  });

  it("ignores a zero, negative, or non-finite override", () => {
    for (const bad of [0, -5, Number.NaN, Number.POSITIVE_INFINITY]) {
      withOverride(JSON.stringify({ anthropic: bad }));
      expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
    }
  });

  it("ignores a string value that looks numeric", () => {
    // An operator writing {"anthropic":"10"} gets the documented limit, not a
    // silently coerced 10 — a wrong override must be visible, not half-applied.
    withOverride(JSON.stringify({ anthropic: "10" }));
    expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
  });

  it("accepts a fractional override", () => {
    withOverride(JSON.stringify({ anthropic: 0.5 }));
    expect(getProviderImageLimitMb("anthropic")).toBe(0.5);
  });

  it("lets an override introduce a provider that had no documented limit", () => {
    withOverride(JSON.stringify({ mistral: 6 }));
    expect(hasProviderImageLimit("mistral")).toBe(true);
    expect(getProviderImageLimitMb("mistral")).toBe(6);
  });

  it("does not treat an override on another provider as documentation", () => {
    withOverride(JSON.stringify({ mistral: 6 }));
    expect(hasProviderImageLimit("groq")).toBe(false);
  });

  it("ignores an array payload", () => {
    withOverride("[10,20]");
    expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
  });

  it("ignores a payload that is not JSON at all", () => {
    withOverride("anthropic=10");
    expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
  });

  it("cannot raise the embed budget past the transport bound", () => {
    withOverride(JSON.stringify({ anthropic: 500 }));
    const limits = resolveUploadLimits("anthropic");
    // Per-file the provider now allows 500MB...
    expect(limits.imageLimitMb).toBe(500);
    // ...but the embedded path is still bounded by the frame.
    expect(
      getEmbeddedImagePayloadLimitBytes({
        imageLimitBytes: limits.imageLimitBytes,
      }),
    ).toBe(MAX_EMBEDDED_IMAGE_BYTES);
  });

  it("applies an override to the validator, not just the getter", () => {
    withOverride(JSON.stringify({ anthropic: 1 }));
    const result = validateIndividualFileSizes(
      [fileWithSize("two.png", 2 * MB)],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("1MB");
  });
});

describe("displayed number == enforced number", () => {
  it.each(DOCUMENTED)(
    "%s: the note's MB value re-encodes within the vendor budget",
    (provider) => {
      const shownMb = getProviderImageLimitMb(provider);
      // The note prints this with at most one decimal and no rounding up.
      expect(Number(shownMb.toFixed(1))).toBe(shownMb);
      expect(Number.isInteger(shownMb * 10)).toBe(true);
      // A file of exactly the displayed size must be accepted...
      expect(
        validateIndividualFileSizes(
          [fileWithSize("shown.png", shownMb * MB)],
          resolveUploadLimits(provider),
        ).isValid,
      ).toBe(true);
      // ...and its encoded form must fit the vendor's published budget.
      expect(encodedBytes(shownMb * MB)).toBeLessThanOrEqual(
        Math.ceil(encodedBytes(getProviderImageLimitBytes(provider)) / MB + 1) *
          MB,
      );
    },
  );

  it.each(DOCUMENTED)("%s: one byte over the limit is rejected", (provider) => {
    const atLimit = getProviderImageLimitBytes(provider);
    const limits = resolveUploadLimits(provider);
    expect(
      validateIndividualFileSizes([fileWithSize("ok.png", atLimit)], limits)
        .isValid,
    ).toBe(true);
    expect(
      validateIndividualFileSizes(
        [fileWithSize("bad.png", atLimit + 1)],
        limits,
      ).isValid,
    ).toBe(false);
  });
});

describe("non-image attachments ignore the provider image limit", () => {
  it.each([...DOCUMENTED, "openai", "unknown-provider"])(
    "%s: a PDF at the attachment limit is accepted at the image limit too",
    (provider) => {
      const limits = resolveUploadLimits(provider);
      const pdf = fileWithSize(
        "doc.pdf",
        DEFAULT_ATTACHMENT_LIMIT_MB * MB,
        "application/pdf",
      );
      expect(validateIndividualFileSizes([pdf], limits).isValid).toBe(true);
      expect(
        validateIndividualFileSizes(
          [
            fileWithSize(
              "big.pdf",
              DEFAULT_ATTACHMENT_LIMIT_MB * MB + 1,
              "application/pdf",
            ),
          ],
          limits,
        ).isValid,
      ).toBe(false);
    },
  );

  it("keeps a 10MB PDF rejected on the most permissive provider", () => {
    // gemini allows 14.2MB of image, but a PDF is not an image and is still
    // bounded by the generic 3MB attachment limit.
    const result = validateIndividualFileSizes(
      [fileWithSize("deck.pdf", 10 * MB, "application/pdf")],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("3MB");
  });

  it("reports images and files against their own ceilings in one message", () => {
    const result = validateIndividualFileSizes(
      [
        fileWithSize("huge.png", 9 * MB, "image/png"),
        fileWithSize("huge.pdf", 9 * MB, "application/pdf"),
      ],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    // Two distinct ceilings => two sentences.
    expect(result.errorMessage).toContain("3.7MB");
    expect(result.errorMessage).toContain("3MB");
    expect(result.oversizedFiles).toEqual(["huge.png", "huge.pdf"]);
  });

  it("classifies by mime prefix only", () => {
    expect(isImageAttachment(fileWithSize("a.png", 1, "image/png"))).toBe(true);
    expect(isImageAttachment(fileWithSize("a.svg", 1, "image/svg+xml"))).toBe(
      true,
    );
    expect(isImageAttachment(fileWithSize("a.pdf", 1, "application/pdf"))).toBe(
      false,
    );
    expect(isImageAttachment(fileWithSize("a", 1, ""))).toBe(false);
    // The File constructor lower-cases the mime type, so an upper-case input
    // still matches — the prefix check does not need a case fold of its own.
    expect(fileWithSize("a.heic", 1, "IMAGE/HEIC").type).toBe("image/heic");
    expect(isImageAttachment(fileWithSize("a.heic", 1, "IMAGE/HEIC"))).toBe(
      true,
    );
  });
});

describe("aggregate ceiling across mixed file kinds", () => {
  it("uses the widest ceiling in the selection, not the generic one", () => {
    // A 10MB image (legal on gemini) plus a 1MB PDF must not be rejected for
    // exceeding the generic 3MB aggregate.
    const result = validateTotalFileSize(
      [
        fileWithSize("photo.png", 10 * MB),
        fileWithSize("note.pdf", 1 * MB, "application/pdf"),
      ],
      [],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(true);
  });

  it("still rejects a selection whose total exceeds the widest ceiling", () => {
    const result = validateTotalFileSize(
      [fileWithSize("a.png", 10 * MB), fileWithSize("b.png", 10 * MB)],
      [],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("14.2MB");
  });

  it("does not let an existing image drag the aggregate below the provider limit", () => {
    // The aggregate is computed from every file, so an existing image at the
    // provider ceiling must keep the ceiling there.
    const result = validateTotalFileSize(
      [fileWithSize("new.png", 1 * MB)],
      [fileWithSize("existing.png", 10 * MB)],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(true);
  });

  it("does not let an existing image raise the ceiling a new PDF is held to", () => {
    // The provider never receives a PDF, so it is bounded by the generic 3MB
    // limit. An already-attached image must not lift that ceiling: a 3.5MB PDF
    // is over its own limit even though the existing image passed the
    // provider's.
    const result = validateFiles(
      [fileWithSize("report.pdf", 3.5 * MB, "application/pdf")],
      [fileWithSize("existing.png", 3.5 * MB)],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("Files exceeding 3MB");
  });

  it("does not let an existing image lift the ceiling for a new non-image batch", () => {
    // The provider's image ceiling must not bound the generic 3MB limit a new
    // batch of PDFs is held to: without scoping the ceiling to the new files,
    // an already-attached 10MB image would let 13MB of new PDFs through.
    const result = validateFiles(
      [
        fileWithSize("a.pdf", 1 * MB, "application/pdf"),
        fileWithSize("b.pdf", 1 * MB, "application/pdf"),
        fileWithSize("c.pdf", 1 * MB, "application/pdf"),
        fileWithSize("d.pdf", 1 * MB, "application/pdf"),
      ],
      [fileWithSize("existing.png", 10 * MB)],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("Total file size would be 14.0MB");
  });

  it("runs the individual check before the aggregate check", () => {
    const limits = resolveUploadLimits("anthropic");
    const result = validateFiles(
      [fileWithSize("over.png", 9 * MB)],
      [fileWithSize("existing.png", 9 * MB)],
      limits,
    );
    expect(result.errorMessage).toContain("Files exceeding");
    expect(result.errorMessage).not.toContain("Total file size");
  });

  it("accepts an empty new selection with existing files under the ceiling", () => {
    expect(
      validateFiles(
        [],
        [fileWithSize("old.png", 1 * MB)],
        resolveUploadLimits("anthropic"),
      ).isValid,
    ).toBe(true);
  });
});

describe("embedded images are bounded by the frame, not the provider", () => {
  it.each(DOCUMENTED)(
    "%s: an image at the provider limit is rejected for embedding when it exceeds the frame",
    (provider) => {
      const atProviderLimit = fileWithSize(
        "photo.png",
        getProviderImageLimitBytes(provider),
      );
      const limits = resolveUploadLimits(provider);
      // Anthropic (3.7MB) fits the embed budget; the 14MB providers do not.
      const expected =
        getProviderImageLimitBytes(provider) <= MAX_EMBEDDED_IMAGE_BYTES;
      expect(validateEmbeddedImages([atProviderLimit], limits).isValid).toBe(
        expected,
      );
    },
  );

  it("names the provider's limit in the per-image embed error", () => {
    const result = validateEmbeddedImages(
      [fileWithSize("huge.png", 20 * MB)],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("gemini");
  });

  it("accepts an empty embed selection", () => {
    expect(validateEmbeddedImages([], resolveUploadLimits()).isValid).toBe(
      true,
    );
  });
});
