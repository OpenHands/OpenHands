/**
 * Cross-provider scenario matrix for the per-provider upload limit.
 *
 * The unit suites each pin one function. This suite walks the matrix the
 * feature actually has to survive: every documented provider, crossed with
 * every validation entry point, at sizes on both sides of each boundary. It
 * also pins the published limits against the vendor documentation quoted in
 * `src/utils/provider-upload-limits.ts`, so a table edit that drifts from the
 * docs fails here instead of silently rejecting valid files.
 */
import { afterEach, describe, expect, it } from "vitest";

import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  MAX_EMBEDDED_IMAGE_BYTES,
  MAX_FRAME_BYTES,
  getEmbeddedImagePayloadLimitBytes,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  hasProviderImageLimit,
  isImageAttachment,
  listProviderImageLimits,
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
const DATA_URL_PREFIX_BYTES = "data:image/png;base64,".length;

/**
 * Vendor-published ceilings, as quoted in the source table's doc comment.
 *
 * These are **base64-encoded** megabytes, the units the vendors publish. The
 * enforced limit is a raw byte count derived from them, so the two are checked
 * against each other rather than compared directly.
 */
const DOCUMENTED_LIMITS_MB: Record<string, number> = {
  anthropic: 5, // docs.claude.com vision — 5 MB base64 on Bedrock (API: 10 MB)
  gemini: 20, // ai.google.dev image-understanding — 20 MB inline request
  azure: 20, // Azure OpenAI gpt-with-vision — 20 MB per input image
  vertex_ai: 7, // Vertex AI image-understanding — 7 MiB inline
};

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

/** Bytes one embedded image contributes as base64 plus its data-URL prefix. */
function encodedImageBytes(rawBytes: number) {
  return DATA_URL_PREFIX_BYTES + Math.ceil(rawBytes / 3) * 4;
}

function setOverrides(value: unknown) {
  (window as unknown as Record<string, unknown>)[
    "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__"
  ] = value;
}

afterEach(() => {
  setOverrides(undefined);
});

describe("the provider table matches the vendor documentation", () => {
  it.each(Object.entries(DOCUMENTED_LIMITS_MB))(
    "%s is documented as %i MB encoded and the enforced raw size stays inside it",
    (provider, publishedMb) => {
      // The vendor publishes the encoded ceiling; a raw file at the enforced
      // limit must still encode within it, or the provider rejects it.
      expect(
        encodedImageBytes(getProviderImageLimitBytes(provider)),
      ).toBeLessThanOrEqual(publishedMb * MB);
      expect(hasProviderImageLimit(provider)).toBe(true);
      expect(getProviderImageLimitMb(provider)).toBeGreaterThan(
        DEFAULT_ATTACHMENT_LIMIT_MB,
      );
    },
  );

  it("lists exactly the documented providers, with no extra entries", () => {
    const listed = listProviderImageLimits();
    expect(listed.map(({ provider }) => provider).sort()).toEqual(
      Object.keys(DOCUMENTED_LIMITS_MB).sort(),
    );
    for (const { provider, limitMb } of listed) {
      expect(limitMb).toBe(getProviderImageLimitMb(provider));
    }
  });

  it("keeps openai on the fallback instead of inventing a number", () => {
    // OpenAI publishes no per-image cap, only a total request payload.
    expect(hasProviderImageLimit("openai")).toBe(false);
    expect(getProviderImageLimitMb("openai")).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);
  });

  it("never lets the fallback be more permissive than a documented limit", () => {
    for (const limitMb of Object.values(DOCUMENTED_LIMITS_MB)) {
      expect(DEFAULT_ATTACHMENT_LIMIT_MB).toBeLessThanOrEqual(limitMb);
    }
  });

  it("treats an unknown or absent provider as the fallback", () => {
    for (const provider of [null, undefined, "", "some-new-provider"]) {
      expect(getProviderImageLimitMb(provider)).toBe(
        DEFAULT_ATTACHMENT_LIMIT_MB,
      );
      expect(hasProviderImageLimit(provider)).toBe(false);
    }
  });
});

describe("the embedded-image ceiling is derived from the frame, not guessed", () => {
  it("stays inside the frame after base64 expansion and the data-URL prefix", () => {
    expect(encodedImageBytes(MAX_EMBEDDED_IMAGE_BYTES)).toBeLessThan(
      MAX_FRAME_BYTES,
    );
  });

  it("is byte-exact at the cap: cap fits, cap + 1 byte does not", () => {
    const fits = fileWithSize("at-cap.png", MAX_EMBEDDED_IMAGE_BYTES);
    const over = fileWithSize("over-cap.png", MAX_EMBEDDED_IMAGE_BYTES + 1);

    expect(validateEmbeddedImages([fits]).isValid).toBe(true);
    expect(validateEmbeddedImages([over]).isValid).toBe(false);
  });

  it("rejects a 3 MiB raw image that would encode past the 4 MiB frame", () => {
    // The exact regression the flat 3 MiB constant shipped with.
    expect(encodedImageBytes(3 * MB)).toBeGreaterThan(MAX_FRAME_BYTES);
    expect(
      validateEmbeddedImages([fileWithSize("3mb.png", 3 * MB)]).isValid,
    ).toBe(false);
  });

  it("reports a limit whose displayed value is the value enforced", () => {
    const limits = resolveUploadLimits("gemini");
    const embedLimit = getEmbeddedImagePayloadLimitBytes(limits);
    // The message prints one decimal; a file of that many whole bytes passes.
    const displayedMb = Number((embedLimit / MB).toFixed(1));
    expect(
      validateEmbeddedImages([
        fileWithSize("shown.png", Math.floor(displayedMb * MB)),
      ]).isValid,
    ).toBe(true);
  });

  it("never advertises a formatted limit below the enforced bytes", () => {
    for (const provider of [...Object.keys(DOCUMENTED_LIMITS_MB), null]) {
      const limits = resolveUploadLimits(provider);
      const embedLimit = getEmbeddedImagePayloadLimitBytes(limits);
      const displayedMb = Number((embedLimit / MB).toFixed(1));
      expect(Math.floor(displayedMb * MB)).toBeLessThanOrEqual(embedLimit);
    }
  });
});

describe("provider × size matrix on the single-file path", () => {
  const cases = Object.entries(DOCUMENTED_LIMITS_MB).flatMap(([provider]) => {
    const enforced = getProviderImageLimitBytes(provider);
    const limitMb = getProviderImageLimitMb(provider);
    return [
      { provider, limitMb, size: enforced, accepted: true, label: "at" },
      {
        provider,
        limitMb,
        size: enforced + 1,
        accepted: false,
        label: "1B over",
      },
      {
        provider,
        limitMb,
        size: Math.floor(enforced * 0.5),
        accepted: true,
        label: "half",
      },
    ];
  });

  it.each(cases)(
    "$provider image $label its $limitMb MB limit → accepted=$accepted",
    ({ provider, size, accepted }) => {
      const result = validateIndividualFileSizes(
        [fileWithSize("shot.png", size)],
        resolveUploadLimits(provider),
      );
      expect(result.isValid).toBe(accepted);
    },
  );

  it.each(Object.entries(DOCUMENTED_LIMITS_MB))(
    "%s names the provider in the rejection message",
    (provider) => {
      const limitMb = getProviderImageLimitMb(provider);
      const result = validateIndividualFileSizes(
        [fileWithSize("shot.png", getProviderImageLimitBytes(provider) + 1)],
        resolveUploadLimits(provider),
      );
      expect(result.errorMessage).toContain(provider);
      expect(result.errorMessage).toContain(`${limitMb}MB`);
    },
  );

  it("applies the attachment limit, not the image limit, to non-images", () => {
    // A 6MB PDF is invalid on anthropic (5MB images) but valid on gemini
    // (20MB images) — except non-images are always held to 3MB.
    for (const provider of Object.keys(DOCUMENTED_LIMITS_MB)) {
      const pdf = fileWithSize("report.pdf", 6 * MB, "application/pdf");
      expect(isImageAttachment(pdf)).toBe(false);
      expect(
        validateIndividualFileSizes([pdf], resolveUploadLimits(provider))
          .isValid,
      ).toBe(false);
    }
  });

  it("accepts a non-image at the attachment limit on every provider", () => {
    for (const provider of Object.keys(DOCUMENTED_LIMITS_MB)) {
      const pdf = fileWithSize(
        "report.pdf",
        DEFAULT_ATTACHMENT_LIMIT_MB * MB,
        "application/pdf",
      );
      expect(
        validateIndividualFileSizes([pdf], resolveUploadLimits(provider))
          .isValid,
      ).toBe(true);
    }
  });
});

describe("provider × size matrix on the whole-selection path", () => {
  it("accepts a single image at each provider's limit, not the flat 3MB", () => {
    // Regression: the aggregate must not re-apply 3MB to a 5MB provider.
    for (const provider of Object.keys(DOCUMENTED_LIMITS_MB)) {
      const image = fileWithSize(
        "shot.png",
        getProviderImageLimitBytes(provider),
      );
      const result = validateFiles([image], [], resolveUploadLimits(provider));
      expect(result.isValid).toBe(true);
      expect(resolveUploadLimits(provider).imageLimitMb).toBe(
        getProviderImageLimitMb(provider),
      );
    }
  });

  it("rejects a single image one byte over each provider's limit", () => {
    for (const provider of Object.keys(DOCUMENTED_LIMITS_MB)) {
      const image = fileWithSize(
        "shot.png",
        getProviderImageLimitBytes(provider) + 1,
      );
      expect(
        validateFiles([image], [], resolveUploadLimits(provider)).isValid,
      ).toBe(false);
    }
  });

  it("counts already-attached files toward the aggregate", () => {
    const provider = "gemini";
    const limitMb = getProviderImageLimitMb(provider);
    const existing = fileWithSize(
      "a.png",
      getProviderImageLimitBytes(provider) - 100,
    );
    const incoming = fileWithSize("b.png", 200);

    const result = validateTotalFileSize(
      [incoming],
      [existing],
      resolveUploadLimits(provider),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain(`${limitMb}MB`);
  });

  it("does not let a smaller file drag the aggregate down to the 3MB default", () => {
    // The aggregate uses the widest per-file ceiling (the provider's image
    // limit, here), not the 3MB attachment limit the .txt would impose.
    const imageLimit = getProviderImageLimitBytes("anthropic");
    const result = validateFiles(
      [
        fileWithSize("shot.png", imageLimit - MB),
        fileWithSize("note.txt", 200, "text/plain"),
      ],
      [],
      resolveUploadLimits("anthropic"),
    );
    // The 3MB attachment limit the .txt would impose must not become the
    // aggregate ceiling; the image's larger allowance wins.
    expect(result.isValid).toBe(true);
    expect(resolveUploadLimits("anthropic").attachmentLimitMb).toBe(
      DEFAULT_ATTACHMENT_LIMIT_MB,
    );
  });

  it("KNOWN UX: a tiny extra file rejects an image already at its limit", () => {
    // The aggregate compares the *total* against the widest per-file ceiling,
    // so a 5MB image (valid alone on anthropic) plus a 200-byte note exceeds
    // 5MB and is rejected. Documented here so the behaviour is visible in the
    // suite rather than discovered by a user.
    const result = validateFiles(
      [
        fileWithSize("shot.png", getProviderImageLimitBytes("anthropic")),
        fileWithSize("note.txt", 200, "text/plain"),
      ],
      [],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain(
      `${getProviderImageLimitMb("anthropic")}MB`,
    );
  });

  it("rejects two images that individually fit but jointly exceed the embed frame", () => {
    // Both are under anthropic's 5MB limit, yet together they overflow.
    const half = Math.floor(MAX_EMBEDDED_IMAGE_BYTES * 0.6);
    const result = validateEmbeddedImages(
      [fileWithSize("a.png", half), fileWithSize("b.png", half)],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    expect(result.errorMessage).toContain("Embedded images total");
  });

  it("accepts two images whose combined size fits the embed frame", () => {
    const half = Math.floor(MAX_EMBEDDED_IMAGE_BYTES * 0.45);
    const result = validateEmbeddedImages(
      [fileWithSize("a.png", half), fileWithSize("b.png", half)],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(true);
  });
});

describe("model id resolution", () => {
  it.each([
    ["anthropic/claude-sonnet-4-5", "anthropic"],
    ["gemini/gemini-2.5-pro", "gemini"],
    ["vertex_ai/gemini-2.5-pro", "vertex_ai"],
    ["azure/gpt-4o", "azure"],
  ])("derives %s → %s", (model, provider) => {
    expect(providerForModelId(model)).toBe(provider);
  });

  it.each([["gpt-4o"], ["claude-sonnet-4-5"], [""], [null], ["/gpt-4o"]])(
    "returns null for %s instead of guessing",
    (model) => {
      expect(providerForModelId(model)).toBeNull();
    },
  );

  it("resolves the same limits from the model id as from the provider", () => {
    const fromModel = providerForModelId("anthropic/claude-sonnet-4-5");
    expect(getProviderImageLimitMb(fromModel)).toBe(
      getProviderImageLimitMb("anthropic"),
    );
  });
});

describe("deployment overrides", () => {
  /** anthropic's limit with no override in effect. */
  const BASELINE_ANTHROPIC_MB = getProviderImageLimitMb("anthropic");

  it("raises a limit when the deployment documents a larger one", () => {
    setOverrides(JSON.stringify({ anthropic: 10 }));
    expect(getProviderImageLimitMb("anthropic")).toBe(10);
    expect(hasProviderImageLimit("anthropic")).toBe(true);
    expect(
      validateIndividualFileSizes(
        [fileWithSize("big.png", 9 * MB)],
        resolveUploadLimits("anthropic"),
      ).isValid,
    ).toBe(true);
  });

  it("lowers a limit when the deployment is stricter", () => {
    setOverrides(JSON.stringify({ gemini: 2 }));
    expect(
      validateIndividualFileSizes(
        [fileWithSize("shot.png", 3 * MB)],
        resolveUploadLimits("gemini"),
      ).isValid,
    ).toBe(false);
  });

  it("lets an override give a provider a limit it did not have", () => {
    setOverrides(JSON.stringify({ openai: 8 }));
    expect(getProviderImageLimitMb("openai")).toBe(8);
    expect(hasProviderImageLimit("openai")).toBe(true);
  });

  it("ignores hostile and malformed override payloads", () => {
    const payloads = [
      "{not json",
      "[]",
      "null",
      JSON.stringify({ anthropic: "10" }),
      JSON.stringify({ anthropic: -5 }),
      JSON.stringify({ anthropic: 0 }),
      JSON.stringify({ anthropic: Number.NaN }),
    ];
    for (const payload of payloads) {
      setOverrides(payload);
      expect(getProviderImageLimitMb("anthropic")).toBe(BASELINE_ANTHROPIC_MB);
    }
  });

  it("ignores an override that is not a string", () => {
    setOverrides({ anthropic: 10 });
    expect(getProviderImageLimitMb("anthropic")).toBe(BASELINE_ANTHROPIC_MB);
  });

  it("cannot raise an override past the transport bound on the embed path", () => {
    // An operator may say anthropic accepts 10MB, but the frame still cannot
    // carry it, so the embed path stays capped.
    setOverrides(JSON.stringify({ anthropic: 10 }));
    const result = validateEmbeddedImages(
      [fileWithSize("big.png", 9 * MB)],
      resolveUploadLimits("anthropic"),
    );
    expect(result.isValid).toBe(false);
    expect(
      getEmbeddedImagePayloadLimitBytes(resolveUploadLimits("anthropic")),
    ).toBe(MAX_EMBEDDED_IMAGE_BYTES);
  });
});

describe("edge inputs", () => {
  it("accepts an empty selection", () => {
    expect(
      validateFiles([], [], resolveUploadLimits("anthropic")).isValid,
    ).toBe(true);
    expect(
      validateEmbeddedImages([], resolveUploadLimits("anthropic")).isValid,
    ).toBe(true);
  });

  it("accepts a zero-byte file", () => {
    expect(
      validateFiles(
        [fileWithSize("empty.png", 0)],
        [],
        resolveUploadLimits("anthropic"),
      ).isValid,
    ).toBe(true);
  });

  it("treats every image/* subtype as an image", () => {
    for (const type of [
      "image/png",
      "image/jpeg",
      "image/webp",
      "image/heic",
    ]) {
      expect(isImageAttachment(fileWithSize("x", 1, type))).toBe(true);
    }
  });

  it("treats a missing MIME type as a non-image", () => {
    expect(isImageAttachment(fileWithSize("x.png", 1, ""))).toBe(false);
  });

  it("reports every oversized file, not just the first", () => {
    const result = validateIndividualFileSizes(
      [
        fileWithSize("a.png", 30 * MB),
        fileWithSize("b.png", 30 * MB),
        fileWithSize("ok.png", 1 * MB),
      ],
      resolveUploadLimits("gemini"),
    );
    expect(result.isValid).toBe(false);
    expect(result.oversizedFiles).toEqual(["a.png", "b.png"]);
  });
});
