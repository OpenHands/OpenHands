import { describe, expect, it } from "vitest";

import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  MAX_EMBEDDED_IMAGE_BYTES,
  MAX_FRAME_BYTES,
  getEmbeddedImagePayloadLimitBytes,
  getProviderImageLimitMb,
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

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

/**
 * These cover the gaps the review found on the previous head:
 *
 * 1. the chat send path embedded images without the transport bound;
 * 2. an openai model was persisted bare, so the provider could not be resolved
 *    and the registry entry was dead;
 * 3. the embedded payload had no combined bound, so two images that each
 *    passed could still exceed one frame;
 * 4. the send path's callers never passed the provider.
 */
/**
 * The server drops a WebSocket frame above `MAX_FRAME_BYTES`, and the event is
 * persisted before the frame is emitted, so an oversized message breaks every
 * later replay of the conversation too. These pin the client ceiling to the
 * server's own number so the two cannot drift apart.
 */
describe("embedded image transport budget", () => {
  it("keeps the client frame constant equal to the server's", () => {
    // openhands/agent_server/session_protocol.py: MAX_FRAME_BYTES = 4 MiB
    const SERVER_MAX_FRAME_BYTES = 4 * 1024 * 1024;
    expect(MAX_FRAME_BYTES).toBe(SERVER_MAX_FRAME_BYTES);
  });

  it("fits the base64 payload, the data-URL prefix and the JSON envelope", () => {
    const EMBED_PREFIX = "data:image/png;base64,".length;
    // The JSON envelope that carries one image: role, seq, event id, the
    // wrapping content array, quotes and separators. Measured at ~1.2 KiB for
    // a realistic prompt; 4 KiB is a wide margin.
    const ENVELOPE_BYTES = 4 * 1024;

    const encoded = Math.ceil(MAX_EMBEDDED_IMAGE_BYTES / 3) * 4;
    const frame = encoded + EMBED_PREFIX + ENVELOPE_BYTES;

    expect(frame).toBeLessThanOrEqual(MAX_FRAME_BYTES);
    // And the old flat 3 MiB did not: it encodes to exactly the whole frame.
    const oldEncoded = Math.ceil((3 * 1024 * 1024) / 3) * 4;
    expect(oldEncoded + EMBED_PREFIX + ENVELOPE_BYTES).toBeGreaterThan(
      MAX_FRAME_BYTES,
    );
  });
});

describe("provider upload limit enforcement", () => {
  describe("provider resolution", () => {
    it("reads the provider from a prefixed model id", () => {
      expect(providerForModelId("anthropic/claude-sonnet-4-5")).toBe(
        "anthropic",
      );
      expect(providerForModelId("openai/gpt-4o")).toBe("openai");
    });

    it("returns null for a bare model id instead of guessing", () => {
      // OpenAI models used to be persisted bare; the id alone cannot name the
      // provider, so the limit must fall back rather than mis-resolve.
      expect(providerForModelId("gpt-4o")).toBeNull();
      expect(providerForModelId(null)).toBeNull();
      expect(providerForModelId("")).toBeNull();
    });

    it("resolves the provider once the model is persisted prefixed", () => {
      // OpenAI has no published per-image cap, so the provider is identified
      // but the limit is the documented fallback rather than a guess.
      const limits = resolveUploadLimits(providerForModelId("openai/gpt-4o"));
      expect(limits.provider).toBe("openai");
      expect(limits.imageLimitMb).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);

      const anthropic = resolveUploadLimits(
        providerForModelId("anthropic/claude-sonnet-4-5"),
      );
      expect(anthropic.imageLimitMb).toBe(getProviderImageLimitMb("anthropic"));
    });
  });

  describe("transport bound on the embedded path", () => {
    it("caps the embedded payload at the frame limit, not the provider limit", () => {
      const limits = resolveUploadLimits("gemini");
      expect(limits.imageLimitMb).toBe(getProviderImageLimitMb("gemini"));

      // The transport still bounds it.
      expect(getEmbeddedImagePayloadLimitBytes(limits)).toBe(
        MAX_EMBEDDED_IMAGE_BYTES,
      );
    });

    it("caps at the frame limit even when the provider allows more", () => {
      // Every provider limit above 3MB is capped by the transport, because
      // base64 inflates the payload past the 4 MiB frame the server drops.
      const limits = resolveUploadLimits("anthropic");
      expect(limits.imageLimitMb).toBe(getProviderImageLimitMb("anthropic"));
      expect(getEmbeddedImagePayloadLimitBytes(limits)).toBe(
        MAX_EMBEDDED_IMAGE_BYTES,
      );
    });

    it("rejects an image the provider accepts but the transport cannot carry", () => {
      // 3.5MB is inside anthropic's raw limit (~3.7MB) but its base64 payload
      // is ~4.7MB, above the 4 MiB frame the server drops. 4MB would not do:
      // that encodes past the provider's own 5MB budget and is rejected on the
      // per-file check, so it never reaches the transport bound.
      const limits = resolveUploadLimits("anthropic");
      const providerAccepts = fileWithSize("shot.png", 3.5 * MB);
      const embedLimits = {
        ...limits,
        imageLimitBytes: getEmbeddedImagePayloadLimitBytes(limits),
        imageLimitMb: getEmbeddedImagePayloadLimitBytes(limits) / MB,
      };

      expect(
        validateIndividualFileSizes([providerAccepts], limits).isValid,
      ).toBe(true);

      expect(
        validateIndividualFileSizes([providerAccepts], embedLimits).isValid,
      ).toBe(false);
    });
  });

  describe("combined embedded payload", () => {
    it("rejects two images that each pass but together exceed the frame", () => {
      const limits = resolveUploadLimits("anthropic");
      const embedLimit = getEmbeddedImagePayloadLimitBytes(limits);

      // Each image is under the per-file bound...
      const images = [
        fileWithSize("first.png", 2 * MB),
        fileWithSize("second.png", 2 * MB),
      ];
      for (const image of images) {
        expect(
          validateIndividualFileSizes([image], {
            ...limits,
            imageLimitBytes: embedLimit,
            imageLimitMb: embedLimit / MB,
          }).isValid,
        ).toBe(true);
      }

      // ...but their combined payload does not fit in one frame, and the
      // validator the send paths use rejects the pair.
      expect(
        images.reduce((sum, image) => sum + image.size, 0),
      ).toBeGreaterThan(embedLimit);
      const result = validateEmbeddedImages(images, limits);
      expect(result.isValid).toBe(false);
      expect(result.errorMessage).toContain("Embedded images total");
    });

    it("accepts a pair that fits together", () => {
      const limits = resolveUploadLimits("anthropic");
      const images = [
        fileWithSize("first.png", 1.2 * MB),
        fileWithSize("second.png", 1.2 * MB),
      ];
      expect(validateEmbeddedImages(images, limits)).toEqual({ isValid: true });
    });

    it("rejects a single image above the shared budget", () => {
      const limits = resolveUploadLimits("gemini");
      const result = validateEmbeddedImages(
        [fileWithSize("huge.png", 4 * MB)],
        limits,
      );
      expect(result.isValid).toBe(false);
    });
  });

  describe("provider named in the error message", () => {
    it("names the provider and the limit", () => {
      const limits = resolveUploadLimits("anthropic");
      const result = validateIndividualFileSizes(
        [fileWithSize("shot.png", 6 * MB)],
        limits,
      );

      expect(result.isValid).toBe(false);
      expect(result.errorMessage).toContain(
        `${getProviderImageLimitMb("anthropic")}MB`,
      );
      expect(result.errorMessage).toContain("anthropic");
    });

    it("omits the provider when there is none", () => {
      const limits = resolveUploadLimits(null);
      const result = validateIndividualFileSizes(
        [fileWithSize("shot.png", 6 * MB)],
        limits,
      );

      expect(result.errorMessage).toBe(
        "Files exceeding 3MB are not allowed: shot.png",
      );
    });
  });

  describe("non-image attachments", () => {
    it("keeps the generic ceiling on a permissive provider", () => {
      const limits = resolveUploadLimits("openai");
      const result = validateFiles(
        [fileWithSize("report.pdf", 4 * MB, "application/pdf")],
        [],
        limits,
      );

      expect(result.isValid).toBe(false);
      expect(result.errorMessage).toContain("3MB");
    });

    it("recognises an image by its mime type", () => {
      expect(isImageAttachment(fileWithSize("a.png", 1, "image/png"))).toBe(
        true,
      );
      expect(
        isImageAttachment(fileWithSize("a.pdf", 1, "application/pdf")),
      ).toBe(false);
      expect(isImageAttachment(fileWithSize("a.mp4", 1, "video/mp4"))).toBe(
        false,
      );
    });
  });
});
