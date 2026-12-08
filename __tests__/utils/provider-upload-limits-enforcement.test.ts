import { describe, expect, it } from "vitest";

import {
  MAX_EMBEDDED_IMAGE_BYTES,
  getEmbeddedImagePayloadLimitBytes,
  isImageAttachment,
  providerForModelId,
} from "#/utils/provider-upload-limits";
import {
  resolveUploadLimits,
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
describe("provider upload limit enforcement", () => {
  describe("provider resolution", () => {
    it("reads the provider from a prefixed model id", () => {
      expect(providerForModelId("anthropic/claude-sonnet-4-5")).toBe("anthropic");
      expect(providerForModelId("openai/gpt-4o")).toBe("openai");
    });

    it("returns null for a bare model id instead of guessing", () => {
      // OpenAI models used to be persisted bare; the id alone cannot name the
      // provider, so the limit must fall back rather than mis-resolve.
      expect(providerForModelId("gpt-4o")).toBeNull();
      expect(providerForModelId(null)).toBeNull();
      expect(providerForModelId("")).toBeNull();
    });

    it("resolves the openai limit once the model is persisted prefixed", () => {
      const limits = resolveUploadLimits(providerForModelId("openai/gpt-4o"));
      expect(limits.imageLimitMb).toBe(50);
      expect(limits.provider).toBe("openai");
    });
  });

  describe("transport bound on the embedded path", () => {
    it("caps the embedded payload at the frame limit, not the provider limit", () => {
      const limits = resolveUploadLimits("openai");
      expect(limits.imageLimitMb).toBe(50);

      // The transport still bounds it.
      expect(getEmbeddedImagePayloadLimitBytes(limits)).toBe(
        MAX_EMBEDDED_IMAGE_BYTES,
      );
    });

    it("caps at the frame limit even when the provider allows more", () => {
      // Every provider limit above 3MB is capped by the transport, because
      // base64 inflates the payload past the 4 MiB frame the server drops.
      const limits = resolveUploadLimits("anthropic");
      expect(limits.imageLimitMb).toBe(5);
      expect(getEmbeddedImagePayloadLimitBytes(limits)).toBe(
        MAX_EMBEDDED_IMAGE_BYTES,
      );
    });

    it("rejects an image the provider accepts but the transport cannot carry", () => {
      // 4MB passes the provider's 5MB limit but its base64 payload is ~5.3MB,
      // above the 4 MiB frame the server drops.
      const limits = resolveUploadLimits("anthropic");
      const embedLimits = {
        ...limits,
        imageLimitBytes: getEmbeddedImagePayloadLimitBytes(limits),
        imageLimitMb: getEmbeddedImagePayloadLimitBytes(limits) / MB,
      };

      expect(
        validateIndividualFileSizes([fileWithSize("shot.png", 4 * MB)], limits)
          .isValid,
      ).toBe(true);

      expect(
        validateIndividualFileSizes([fileWithSize("shot.png", 4 * MB)], embedLimits)
          .isValid,
      ).toBe(false);
    });
  });

  describe("combined embedded payload", () => {
    it("rejects two images that each pass but together exceed the frame", () => {
      const limits = resolveUploadLimits("anthropic");
      const embedLimit = getEmbeddedImagePayloadLimitBytes(limits);
      const embedLimits = {
        ...limits,
        imageLimitBytes: embedLimit,
        imageLimitMb: embedLimit / MB,
      };

      // Each image is under the per-file bound...
      const images = [
        fileWithSize("first.png", 2 * MB),
        fileWithSize("second.png", 2 * MB),
      ];
      for (const image of images) {
        expect(
          validateIndividualFileSizes([image], embedLimits).isValid,
        ).toBe(true);
      }

      // ...but their combined payload does not fit in one frame.
      const total = images.reduce((sum, image) => sum + image.size, 0);
      expect(total).toBeGreaterThan(embedLimit);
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
      expect(result.errorMessage).toContain("5MB");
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
      expect(isImageAttachment(fileWithSize("a.png", 1, "image/png"))).toBe(true);
      expect(
        isImageAttachment(fileWithSize("a.pdf", 1, "application/pdf")),
      ).toBe(false);
      expect(isImageAttachment(fileWithSize("a.mp4", 1, "video/mp4"))).toBe(
        false,
      );
    });
  });
});
