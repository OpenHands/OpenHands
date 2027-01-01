import { afterEach, describe, expect, it } from "vitest";
import {
  DEFAULT_ATTACHMENT_LIMIT_MB,
  MAX_EMBEDDED_IMAGE_BYTES,
  FRAME_RESERVE_BYTES,
  MAX_FRAME_BYTES,
  getProviderImageLimitBytes,
  getProviderImageLimitMb,
  hasProviderImageLimit,
  isImageAttachment,
  listProviderImageLimits,
} from "#/utils/provider-upload-limits";

const MEBIBYTE = 1024 * 1024;

describe("provider upload limits", () => {
  it("reports each documented provider limit as the raw size it enforces", () => {
    // Vendors publish base64-encoded ceilings; the enforced number is the raw
    // file size that re-encodes within one, so it is always smaller. Pinning
    // the exact value also pins the conversion: anthropic's 5MB encoded budget
    // is ~3.7MB of raw image.
    expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
    expect(getProviderImageLimitMb("gemini")).toBe(14.2);
    expect(getProviderImageLimitMb("azure")).toBe(14.9);
    expect(getProviderImageLimitMb("vertex_ai")).toBe(5.2);
  });

  it("falls back to the default limit for a provider with no published limit", () => {
    // OpenAI publishes no per-image cap (only a 512MB request cap and an image
    // count), so it is a fallback rather than a documented number.
    expect(getProviderImageLimitMb("openai")).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);
    expect(hasProviderImageLimit("openai")).toBe(false);
    expect(getProviderImageLimitMb("some-unknown-provider")).toBe(
      DEFAULT_ATTACHMENT_LIMIT_MB,
    );
    expect(getProviderImageLimitMb(null)).toBe(DEFAULT_ATTACHMENT_LIMIT_MB);
    expect(getProviderImageLimitMb(undefined)).toBe(
      DEFAULT_ATTACHMENT_LIMIT_MB,
    );
  });

  it("converts the limit to bytes", () => {
    // 3.7 MiB of raw image + base64 + data-URL prefix fits 5 MiB encoded.
    expect(getProviderImageLimitBytes("anthropic")).toBe(3.7 * MEBIBYTE);
    expect(getProviderImageLimitBytes("unknown")).toBe(
      DEFAULT_ATTACHMENT_LIMIT_MB * MEBIBYTE,
    );
  });

  it("distinguishes a documented limit from the fallback", () => {
    expect(hasProviderImageLimit("anthropic")).toBe(true);
    expect(hasProviderImageLimit("some-unknown-provider")).toBe(false);
    expect(hasProviderImageLimit(null)).toBe(false);
  });

  it("lists every provider with a documented limit", () => {
    const listed = listProviderImageLimits();
    expect(listed).toContainEqual({ provider: "anthropic", limitMb: 3.7 });
    expect(listed).toContainEqual({ provider: "gemini", limitMb: 14.2 });
    expect(listed).toContainEqual({ provider: "azure", limitMb: 14.9 });
    expect(listed).toContainEqual({ provider: "vertex_ai", limitMb: 5.2 });
    // A provider with no published per-image limit is not listed.
    expect(listed.map((entry) => entry.provider)).not.toContain("openai");
    // Every listed provider resolves to its own listed limit.
    for (const { provider, limitMb } of listed) {
      expect(getProviderImageLimitMb(provider)).toBe(limitMb);
    }
  });

  it("keeps the embedded-image ceiling inside the transport bound", () => {
    // The frame is 4 MiB and base64 inflates by 4/3, so the raw budget is
    // (4 - reserve) * 3/4. A flat 3 MiB would encode to exactly the whole
    // frame and leave nothing for the envelope or the prompt.
    expect(MAX_EMBEDDED_IMAGE_BYTES).toBeLessThan(3 * MEBIBYTE);
    expect(MAX_EMBEDDED_IMAGE_BYTES).toBeLessThanOrEqual(
      Math.floor((MAX_FRAME_BYTES - 64 * 1024) * (3 / 4)),
    );
    expect(MAX_EMBEDDED_IMAGE_BYTES).toBeGreaterThan(2.5 * MEBIBYTE);
    // The budget is rounded down to the 0.1 MB the message displays, so the
    // number shown to the user is the number enforced.
    const budget = ((MAX_FRAME_BYTES - FRAME_RESERVE_BYTES) * 3) / 4;
    expect(MAX_EMBEDDED_IMAGE_BYTES).toBeLessThanOrEqual(budget);
    expect(MAX_EMBEDDED_IMAGE_BYTES).toBeGreaterThanOrEqual(
      budget - 0.1 * MEBIBYTE,
    );
    expect((MAX_EMBEDDED_IMAGE_BYTES / MEBIBYTE).toFixed(1)).toBe("2.9");
  });

  it("classifies an image by its mime type", () => {
    expect(
      isImageAttachment(new File([], "a.png", { type: "image/png" })),
    ).toBe(true);
    expect(
      isImageAttachment(new File([], "a.pdf", { type: "application/pdf" })),
    ).toBe(false);
    expect(
      isImageAttachment(new File([], "a.mp4", { type: "video/mp4" })),
    ).toBe(false);
    expect(isImageAttachment(new File([], "a.bin"))).toBe(false);
  });

  describe("deployment overrides", () => {
    const WINDOW_KEY = "__AGENT_CANVAS_PROVIDER_UPLOAD_LIMITS__";

    afterEach(() => {
      delete (window as unknown as Record<string, unknown>)[WINDOW_KEY];
    });

    it("uses the injected override for a provider", () => {
      (window as unknown as Record<string, unknown>)[WINDOW_KEY] =
        '{"anthropic":10}';

      expect(getProviderImageLimitMb("anthropic")).toBe(10);
      expect(hasProviderImageLimit("anthropic")).toBe(true);
    });

    it("leaves other providers on their documented limit", () => {
      (window as unknown as Record<string, unknown>)[WINDOW_KEY] =
        '{"anthropic":10}';

      expect(getProviderImageLimitMb("gemini")).toBe(14.2);
    });

    it("ignores an unparsable or malformed override", () => {
      (window as unknown as Record<string, unknown>)[WINDOW_KEY] = "not json";
      expect(getProviderImageLimitMb("anthropic")).toBe(3.7);

      (window as unknown as Record<string, unknown>)[WINDOW_KEY] =
        '{"anthropic":"ten"}';
      expect(getProviderImageLimitMb("anthropic")).toBe(3.7);

      (window as unknown as Record<string, unknown>)[WINDOW_KEY] =
        '{"anthropic":-1}';
      expect(getProviderImageLimitMb("anthropic")).toBe(3.7);
    });
  });
});
