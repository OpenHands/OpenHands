/**
 * End-to-end limit enforcement through `sendMessageWithAttachments`.
 *
 * The sibling suite mocks `file-validation`, so it can only prove the right
 * validator was *called* — not that the provider reaches it or that the size
 * rules hold. This suite mocks only the network boundary (runtime resolution,
 * upload, send) and keeps the real validation, so the sizes and providers it
 * asserts are the ones a user would hit.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { getProviderImageLimitBytes } from "#/utils/provider-upload-limits";

const mocks = vi.hoisted(() => ({
  convert: vi.fn(),
  resolveRuntime: vi.fn(),
  upload: vi.fn(),
  sendMessage: vi.fn(),
  toast: vi.fn(),
}));

vi.mock("#/utils/convert-image-to-base-64", () => ({
  convertImageToBase64: mocks.convert,
}));

vi.mock("#/api/conversation-file-upload.api", () => ({
  resolveConversationRuntime: mocks.resolveRuntime,
  uploadFilesToConversation: mocks.upload,
}));

vi.mock(
  "#/api/conversation-service/agent-server-conversation-service.api",
  () => ({ default: { sendMessage: mocks.sendMessage } }),
);

vi.mock("#/utils/custom-toast-handlers", () => ({
  displayErrorToast: mocks.toast,
}));

import { sendMessageWithAttachments } from "#/utils/send-message-with-attachments";

const MB = 1024 * 1024;

function fileWithSize(name: string, size: number, type = "image/png") {
  const file = new File([], name, { type });
  Object.defineProperty(file, "size", { value: size });
  return file;
}

function baseOptions() {
  return {
    conversationId: "conversation-1",
    content: "look at this",
    images: [] as File[],
    files: [] as File[],
    imagesMarkedUploadAsFile: [] as string[],
    t: ((key: string) => key) as never,
  };
}

describe("sendMessageWithAttachments enforces the resolved provider limit", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocks.convert.mockResolvedValue("data:image/png;base64,AAAA");
    mocks.resolveRuntime.mockResolvedValue({ kind: "remote" });
    mocks.upload.mockResolvedValue({ skipped_files: [], uploaded_files: [] });
    mocks.sendMessage.mockResolvedValue(undefined);
  });

  afterEach(() => vi.restoreAllMocks());

  it("rejects an embedded image the transport cannot carry, even on a 20MB provider", async () => {
    // gemini accepts 20MB, but a 4MB image encodes past the 4MiB frame.
    await expect(
      sendMessageWithAttachments({
        ...baseOptions(),
        images: [fileWithSize("shot.png", 4 * MB)],
        provider: "gemini",
      }),
    ).rejects.toThrow(/Embedded images total|exceeding/);

    expect(mocks.sendMessage).not.toHaveBeenCalled();
  });

  it("accepts an image at the provider limit when it is uploaded instead of embedded", async () => {
    // Uploaded files travel over HTTP, so only the provider's limit matters,
    // not the 4 MiB WebSocket frame the embedded path is bound by.
    await sendMessageWithAttachments({
      ...baseOptions(),
      images: [
        fileWithSize("shot.png", getProviderImageLimitBytes("anthropic")),
      ],
      imagesMarkedUploadAsFile: ["shot.png"],
      provider: "anthropic",
    });

    expect(mocks.upload).toHaveBeenCalledWith("conversation-1", [
      expect.objectContaining({ name: "shot.png" }),
    ]);
    expect(mocks.sendMessage).toHaveBeenCalled();
  });

  it("rejects an upload over the limit of a provider with a smaller one", async () => {
    // openai has no documented limit, so it falls back to 3MB.
    await expect(
      sendMessageWithAttachments({
        ...baseOptions(),
        images: [fileWithSize("shot.png", 4 * MB)],
        imagesMarkedUploadAsFile: ["shot.png"],
        provider: "openai",
      }),
    ).rejects.toThrow(/Files exceeding 3MB .*openai/);

    expect(mocks.upload).not.toHaveBeenCalled();
  });

  it("derives the provider from the model id when the caller passes only a model", async () => {
    await expect(
      sendMessageWithAttachments({
        ...baseOptions(),
        images: [fileWithSize("shot.png", 4 * MB)],
        imagesMarkedUploadAsFile: ["shot.png"],
        model: "openai/gpt-4o",
      }),
    ).rejects.toThrow(/openai/);
  });

  it("prefers an explicit provider over the model id", async () => {
    // The model says openai (3MB fallback) but the caller knows better, so a
    // file that only anthropic accepts goes through.
    await sendMessageWithAttachments({
      ...baseOptions(),
      images: [
        fileWithSize("shot.png", getProviderImageLimitBytes("anthropic")),
      ],
      imagesMarkedUploadAsFile: ["shot.png"],
      model: "openai/gpt-4o",
      provider: "anthropic",
    });

    expect(mocks.upload).toHaveBeenCalled();
  });

  it("falls back to the default limit when neither provider nor prefixed model is given", async () => {
    await expect(
      sendMessageWithAttachments({
        ...baseOptions(),
        images: [fileWithSize("shot.png", 4 * MB)],
        imagesMarkedUploadAsFile: ["shot.png"],
        model: "gpt-4o",
      }),
    ).rejects.toThrow(/3MB/);
  });

  it("rejects a non-image above the generic limit on a permissive provider", async () => {
    await expect(
      sendMessageWithAttachments({
        ...baseOptions(),
        files: [fileWithSize("manual.pdf", 4 * MB, "application/pdf")],
        provider: "gemini",
      }),
    ).rejects.toThrow(/3MB/);
  });

  it("sends a plain message with no attachments", async () => {
    await sendMessageWithAttachments(baseOptions());
    expect(mocks.sendMessage).toHaveBeenCalledWith(
      "conversation-1",
      expect.objectContaining({
        content: [{ type: "text", text: "look at this" }],
      }),
      expect.anything(),
    );
  });
});
