import { RemoteWorkspace } from "@openhands/typescript-client/workspace/remote-workspace";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { downloadWorkspaceFile } from "#/api/workspace-file-download.api";

const fileDownloadMock = vi.fn();

vi.mock("@openhands/typescript-client/workspace/remote-workspace", () => ({
  RemoteWorkspace: vi.fn(function RemoteWorkspaceMock() {
    return { fileDownload: fileDownloadMock };
  }),
}));

describe("downloadWorkspaceFile", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("asks the conversation's own sandbox for the file and returns its bytes untouched", async () => {
    // Arrange
    const bytes = new Blob([new Uint8Array([80, 75, 3, 4, 0, 255])]);
    fileDownloadMock.mockResolvedValue({
      success: true,
      source_path: "/workspace/project/Q4-budget.xlsx",
      content: bytes,
      file_size: 6,
    });

    // Act
    const downloaded = await downloadWorkspaceFile({
      conversationId: "conv-1",
      conversationUrl: "https://sandbox.example.com/api/conversations/conv-1",
      sessionApiKey: "session-key",
      path: "/workspace/project/Q4-budget.xlsx",
    });

    // Assert
    expect(RemoteWorkspace).toHaveBeenCalledWith(
      expect.objectContaining({
        host: "https://sandbox.example.com",
        apiKey: "session-key",
      }),
    );
    expect(fileDownloadMock).toHaveBeenCalledWith(
      "/workspace/project/Q4-budget.xlsx",
    );
    expect(downloaded).toBe(bytes);
  });
});
