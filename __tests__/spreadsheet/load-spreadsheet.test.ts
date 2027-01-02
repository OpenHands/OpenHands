import { beforeEach, describe, expect, it, vi } from "vitest";
import { downloadWorkspaceFile } from "#/api/workspace-file-download.api";
import {
  loadSpreadsheet,
  SpreadsheetTooLargeError,
} from "#/spreadsheet/load-spreadsheet";
import { parseInWorker } from "#/spreadsheet/parse-in-worker";
import { MAX_SPREADSHEET_BYTES } from "#/spreadsheet/types";

vi.mock("#/api/workspace-file-download.api", () => ({
  downloadWorkspaceFile: vi.fn(),
}));

vi.mock("#/spreadsheet/parse-in-worker", () => ({
  parseInWorker: vi.fn(),
}));

const SOURCE = {
  conversationId: "conv-1",
  conversationUrl: "https://sandbox.example.com/api/conversations/conv-1",
  sessionApiKey: "session-key",
  root: "/workspace/project",
  path: "reports/Q4-budget.xlsx",
};

describe("loadSpreadsheet", () => {
  beforeEach(() => {
    vi.clearAllMocks();
  });

  it("downloads the file from under the workspace root and reads it off the main thread", async () => {
    // Arrange
    const parsed = { workbook: { sheets: [] }, changed: {}, version: 1 };
    vi.mocked(downloadWorkspaceFile).mockResolvedValue(
      new Blob([new Uint8Array([80, 75, 3, 4])]),
    );
    vi.mocked(parseInWorker).mockResolvedValue(parsed);

    // Act
    const loaded = await loadSpreadsheet(SOURCE, null);

    // Assert
    expect(downloadWorkspaceFile).toHaveBeenCalledWith(
      expect.objectContaining({
        conversationId: "conv-1",
        path: "/workspace/project/reports/Q4-budget.xlsx",
      }),
    );
    const [key, path, bytes, since] = vi.mocked(parseInWorker).mock.calls[0];
    expect(key).toBe("conv-1:reports/Q4-budget.xlsx");
    expect(path).toBe("reports/Q4-budget.xlsx");
    expect(new Uint8Array(bytes)).toEqual(new Uint8Array([80, 75, 3, 4]));
    expect(since).toBeNull();
    expect(loaded).toEqual(parsed);
  });

  it("asks what changed since the version being shown", async () => {
    // Arrange
    const shown = {
      workbook: { sheets: [] },
      changed: {},
      version: 4,
    };
    const reloaded = {
      workbook: { sheets: [] },
      changed: { Expenses: ["6:3"] },
      version: 5,
    };
    vi.mocked(downloadWorkspaceFile).mockResolvedValue(new Blob(["a,b"]));
    vi.mocked(parseInWorker).mockResolvedValue(reloaded);

    // Act
    const loaded = await loadSpreadsheet(SOURCE, shown);

    // Assert
    expect(vi.mocked(parseInWorker).mock.calls[0][3]).toBe(4);
    expect(loaded.changed).toEqual({ Expenses: ["6:3"] });
  });

  it("keeps the marks of the last change when a reload changes nothing", async () => {
    // Arrange
    const shown = {
      workbook: { sheets: [] },
      changed: { Expenses: ["6:3"] },
      version: 5,
    };
    vi.mocked(downloadWorkspaceFile).mockResolvedValue(new Blob(["a,b"]));
    vi.mocked(parseInWorker).mockResolvedValue({
      workbook: { sheets: [] },
      changed: {},
      version: 6,
    });

    // Act
    const loaded = await loadSpreadsheet(SOURCE, shown);

    // Assert
    expect(loaded.version).toBe(6);
    expect(loaded.changed).toEqual({ Expenses: ["6:3"] });
  });

  it("refuses a file above the size limit without reading it", async () => {
    // Arrange
    vi.mocked(downloadWorkspaceFile).mockResolvedValue({
      size: MAX_SPREADSHEET_BYTES + 1,
    } as Blob);

    // Act
    const loading = loadSpreadsheet(SOURCE, null);

    // Assert
    await expect(loading).rejects.toBeInstanceOf(SpreadsheetTooLargeError);
    expect(parseInWorker).not.toHaveBeenCalled();
  });
});
