import { describe, expect, it } from "vitest";
import { createVersionStore } from "#/spreadsheet/spreadsheet-versions";
import type { SpreadsheetWorkbook } from "#/spreadsheet/types";

function workbook(value: string): SpreadsheetWorkbook {
  return {
    sheets: [
      {
        name: "Expenses",
        rowCount: 1,
        columnCount: 1,
        truncated: false,
        cells: { 6: { 3: { text: value } } },
      },
    ],
  };
}

describe("spreadsheet versions", () => {
  it("reports no change for a file nothing has been shown of yet", () => {
    const versions = createVersionStore();

    const first = versions.read("conv:budget.xlsx", null, workbook("$2,200"));

    expect(first.changed).toEqual({});
  });

  it("reports the cells that differ from the version being shown", () => {
    const versions = createVersionStore();
    const shown = versions.read("conv:budget.xlsx", null, workbook("$2,200"));

    const next = versions.read(
      "conv:budget.xlsx",
      shown.version,
      workbook("$2,600"),
    );

    expect(next.changed).toEqual({ Expenses: ["6:3"] });
    expect(next.version).not.toBe(shown.version);
  });

  it("still compares with the shown version after a read that was never shown", () => {
    // Arrange: the file changes, and the first read of the new content is
    // thrown away because a newer refresh superseded it.
    const versions = createVersionStore();
    const shown = versions.read("conv:budget.xlsx", null, workbook("$2,200"));
    versions.read("conv:budget.xlsx", shown.version, workbook("$2,600"));

    // Act: the refresh that is kept reads the same new content.
    const kept = versions.read(
      "conv:budget.xlsx",
      shown.version,
      workbook("$2,600"),
    );

    // Assert
    expect(kept.changed).toEqual({ Expenses: ["6:3"] });
  });

  it("keeps the versions of different files apart", () => {
    const versions = createVersionStore();
    const budget = versions.read("conv:budget.xlsx", null, workbook("$2,200"));

    const other = versions.read(
      "conv:january.csv",
      budget.version,
      workbook("$2,600"),
    );

    expect(other.changed).toEqual({});
  });
});
