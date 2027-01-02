import { describe, expect, it } from "vitest";
import { diffWorkbooks } from "#/spreadsheet/diff-workbooks";
import type { SpreadsheetWorkbook } from "#/spreadsheet/types";

function workbook(
  sheets: Record<string, Record<number, Record<number, string>>>,
): SpreadsheetWorkbook {
  return {
    sheets: Object.entries(sheets).map(([name, rows]) => ({
      name,
      rowCount: 10,
      columnCount: 10,
      truncated: false,
      cells: Object.fromEntries(
        Object.entries(rows).map(([row, columns]) => [
          row,
          Object.fromEntries(
            Object.entries(columns).map(([column, text]) => [column, { text }]),
          ),
        ]),
      ),
    })),
  };
}

describe("diffWorkbooks", () => {
  it("reports cells whose value changed, appeared or disappeared, per sheet", () => {
    // Arrange
    const before = workbook({
      Expenses: { 2: { 4: "$31,300", 5: "$45,000" }, 3: { 1: "$22,000" } },
      Summary: { 0: { 0: "Total" } },
    });
    const after = workbook({
      Expenses: { 2: { 4: "$48,600", 5: "$45,000" }, 7: { 4: "$738,870" } },
      Summary: { 0: { 0: "Total" } },
    });

    // Act
    const changed = diffWorkbooks(before, after);

    // Assert
    expect(changed).toEqual({ Expenses: ["2:4", "3:1", "7:4"] });
  });

  it("counts every cell of a sheet the earlier version did not have", () => {
    // Arrange
    const before = workbook({ Summary: { 0: { 0: "Total" } } });
    const after = workbook({
      Summary: { 0: { 0: "Total" } },
      Notes: { 0: { 0: "Checked" }, 1: { 0: "Fixed" } },
    });

    // Act
    const changed = diffWorkbooks(before, after);

    // Assert
    expect(changed).toEqual({ Notes: ["0:0", "1:0"] });
  });

  it("reports nothing when there is no earlier version to compare with", () => {
    expect(
      diffWorkbooks(null, workbook({ Summary: { 0: { 0: "Total" } } })),
    ).toEqual({});
  });
});
