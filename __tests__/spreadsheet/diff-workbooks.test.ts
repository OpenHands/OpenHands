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

  it("does not count a formula that only lost its stored result", () => {
    // Arrange: a tool rewrote the file without calculating, so the total's
    // result is gone although nobody edited the total.
    const before: SpreadsheetWorkbook = {
      sheets: [
        {
          name: "Expenses",
          rowCount: 1,
          columnCount: 2,
          truncated: false,
          cells: {
            6: {
              3: { text: "$2,200", numeric: true },
              4: { text: "$13,250", formula: "SUM(B7:D7)", numeric: true },
            },
          },
        },
      ],
    };
    const after: SpreadsheetWorkbook = {
      sheets: [
        {
          name: "Expenses",
          rowCount: 1,
          columnCount: 2,
          truncated: false,
          cells: {
            6: {
              3: { text: "$2,600", numeric: true },
              4: {
                text: "=SUM(B7:D7)",
                formula: "SUM(B7:D7)",
                unresolved: true,
              },
            },
          },
        },
      ],
    };

    // Act
    const changed = diffWorkbooks(before, after);

    // Assert
    expect(changed).toEqual({ Expenses: ["6:3"] });
  });

  it("reports nothing when there is no earlier version to compare with", () => {
    expect(
      diffWorkbooks(null, workbook({ Summary: { 0: { 0: "Total" } } })),
    ).toEqual({});
  });
});
