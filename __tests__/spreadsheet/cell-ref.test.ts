import { describe, expect, it } from "vitest";
import { cellName, columnLabel } from "#/spreadsheet/cell-ref";

describe("spreadsheet cell references", () => {
  it("labels columns with letters, continuing with two letters after Z", () => {
    expect([0, 1, 25, 26, 27, 701, 702].map(columnLabel)).toEqual([
      "A",
      "B",
      "Z",
      "AA",
      "AB",
      "ZZ",
      "AAA",
    ]);
  });

  it("names a cell by its column letter and its row number", () => {
    expect(cellName(2, 4)).toBe("E3");
  });
});
