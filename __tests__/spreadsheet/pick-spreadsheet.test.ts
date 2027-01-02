import { describe, expect, it } from "vitest";
import { pickSpreadsheet } from "#/spreadsheet/pick-spreadsheet";

describe("pickSpreadsheet", () => {
  it("opens the spreadsheet that just appeared in the workspace", () => {
    expect(
      pickSpreadsheet({
        paths: ["Q4-budget.xlsx", "exports/january.csv"],
        previousPaths: ["Q4-budget.xlsx"],
        current: "Q4-budget.xlsx",
      }),
    ).toBe("exports/january.csv");
  });

  it("stays on the open spreadsheet while no new one appears", () => {
    expect(
      pickSpreadsheet({
        paths: ["Q4-budget.xlsx", "exports/january.csv"],
        previousPaths: ["Q4-budget.xlsx", "exports/january.csv"],
        current: "exports/january.csv",
      }),
    ).toBe("exports/january.csv");
  });

  it("opens the first spreadsheet by name, whatever its letter case, when none was open before", () => {
    expect(
      pickSpreadsheet({
        paths: ["summary.csv", "Budget.xlsx"],
        previousPaths: null,
        current: null,
      }),
    ).toBe("Budget.xlsx");
  });

  it("moves on when the open spreadsheet no longer exists", () => {
    expect(
      pickSpreadsheet({
        paths: ["Q4-budget.xlsx"],
        previousPaths: ["Q4-budget.xlsx", "old.csv"],
        current: "old.csv",
      }),
    ).toBe("Q4-budget.xlsx");
  });

  it("opens nothing when the workspace holds no spreadsheet", () => {
    expect(
      pickSpreadsheet({ paths: [], previousPaths: null, current: null }),
    ).toBeNull();
  });
});
