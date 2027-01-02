import ExcelJS from "exceljs";
import { describe, expect, it } from "vitest";
import { parseSpreadsheet } from "#/spreadsheet/parse-spreadsheet";
import { isSpreadsheetPath } from "#/spreadsheet/spreadsheet-path";

async function xlsxBytes(
  build: (workbook: ExcelJS.Workbook) => void,
): Promise<ArrayBuffer> {
  const workbook = new ExcelJS.Workbook();
  build(workbook);
  const written = new Uint8Array(
    (await workbook.xlsx.writeBuffer()) as ArrayBuffer,
  );
  return written.buffer.slice(
    written.byteOffset,
    written.byteOffset + written.byteLength,
  );
}

function csvBytes(text: string): ArrayBuffer {
  const encoded = new TextEncoder().encode(text);
  return encoded.buffer.slice(
    encoded.byteOffset,
    encoded.byteOffset + encoded.byteLength,
  );
}

describe("isSpreadsheetPath", () => {
  it("recognizes .xlsx and .csv files whatever their letter case", () => {
    expect(isSpreadsheetPath("reports/Q4-budget.xlsx")).toBe(true);
    expect(isSpreadsheetPath("EXPORT.CSV")).toBe(true);
    expect(isSpreadsheetPath("notes.md")).toBe(false);
    expect(isSpreadsheetPath("budget.xls")).toBe(false);
  });
});

describe("parseSpreadsheet with an .xlsx file", () => {
  it("shows numbers, percentages and dates the way the file formats them", async () => {
    // Arrange
    const bytes = await xlsxBytes((workbook) => {
      const sheet = workbook.addWorksheet("Expenses");
      sheet.getCell("A1").value = "Cloud hosting";
      sheet.getCell("B1").value = 48600;
      sheet.getCell("B1").numFmt = '"$"#,##0';
      sheet.getCell("C1").value = 0.08;
      sheet.getCell("C1").numFmt = "0.0%";
      sheet.getCell("D1").value = new Date(Date.UTC(2027, 0, 31));
      sheet.getCell("D1").numFmt = "mmm d, yyyy";
    });

    // Act
    const workbook = await parseSpreadsheet("Q4-budget.xlsx", bytes);

    // Assert
    const [sheet] = workbook.sheets;
    expect(sheet.name).toBe("Expenses");
    expect(sheet.rowCount).toBe(1);
    expect(sheet.columnCount).toBe(4);
    expect(sheet.cells[0][0]).toEqual({ text: "Cloud hosting" });
    expect(sheet.cells[0][1]).toEqual({ text: "$48,600", numeric: true });
    expect(sheet.cells[0][2]).toEqual({ text: "8.0%", numeric: true });
    expect(sheet.cells[0][3]).toEqual({ text: "Jan 31, 2027", numeric: true });
  });

  it("keeps a cell's formula next to the value the file stored for it", async () => {
    // Arrange
    const bytes = await xlsxBytes((workbook) => {
      const sheet = workbook.addWorksheet("Expenses");
      sheet.getCell("B3").value = 15200;
      sheet.getCell("C3").value = 16100;
      sheet.getCell("D3").value = 17300;
      sheet.getCell("E3").value = { formula: "SUM(B3:D3)", result: 48600 };
      sheet.getCell("E3").numFmt = '"$"#,##0';
    });

    // Act
    const workbook = await parseSpreadsheet("Q4-budget.xlsx", bytes);

    // Assert
    expect(workbook.sheets[0].cells[2][4]).toEqual({
      text: "$48,600",
      formula: "SUM(B3:D3)",
      numeric: true,
    });
  });

  it("shows the formula itself where the file stores no result for it", async () => {
    // Arrange: what a file looks like after a tool rewrote it without
    // calculating, which is how agents usually edit spreadsheets.
    const bytes = await xlsxBytes((workbook) => {
      const sheet = workbook.addWorksheet("Expenses");
      sheet.getCell("B3").value = 15200;
      sheet.getCell("E3").value = { formula: "SUM(B3:D3)" };
    });

    // Act
    const workbook = await parseSpreadsheet("Q4-budget.xlsx", bytes);

    // Assert
    expect(workbook.sheets[0].cells[2][4]).toEqual({
      text: "=SUM(B3:D3)",
      formula: "SUM(B3:D3)",
      unresolved: true,
    });
  });

  it("lists the sheets in the file's order and leaves out hidden ones", async () => {
    // Arrange
    const bytes = await xlsxBytes((workbook) => {
      const summary = workbook.addWorksheet("Summary");
      summary.getCell("A1").value = "Total";
      const scratch = workbook.addWorksheet("Scratch");
      scratch.state = "hidden";
      scratch.getCell("A1").value = "draft";
      const revenue = workbook.addWorksheet("Revenue");
      revenue.getCell("A1").value = "Income";
    });

    // Act
    const workbook = await parseSpreadsheet("Q4-budget.xlsx", bytes);

    // Assert
    expect(workbook.sheets.map((sheet) => sheet.name)).toEqual([
      "Summary",
      "Revenue",
    ]);
  });
});

describe("parseSpreadsheet with a .csv file", () => {
  it("reads rows and quoted values into one sheet named after the file", async () => {
    // Arrange
    const bytes = csvBytes(
      'Category,Oct,Note\r\n"Travel, customer summit",7950,\r\nOffice,6400,"said ""fine"""\r\n',
    );

    // Act
    const workbook = await parseSpreadsheet("exports/expenses.csv", bytes);

    // Assert
    expect(workbook.sheets).toHaveLength(1);
    const [sheet] = workbook.sheets;
    expect(sheet.name).toBe("expenses");
    expect(sheet.rowCount).toBe(3);
    expect(sheet.columnCount).toBe(3);
    expect(sheet.cells[1][0]).toEqual({ text: "Travel, customer summit" });
    expect(sheet.cells[1][1]).toEqual({ text: "7950", numeric: true });
    expect(sheet.cells[1][2]).toBeUndefined();
    expect(sheet.cells[2][2]).toEqual({ text: 'said "fine"' });
  });
});

describe("parseSpreadsheet with another kind of file", () => {
  it("refuses a file that is not a spreadsheet", async () => {
    await expect(
      parseSpreadsheet("notes.md", csvBytes("# notes")),
    ).rejects.toThrow();
  });
});
