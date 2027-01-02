import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { SpreadsheetView } from "#/components/features/spreadsheet/spreadsheet-view";
import type { SpreadsheetWorkbook } from "#/spreadsheet/types";

const WORKBOOK: SpreadsheetWorkbook = {
  sheets: [
    {
      name: "Expenses",
      rowCount: 3,
      columnCount: 5,
      truncated: false,
      cells: {
        0: { 0: { text: "Category" }, 4: { text: "Q4 total" } },
        1: {
          0: { text: "Payroll" },
          4: { text: "$550,500", formula: "SUM(B2:D2)", numeric: true },
        },
        2: {
          0: { text: "Cloud hosting" },
          4: { text: "$48,600", formula: "SUM(B3:D3)", numeric: true },
        },
      },
    },
    {
      name: "Revenue",
      rowCount: 1,
      columnCount: 1,
      truncated: false,
      cells: { 0: { 0: { text: "Income" } } },
    },
  ],
};

function renderView(
  overrides: Partial<Parameters<typeof SpreadsheetView>[0]> = {},
) {
  const props = {
    path: "reports/Q4-budget.xlsx",
    paths: ["reports/Q4-budget.xlsx"],
    onSelectPath: vi.fn(),
    workbook: WORKBOOK,
    changed: {},
    onDownload: vi.fn(),
    isDownloading: false,
    ...overrides,
  };
  render(<SpreadsheetView {...props} />);
  return props;
}

describe("SpreadsheetView", () => {
  beforeEach(() => {
    // The test environment lays nothing out; give the grid a size to draw in.
    vi.spyOn(Element.prototype, "clientWidth", "get").mockReturnValue(960);
    vi.spyOn(Element.prototype, "clientHeight", "get").mockReturnValue(480);
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("draws the sheet as a grid with column letters, row numbers and the file's values", () => {
    renderView();

    const grid = screen.getByRole("grid", { name: "Expenses" });
    expect(
      within(grid).getByRole("columnheader", { name: "E" }),
    ).toBeInTheDocument();
    expect(
      within(grid).getByRole("rowheader", { name: "3" }),
    ).toBeInTheDocument();
    expect(
      within(grid).getByRole("gridcell", { name: "$48,600" }),
    ).toBeInTheDocument();
  });

  it("shows the selected cell's name, formula and value in full", () => {
    renderView();

    fireEvent.mouseDown(screen.getByRole("gridcell", { name: "$48,600" }));

    expect(screen.getByTestId("spreadsheet-cell-name")).toHaveTextContent("E3");
    expect(screen.getByTestId("spreadsheet-cell-formula")).toHaveTextContent(
      "=SUM(B3:D3)",
    );
    expect(screen.getByTestId("spreadsheet-cell-value")).toHaveTextContent(
      "$48,600",
    );
  });

  it("says so when a formula has no result stored in the file", () => {
    renderView({
      workbook: {
        sheets: [
          {
            name: "Expenses",
            rowCount: 1,
            columnCount: 1,
            truncated: false,
            cells: {
              0: {
                0: {
                  text: "=SUM(B3:D3)",
                  formula: "SUM(B3:D3)",
                  unresolved: true,
                },
              },
            },
          },
        ],
      },
    });

    expect(
      screen.getByRole("gridcell", { name: "=SUM(B3:D3)" }),
    ).toBeInTheDocument();
    expect(screen.getByTestId("spreadsheet-cell-formula")).toHaveTextContent(
      "=SUM(B3:D3)",
    );
    expect(screen.getByTestId("spreadsheet-cell-value")).toHaveTextContent(
      "SPREADSHEET$NO_RESULT",
    );
  });

  it("moves the selected cell with the arrow keys", async () => {
    const user = userEvent.setup();
    renderView();

    screen.getByRole("grid").focus();
    await user.keyboard("{ArrowDown}{ArrowDown}{ArrowRight}{ArrowUp}");

    expect(screen.getByTestId("spreadsheet-cell-name")).toHaveTextContent("B2");
    expect(screen.getByRole("gridcell", { selected: true })).toHaveAttribute(
      "aria-colindex",
      "3",
    );
  });

  it("marks and counts the cells the agent changed", () => {
    renderView({ changed: { Expenses: ["2:4"] } });

    expect(screen.getByTestId("spreadsheet-changed-count")).toBeInTheDocument();
    expect(screen.getByRole("gridcell", { name: /\$48,600/ })).toHaveAttribute(
      "data-changed",
      "true",
    );
    expect(
      screen.getByRole("gridcell", { name: "$550,500" }),
    ).not.toHaveAttribute("data-changed");
  });

  it("steps through the cells the agent changed, sheet by sheet", async () => {
    renderView({ changed: { Expenses: ["2:4", "1:4"], Revenue: ["0:0"] } });

    await userEvent.click(screen.getByTestId("spreadsheet-next-change"));
    const first = screen.getByTestId("spreadsheet-cell-bar").textContent;
    await userEvent.click(screen.getByTestId("spreadsheet-next-change"));
    const second = screen.getByTestId("spreadsheet-cell-bar").textContent;
    await userEvent.click(screen.getByTestId("spreadsheet-next-change"));

    expect(first).toContain("E2");
    expect(second).toContain("E3");
    expect(screen.getByRole("grid", { name: "Revenue" })).toBeInTheDocument();
    expect(screen.getByTestId("spreadsheet-cell-bar")).toHaveTextContent("A1");
  });

  it("stops marking the changed cells on request, until the file changes again", async () => {
    const changed = { Expenses: ["2:4"] };
    const { rerender } = render(
      <SpreadsheetView
        path="reports/Q4-budget.xlsx"
        paths={["reports/Q4-budget.xlsx"]}
        onSelectPath={vi.fn()}
        workbook={WORKBOOK}
        changed={changed}
        onDownload={vi.fn()}
        isDownloading={false}
      />,
    );

    await userEvent.click(screen.getByTestId("spreadsheet-clear-changes"));
    const afterClearing = screen.queryByTestId("spreadsheet-changed-count");
    rerender(
      <SpreadsheetView
        path="reports/Q4-budget.xlsx"
        paths={["reports/Q4-budget.xlsx"]}
        onSelectPath={vi.fn()}
        workbook={WORKBOOK}
        changed={{ Expenses: ["1:4"] }}
        onDownload={vi.fn()}
        isDownloading={false}
      />,
    );

    expect(afterClearing).not.toBeInTheDocument();
    expect(screen.getByTestId("spreadsheet-changed-count")).toBeInTheDocument();
  });

  it("shows no change count when nothing changed", () => {
    renderView();

    expect(screen.queryByTestId("spreadsheet-changed-count")).toBeNull();
  });

  it("opens another sheet from the sheet tabs, starting at its first cell", async () => {
    const user = userEvent.setup();
    renderView();
    fireEvent.mouseDown(screen.getByRole("gridcell", { name: "$48,600" }));

    await user.click(screen.getByRole("tab", { name: "Revenue" }));

    expect(screen.getByRole("grid", { name: "Revenue" })).toBeInTheDocument();
    expect(screen.getByRole("tab", { name: "Revenue" })).toHaveAttribute(
      "aria-selected",
      "true",
    );
    expect(screen.getByTestId("spreadsheet-cell-name")).toHaveTextContent("A1");
    expect(screen.getByTestId("spreadsheet-cell-value")).toHaveTextContent(
      "Income",
    );
  });

  it("offers a picker only when the workspace holds several spreadsheets", async () => {
    const user = userEvent.setup();
    const { onSelectPath } = renderView({
      paths: ["exports/january.csv", "reports/Q4-budget.xlsx"],
    });

    await user.selectOptions(
      screen.getByTestId("spreadsheet-file-picker"),
      "exports/january.csv",
    );

    expect(onSelectPath).toHaveBeenCalledWith("exports/january.csv");
  });

  it("names the only spreadsheet without a picker", () => {
    renderView();

    expect(screen.getByTestId("spreadsheet-file-name")).toHaveTextContent(
      "Q4-budget.xlsx",
    );
    expect(screen.queryByTestId("spreadsheet-file-picker")).toBeNull();
  });

  it("downloads the file on request", async () => {
    const user = userEvent.setup();
    const { onDownload } = renderView();

    await user.click(screen.getByTestId("spreadsheet-download"));

    expect(onDownload).toHaveBeenCalledTimes(1);
  });
});
