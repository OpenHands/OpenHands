import { render, screen, within } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import {
  __resetActiveStoreForTests,
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import type { Backend } from "#/api/backend-registry/types";
import { BACKEND_QUERY_PARAM } from "#/api/backend-registry/url-selection";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { afterEach, describe, expect, it, vi } from "vitest";
import { readFixtureCards } from "#/api/factory-cards/fixture-reads";
import {
  FIXTURE_DECLARATIONS,
  FIXTURE_TABLE_DECLARATIONS,
} from "#/api/factory-cards/fixtures";
import {
  readRequest,
  resolveTableCardView,
  resolveView,
} from "#/components/features/factories/factory-card-options";
import { MetricCard } from "#/components/features/factories/metric-card/metric-card";
import { TableMetricCard } from "#/components/features/factories/metric-card/table-metric-card";
import { I18nKey } from "#/i18n/declaration";
import type {
  CardSize,
  MetricCardRead,
  TableCardDeclaration,
  TableCell,
  TableColumn,
} from "#/types/factory-cards";

const columns = [
  { name: "repo", title: "Repo", type: "string" as const },
  { name: "open", title: "Open", type: "integer" as const },
];

const declaration: TableCardDeclaration = {
  id: "open-prs",
  type: "table",
  query: { key: "open_prs", headlineKey: "open_pr_count" },
  display: {
    title: "Open PRs",
    description: "newest first",
    format: "number",
    unit: "PRs",
  },
  columns,
  sizes: ["small", "tall", "large", "full"],
  view: { size: "full", window: "7d" },
};

const rows = (count: number): TableCell[][] =>
  Array.from({ length: count }, (_, index) => [`repo-${index + 1}`, index]);

function tableRead({
  rowCount = 7,
  snapshotAt = "2026-12-18T13:10:00Z" as string | null,
  headline = 7 as number | null,
  shownRows = rows(Math.min(rowCount, 5)),
} = {}): MetricCardRead {
  // The service has already cut the rows to max_rows (5 here).
  return {
    cardId: declaration.id,
    placementId: declaration.id,
    asOf: "2026-12-19T09:00:00Z",
    result: {
      type: "table",
      columns,
      rows: shownRows,
      totalRows: rowCount,
      ...(snapshotAt && { snapshotAt }),
      headline,
      window: { label: "7d", until: "2026-12-19T09:00:00Z" },
    },
  };
}

function renderTable(size: CardSize, read: MetricCardRead = tableRead()) {
  render(
    <MemoryRouter basename="/canvas" initialEntries={["/canvas/factories"]}>
      <TableMetricCard
        declaration={declaration}
        size={size}
        title="Open PRs"
        state={{ status: "read", read }}
        testId="value"
      />
    </MemoryRouter>,
  );
}

function stubLayout(boxHeight: number) {
  let observed: (() => void) | undefined;
  vi.stubGlobal(
    "ResizeObserver",
    class {
      constructor(callback: () => void) {
        observed = callback;
      }

      observe() {}

      disconnect() {}
    },
  );
  vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(
    boxHeight,
  );
  vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
    function rect(this: Element) {
      const height = this.tagName === "THEAD" ? 20 : 24;
      return { height } as DOMRect;
    },
  );
  return () => observed;
}

const cloudBackend: Backend = {
  id: "prod",
  name: "Production",
  host: "https://app.all-hands.dev",
  apiKey: "bearer-key",
  kind: "cloud",
};

afterEach(() => {
  window.localStorage.clear();
  window.sessionStorage.clear();
  __resetActiveStoreForTests();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("TableMetricCard", () => {
  it.each<CardSize>(["large", "full"])(
    "puts the description on the headline line of a %s card",
    (size) => {
      // Act
      renderTable(size);

      // Assert
      const headline = screen.getByTestId("value").parentElement;
      expect(headline).not.toBeNull();
      expect(
        within(headline as HTMLElement).getByTestId("metric-card-description"),
      ).toHaveTextContent("newest first");
    },
  );

  it.each<CardSize>(["tall"])(
    "puts the description under the headline of a %s card",
    (size) => {
      // Act
      renderTable(size);

      // Assert
      const headline = screen.getByTestId("value").parentElement;
      expect(
        within(headline as HTMLElement).queryByTestId(
          "metric-card-description",
        ),
      ).toBeNull();
      expect(screen.getByTestId("metric-card-description")).toHaveTextContent(
        "newest first",
      );
    },
  );

  it("keeps the description under a table with no headline", () => {
    // Act
    renderTable("full", tableRead({ headline: null }));

    // Assert
    expect(screen.queryByTestId("value")).toBeNull();
    expect(screen.getByTestId("metric-card-description")).toHaveTextContent(
      "newest first",
    );
  });

  it("shows no footer before the first snapshot", () => {
    // Act
    renderTable("full", tableRead({ rowCount: 0, snapshotAt: null }));

    // Assert
    expect(screen.getByTestId("table-metric-card-empty")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$NO_DATA,
    );
    expect(screen.queryByTestId("metric-card-footer")).toBeNull();
  });

  it("shows the headline and row count, without the table, on a small card", () => {
    // Act
    renderTable("small");

    // Assert
    expect(screen.getByTestId("value")).toHaveTextContent("7");
    expect(screen.getByTestId("table-metric-card-count")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$TABLE_ROW_COUNT,
    );
    expect(screen.queryByTestId("table-metric-card-table")).toBeNull();
    expect(screen.queryByTestId("metric-card-description")).toBeNull();
    expect(screen.queryByTestId("metric-card-footer")).toBeNull();
  });

  it("says No data yet on a small card before the first snapshot", () => {
    // Act
    renderTable("small", tableRead({ rowCount: 0, snapshotAt: null }));

    // Assert
    expect(screen.getByTestId("table-metric-card-count")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$NO_DATA,
    );
  });

  it("keeps the header and shows no rows when none fits", () => {
    // Arrange: a 30px box holds the 20px header but no 24px row.
    stubLayout(30);

    // Act
    renderTable("tall");

    // Assert
    const table = screen.getByTestId("table-metric-card-table");
    expect(within(table).getAllByRole("columnheader")).toHaveLength(2);
    expect(within(table).getAllByRole("row")).toHaveLength(1);
  });

  it("shows only the rows that fit the card, and counts only those", () => {
    // Arrange: a 100px box, a 20px header and 24px rows hold 3 rows.
    let observed: (() => void) | undefined;
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(callback: () => void) {
          observed = callback;
        }

        observe() {}

        disconnect() {}
      },
    );
    vi.spyOn(HTMLElement.prototype, "clientHeight", "get").mockReturnValue(100);
    vi.spyOn(Element.prototype, "getBoundingClientRect").mockImplementation(
      function rect(this: Element) {
        const height = this.tagName === "THEAD" ? 20 : 24;
        return { height } as DOMRect;
      },
    );

    // Act
    renderTable("large");

    // Assert
    expect(observed).toBeDefined();
    expect(
      within(screen.getByTestId("table-metric-card-table"))
        .getAllByRole("row")
        .slice(1),
    ).toHaveLength(3);
    expect(screen.getByTestId("metric-card-footer")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$TABLE_FOOTER,
    );
  });

  it("shows every row the service returned when the card has no layout to measure", () => {
    // Act
    renderTable("full");

    // Assert
    expect(
      within(screen.getByTestId("table-metric-card-table"))
        .getAllByRole("row")
        .slice(1),
    ).toHaveLength(5);
  });
});

describe("TableMetricCard states and links", () => {
  it("shows the read error with no rows or footer", () => {
    // Act
    renderTable("full", {
      cardId: declaration.id,
      placementId: declaration.id,
      asOf: "2026-12-19T09:00:00Z",
      error: { code: "snapshot_invalid", message: "Columns changed" },
    });

    // Assert
    expect(screen.getByTestId("metric-card-error")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$ERROR,
    );
    expect(screen.queryByTestId("table-metric-card-table")).toBeNull();
    expect(screen.queryByTestId("metric-card-footer")).toBeNull();
  });

  it("says No rows for a snapshot with no rows, and keeps its headline", () => {
    // Act
    renderTable("full", tableRead({ rowCount: 0, headline: 0 }));

    // Assert
    expect(screen.getByTestId("table-metric-card-empty")).toHaveTextContent(
      I18nKey.FACTORY_CARDS$TABLE_NO_ROWS,
    );
    expect(screen.getByTestId("value")).toHaveTextContent("0");
    expect(screen.getByTestId("metric-card-footer")).toBeInTheDocument();
  });

  it("draws no link mark, because a table card has no link", () => {
    // Act
    renderTable("full");

    // Assert
    const headline = screen.getByTestId("value").parentElement as HTMLElement;
    expect(headline.querySelector("svg")).toBeNull();
  });

  it("pins the active backend onto a path link, as other conversation links do", () => {
    // Arrange
    setRegisteredBackends([cloudBackend]);
    setActiveSelection({ backendId: cloudBackend.id, orgId: "org-3" });

    // Act
    render(
      <ActiveBackendProvider>
        <MemoryRouter basename="/canvas" initialEntries={["/canvas/factories"]}>
          <TableMetricCard
            declaration={declaration}
            size="full"
            title="Open PRs"
            state={{
              status: "read",
              read: tableRead({
                rowCount: 1,
                shownRows: [
                  [{ v: "a0a1e8f", href: "/conversations/a0a1e8f" }, 1],
                ],
              }),
            }}
            testId="value"
          />
        </MemoryRouter>
      </ActiveBackendProvider>,
    );

    // Assert
    expect(screen.getByRole("link", { name: "a0a1e8f" })).toHaveAttribute(
      "href",
      `/canvas/conversations/a0a1e8f?${BACKEND_QUERY_PARAM}=prod&org=org-3`,
    );
  });

  it("opens a path inside Canvas and an https link in a new tab", () => {
    // Act
    renderTable(
      "full",
      tableRead({
        rowCount: 2,
        shownRows: [
          [{ v: "a0a1e8f", href: "/conversations/a0a1e8f" }, 1],
          [{ v: "docs", href: "https://example.com/docs" }, 2],
        ],
      }),
    );

    // Assert
    expect(
      screen.getByRole("link", { name: "a0a1e8f" }).getAttribute("href"),
    ).toMatch(/^\/canvas\/conversations\/a0a1e8f(\?|$)/);
    const external = screen.getByRole("link", { name: "docs" });
    expect(external).toHaveAttribute("target", "_blank");
    expect(external).toHaveAttribute("rel", "noopener noreferrer");
  });
});

function renderSampleTable(
  id: string,
  overrides: Partial<TableCardDeclaration> = {},
) {
  const found = FIXTURE_TABLE_DECLARATIONS.find((entry) => entry.id === id);
  if (!found) throw new Error(`No sample table ${id}`);
  const sample = { ...found, ...overrides };
  const view = resolveTableCardView(sample, "tall", undefined);
  const [read] = readFixtureCards("test-factory", [
    readRequest(sample, view, sample.id),
  ]);
  render(
    <MemoryRouter basename="/canvas" initialEntries={["/canvas/factories"]}>
      <TableMetricCard
        declaration={sample}
        size="tall"
        title={sample.display.title}
        state={{ status: "read", read: read as MetricCardRead }}
        testId="value"
      />
    </MemoryRouter>,
  );
}

const barWidths = () =>
  screen
    .getAllByTestId("table-metric-card-bar")
    .map((bar) =>
      (bar.firstElementChild as HTMLElement).style.getPropertyValue(
        "--table-bar-share",
      ),
    );

describe("TableMetricCard number cells", () => {
  const usageColumns: TableColumn[] = [
    { name: "member", title: "Member", type: "string" },
    { name: "tokens", title: "Tokens", type: "integer" },
    {
      name: "cost",
      title: "Cost",
      type: "number",
      display: { format: "currency", currency: "USD" },
    },
    {
      name: "calls",
      title: "Calls",
      type: "integer",
      display: { notation: "standard" },
    },
  ];
  const usageRead = (usageRows: TableCell[][]): MetricCardRead => ({
    ...tableRead(),
    result: {
      type: "table",
      columns: usageColumns,
      rows: usageRows,
      totalRows: usageRows.length,
      snapshotAt: "2026-12-18T13:10:00Z",
      headline: null,
      window: { label: "7d", until: "2026-12-19T09:00:00Z" },
    },
  });
  const renderUsage = (
    usageRows: TableCell[][],
    display: TableCardDeclaration["display"] = declaration.display,
  ) =>
    render(
      <MemoryRouter basename="/canvas" initialEntries={["/canvas/factories"]}>
        <TableMetricCard
          declaration={{ ...declaration, display, columns: usageColumns }}
          size="full"
          title={display.title}
          state={{ status: "read", read: usageRead(usageRows) }}
        />
      </MemoryRouter>,
    );

  it("writes a large number short, a currency with its cents, and a column's standard notation in full", () => {
    // Act
    renderUsage([["ada", 787_454_899, 0, 12_345]]);

    // Assert
    const row = screen.getByText("ada").closest("tr") as HTMLElement;
    expect(
      within(row)
        .getAllByRole("cell")
        .map((cell) => cell.textContent),
    ).toEqual(["ada", "787.5M", "$0.00", "12,345"]);
  });

  it("takes the card's notation for a column that declares none", () => {
    // Act
    renderUsage([["ada", 4_321, 0.5, 12_345]], {
      ...declaration.display,
      notation: "compact",
    });

    // Assert
    const row = screen.getByText("ada").closest("tr") as HTMLElement;
    expect(within(row).getByText("4.3k")).toBeInTheDocument();
    expect(within(row).getByText("12,345")).toBeInTheDocument();
  });

  it("keeps the display text a cell sends", () => {
    // Act
    renderUsage([["ada", { v: 787_454_899, f: "about 790M" }, 0, 1]]);

    // Assert
    expect(screen.getByText("about 790M")).toBeInTheDocument();
  });
});

describe("TableMetricCard compact rows", () => {
  it("scales each bar to the column's largest value, largest row first", () => {
    // Act
    renderSampleTable("sample:spend-by-worker-type");

    // Assert
    const widths = barWidths();
    expect(widths).toHaveLength(5);
    expect(widths[0]).toBe("100%");
    expect(parseFloat(widths[4])).toBeCloseTo((2.0 / 13.8) * 100, 2);
    expect(widths.map(parseFloat)).toEqual(
      [...widths.map(parseFloat)].sort((a, b) => b - a),
    );
  });

  it("flags only the rows with a flag value and mutes only the muted row", () => {
    // Act
    renderSampleTable("sample:spend-by-worker-type");

    // Assert
    expect(screen.getAllByTestId("table-metric-card-flag")).toHaveLength(1);
    const rows = screen.getAllByRole("row").slice(1);
    const glm = rows.find((row) => row.textContent?.includes("glm"));
    expect(glm).toHaveAttribute("data-muted", "true");
    expect(
      within(glm as HTMLElement).getByTestId("table-metric-card-flag"),
    ).toHaveTextContent("watch");
    expect(rows.filter((row) => row.hasAttribute("data-muted"))).toHaveLength(
      1,
    );
  });

  it("shows the muted column to nobody", () => {
    // Act
    renderSampleTable("sample:spend-by-worker-type");

    // Assert
    expect(
      screen.getAllByRole("columnheader").map((header) => header.textContent),
    ).toEqual(["Source", "Tokens", "Flag"]);
  });

  it("draws the Duration by stage bars with no flag or muted row", () => {
    // Act
    renderSampleTable("sample:duration-by-stage");

    // Assert
    expect(barWidths()[1]).toBe("100%");
    expect(screen.queryByTestId("table-metric-card-flag")).toBeNull();
    expect(
      screen.getAllByRole("row").some((row) => row.hasAttribute("data-muted")),
    ).toBe(false);
  });

  it("ignores a column name the table does not have", () => {
    // Act
    renderSampleTable("sample:duration-by-stage", {
      rowStyle: { barColumn: "missing", flagColumn: "missing" },
    });

    // Assert
    expect(screen.queryByTestId("table-metric-card-bar")).toBeNull();
    expect(
      within(screen.getByTestId("table-metric-card-table")).getByText("36.3m"),
    ).toBeInTheDocument();
  });
});

describe("MetricCard description", () => {
  const card = {
    ...(FIXTURE_DECLARATIONS[0] as (typeof FIXTURE_DECLARATIONS)[number]),
  };
  card.display = { ...card.display, description: "all repos" };

  function renderMetric(size: CardSize) {
    const view = resolveView(card, size, { size });
    const [read] = readFixtureCards("test-factory", [
      readRequest(card, view, card.id),
    ]);
    render(
      <MetricCard
        declaration={card}
        view={view}
        title={card.display.title}
        state={{ status: "read", read: read as MetricCardRead }}
        testId="value"
      />,
    );
  }

  it("sits on the headline line of a large card", () => {
    // Act
    renderMetric("large");

    // Assert
    const headline = screen.getByTestId("value").parentElement;
    expect(
      within(headline as HTMLElement).getByTestId("metric-card-description"),
    ).toHaveTextContent("all repos");
  });

  it("sits under the headline of a small card", () => {
    // Act
    renderMetric("small");

    // Assert
    const headline = screen.getByTestId("value").parentElement;
    expect(
      within(headline as HTMLElement).queryByTestId("metric-card-description"),
    ).toBeNull();
    expect(screen.getByTestId("metric-card-description")).toHaveTextContent(
      "all repos",
    );
  });
});
