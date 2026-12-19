import { render, screen, within } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { readFixtureCards } from "#/api/factory-cards/fixture-reads";
import { FIXTURE_DECLARATIONS } from "#/api/factory-cards/fixtures";
import {
  readRequest,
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
  view: {
    size: "full",
    chart: "none",
    window: "7d",
    bucket: "auto",
    headline: "latest",
    footer: "as_of",
  },
  maxRows: 5,
};

const rows = (count: number): TableCell[][] =>
  Array.from({ length: count }, (_, index) => [`repo-${index + 1}`, index]);

function tableRead({
  rowCount = 7,
  snapshotAt = "2026-12-18T13:10:00Z" as string | null,
  headline = 7 as number | null,
} = {}): MetricCardRead {
  return {
    cardId: declaration.id,
    asOf: "2026-12-19T09:00:00Z",
    result: {
      type: "table",
      columns,
      rows: rows(Math.min(rowCount, 5)),
      totalRows: rowCount,
      ...(snapshotAt && { snapshotAt }),
      headline,
      window: { label: "7d", until: "2026-12-19T09:00:00Z" },
    },
  };
}

function renderTable(size: CardSize, read: MetricCardRead = tableRead()) {
  render(
    <TableMetricCard
      declaration={declaration}
      size={size}
      title="Open PRs"
      state={{ status: "read", read }}
      testId="value"
    />,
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

afterEach(() => {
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

  it.each<CardSize>(["small", "tall"])(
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

  it("keeps the header and shows no rows when none fits", () => {
    // Arrange: a 30px box holds the 20px header but no 24px row.
    stubLayout(30);

    // Act
    renderTable("small");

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

  it("shows up to max_rows when the card has no layout to measure", () => {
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

describe("MetricCard description", () => {
  const card = {
    ...(FIXTURE_DECLARATIONS[0] as (typeof FIXTURE_DECLARATIONS)[number]),
  };
  card.display = { ...card.display, description: "all repos" };

  function renderMetric(size: CardSize) {
    const view = resolveView(card, size, { size });
    const [read] = readFixtureCards("test-factory", [readRequest(card, view)]);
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
