import { ChevronRight } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type {
  MetricCardRead,
  MetricCardReadResult,
  TableCardDeclaration,
  TableCell,
  TableColumn,
  TableMetricResult,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import { cn } from "#/utils/utils";

const DASH = "\u2014";

export type TableMetricCardState =
  { status: "loading" } | { status: "read"; read: MetricCardRead };

function isTableResult(
  result: MetricCardReadResult,
): result is TableMetricResult {
  return "type" in result && result.type === "table";
}

function cellValue(cell: TableCell) {
  return typeof cell === "object" && cell !== null && "v" in cell
    ? cell.v
    : cell;
}

function cellLabel(cell: TableCell) {
  if (typeof cell === "object" && cell !== null && "v" in cell && cell.f) {
    return cell.f;
  }
  const value = cellValue(cell);
  if (value === null || value === undefined || value === "") return DASH;
  if (typeof value === "boolean") return String(value);
  return String(value);
}

function cellHref(cell: TableCell) {
  return typeof cell === "object" && cell !== null && "v" in cell
    ? (cell.href ?? null)
    : null;
}

function isNumericColumn(column: TableColumn) {
  return column.type === "number" || column.type === "integer";
}

function formatAsOf(value: string, locale: string) {
  return new Date(value).toLocaleTimeString(locale, {
    hour: "2-digit",
    minute: "2-digit",
    hourCycle: "h23",
    timeZone: "UTC",
  });
}

export function TableMetricCard({
  declaration,
  title,
  state,
  testId,
}: {
  declaration: TableCardDeclaration;
  title: string;
  state: TableMetricCardState;
  testId?: string;
}) {
  const { t, i18n } = useTranslation("openhands");

  if (state.status === "loading") {
    return (
      <p
        data-testid={testId}
        className="mt-auto text-3xl font-semibold text-content"
      >
        …
      </p>
    );
  }

  const { read } = state;
  if ("error" in read) {
    return (
      <div className="mt-auto flex flex-col gap-1">
        <p
          data-testid={testId}
          className="text-3xl font-semibold text-text-dim"
        >
          {DASH}
        </p>
        <p
          data-testid="metric-card-error"
          title={read.error.message}
          className="truncate font-mono text-xs text-muted"
        >
          {t(I18nKey.FACTORY_CARDS$ERROR, { code: read.error.code })}
        </p>
      </div>
    );
  }

  if (!isTableResult(read.result)) {
    return (
      <p data-testid="metric-card-error" className="mt-auto text-xs text-muted">
        {t(I18nKey.FACTORY_CARDS$ERROR, { code: "wrong_result_type" })}
      </p>
    );
  }

  const { result } = read;
  const columns =
    result.columns.length > 0 ? result.columns : declaration.columns;
  const visibleRows = declaration.maxRows
    ? result.rows.slice(0, declaration.maxRows)
    : result.rows;
  const totalRows = result.totalRows;
  const hasRows = visibleRows.length > 0;
  const asOf = result.snapshotAt ?? read.asOf;
  const footer = t(I18nKey.FACTORY_CARDS$TABLE_FOOTER, {
    shown: visibleRows.length.toLocaleString(i18n.language),
    total: totalRows.toLocaleString(i18n.language),
    asOf: t(I18nKey.FACTORY_CARDS$FOOTER_AS_OF, {
      time: formatAsOf(asOf, i18n.language),
    }),
  });

  return (
    <>
      {result.headline !== null && result.headline !== undefined ? (
        <div className="mt-1 flex min-w-0 items-baseline gap-2">
          <span
            data-testid={testId}
            className="shrink-0 text-3xl font-semibold text-content"
          >
            {formatMetric(result.headline, declaration.display, i18n.language)}
          </span>
          {declaration.display.unit ? (
            <span className="min-w-0 truncate text-sm text-muted">
              {declaration.display.unit}
            </span>
          ) : null}
          <ChevronRight
            aria-hidden
            className="ml-auto size-4 shrink-0 self-center text-muted"
          />
        </div>
      ) : null}
      {declaration.display.description ? (
        <p className="mt-1 truncate text-xs text-muted">
          {declaration.display.description}
        </p>
      ) : null}
      <div className="mt-3 min-h-0 flex-1 overflow-x-auto">
        {hasRows ? (
          <table
            aria-label={title}
            data-testid="table-metric-card-table"
            className="min-w-full table-fixed border-collapse text-xs text-content"
          >
            <thead>
              <tr className="border-b border-border text-left text-2xs uppercase tracking-wide text-muted">
                {columns.map((column) => (
                  <th
                    key={column.name}
                    scope="col"
                    className={cn(
                      "bg-base-secondary px-2 py-1.5 font-medium",
                      isNumericColumn(column) && "text-right",
                    )}
                  >
                    {column.title || column.name}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {visibleRows.map((row, rowIndex) => (
                <tr
                  key={`${rowIndex}-${cellLabel(row[0] ?? null)}`}
                  className="border-b border-border last:border-b-0"
                >
                  {columns.map((column, columnIndex) => {
                    const cell = row[columnIndex] ?? null;
                    const href = cellHref(cell);
                    const label = cellLabel(cell);
                    return (
                      <td
                        key={column.name}
                        className={cn(
                          "truncate px-2 py-1.5 align-top",
                          isNumericColumn(column) && "text-right tabular-nums",
                          label === DASH && "text-text-dim",
                        )}
                        title={label}
                      >
                        {href ? (
                          <a
                            className="underline underline-offset-2 hover:text-contrast"
                            href={href}
                          >
                            {label}
                          </a>
                        ) : (
                          label
                        )}
                      </td>
                    );
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <p
            data-testid="table-metric-card-empty"
            className="text-xs text-text-dim"
          >
            {t(I18nKey.FACTORY_CARDS$NO_DATA)}
          </p>
        )}
      </div>
      <p
        data-testid="metric-card-footer"
        className="mt-2 truncate text-right text-xs text-muted"
      >
        {footer}
      </p>
    </>
  );
}
