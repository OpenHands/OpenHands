import { useLayoutEffect, useRef, useState, type CSSProperties } from "react";
import { useTranslation } from "react-i18next";
import { Link } from "react-router";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { I18nKey } from "#/i18n/declaration";
import type {
  CardSize,
  MetricCardRead,
  MetricCardReadResult,
  MetricNotation,
  TableCardDeclaration,
  TableCell,
  TableColumn,
  TableMetricResult,
  TableRowStyle,
} from "#/types/factory-cards";
import { formatMetric } from "#/utils/factory-cards/format-metric";
import { cn } from "#/utils/utils";

const DASH = "\u2014";
const LINK_CLASS = "underline underline-offset-2 hover:text-contrast";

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

/**
 * A cell's own text wins. A number is written with its column's display, and
 * a column that declares none takes only the card's notation.
 */
function cellLabel(
  cell: TableCell,
  column: TableColumn | undefined,
  notation: MetricNotation | undefined,
  locale: string,
) {
  if (typeof cell === "object" && cell !== null && "v" in cell && cell.f) {
    return cell.f;
  }
  const value = cellValue(cell);
  if (value === null || value === undefined || value === "") return DASH;
  if (typeof value === "number" && column && isNumericColumn(column)) {
    return formatMetric(
      value,
      { format: "number", notation, ...column.display },
      locale,
    );
  }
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

function numericValue(cell: TableCell) {
  const value = cellValue(cell);
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/** The column's largest value, which a full bar stands for. */
function columnMax(rows: readonly TableCell[][], index: number) {
  return Math.max(
    0,
    ...rows.map((row) => numericValue(row[index] ?? null) ?? 0),
  );
}

function BarCell({
  label,
  value,
  max,
}: {
  label: string;
  value: number | null;
  max: number;
}) {
  const share = value !== null && max > 0 ? Math.max(0, value) / max : 0;
  return (
    <div className="flex items-center justify-end gap-2">
      <span
        data-testid="table-metric-card-bar"
        role="presentation"
        className="h-1.5 min-w-0 flex-1 overflow-hidden rounded-full bg-border"
      >
        <span
          className="block h-full w-(--table-bar-share) rounded-full bg-content"
          style={{ "--table-bar-share": `${share * 100}%` } as CSSProperties}
        />
      </span>
      <span className="shrink-0">{label}</span>
    </div>
  );
}

function FlagBadge({ label }: { label: string }) {
  return (
    <span
      data-testid="table-metric-card-flag"
      className="rounded border border-dashed border-text-dim px-1 text-2xs uppercase tracking-wide text-muted"
    >
      {label}
    </span>
  );
}

function rowIsMuted(row: readonly TableCell[], index: number) {
  return index >= 0 && cellValue(row[index] ?? null) === true;
}

/** Large and full cards have room for the description on the headline line. */
export function hasInlineDescription(size: CardSize) {
  return size === "large" || size === "full";
}

/**
 * How many body rows fit the table's box, so a row is never cut off and the
 * footer counts only rows the reader can see. Null until measured (and in
 * test DOMs that have no layout), which shows every row.
 */
function useRowsThatFit(rowCount: number) {
  const boxRef = useRef<HTMLDivElement>(null);
  // Kept across renders: when no row fits there is no row left to measure.
  const rowHeightRef = useRef(0);
  const [fit, setFit] = useState<number | null>(null);
  useLayoutEffect(() => {
    const box = boxRef.current;
    if (!box || typeof ResizeObserver === "undefined") return undefined;
    const measure = () => {
      const head = box.querySelector("thead")?.getBoundingClientRect().height;
      const row = box.querySelector("tbody tr")?.getBoundingClientRect().height;
      if (row) rowHeightRef.current = row;
      if (!head || !rowHeightRef.current) {
        setFit(null);
        return;
      }
      setFit(
        Math.max(
          0,
          Math.floor((box.clientHeight - head) / rowHeightRef.current),
        ),
      );
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(box);
    return () => observer.disconnect();
  }, [rowCount]);
  return { boxRef, fit };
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
  size,
  title,
  state,
  testId,
}: {
  declaration: TableCardDeclaration;
  size: CardSize;
  title: string;
  state: TableMetricCardState;
  testId?: string;
}) {
  const { t, i18n } = useTranslation("openhands");
  // A row link can open in a new tab, so it carries the active backend like other conversation links.
  const backendScopedPath = useBackendScopedPath();
  const read = state.status === "read" ? state.read : null;
  const allowedRows =
    read && "result" in read && isTableResult(read.result)
      ? read.result.rows.length
      : 0;
  const { boxRef, fit } = useRowsThatFit(allowedRows);

  if (state.status === "loading" || !read) {
    return (
      <p
        data-testid={testId}
        className="mt-auto text-3xl font-semibold text-content"
      >
        …
      </p>
    );
  }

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
  const allColumns =
    result.columns.length > 0 ? result.columns : declaration.columns;
  const rowStyle: TableRowStyle = declaration.rowStyle ?? {};
  const indexOf = (name: string | undefined) =>
    allColumns.findIndex((column) => column.name === name);
  const barIndex = indexOf(rowStyle.barColumn);
  const flagIndex = indexOf(rowStyle.flagColumn);
  const mutedIndex = indexOf(rowStyle.mutedColumn);
  const barMax = barIndex >= 0 ? columnMax(result.rows, barIndex) : 0;
  const columns = allColumns.filter((_, index) => index !== mutedIndex);
  const visibleRows = result.rows.slice(
    0,
    Math.min(allowedRows, fit ?? allowedRows),
  );
  const totalRows = result.totalRows;
  // A table with rows keeps its header even when the card has room for none.
  const hasRows = result.rows.length > 0 && allowedRows > 0;
  // With no snapshot yet there is nothing to count or date.
  const footer = result.snapshotAt
    ? t(I18nKey.FACTORY_CARDS$TABLE_FOOTER, {
        shown: visibleRows.length.toLocaleString(i18n.language),
        total: totalRows.toLocaleString(i18n.language),
        asOf: t(I18nKey.FACTORY_CARDS$FOOTER_AS_OF, {
          time: formatAsOf(result.snapshotAt, i18n.language),
        }),
      })
    : null;
  const { description } = declaration.display;
  const hasHeadline = result.headline !== null && result.headline !== undefined;
  const descriptionInline = hasHeadline && hasInlineDescription(size);

  // A small card has room for the headline only, so it shows the row count instead of the table.
  if (size === "small") {
    return (
      <div className="mt-auto flex min-w-0 flex-col gap-1">
        {hasHeadline ? (
          <p className="flex min-w-0 items-baseline gap-2">
            <span
              data-testid={testId}
              className="shrink-0 text-3xl font-semibold text-content"
            >
              {formatMetric(
                result.headline ?? null,
                declaration.display,
                i18n.language,
              )}
            </span>
            {declaration.display.unit ? (
              <span className="min-w-0 truncate text-sm text-muted">
                {declaration.display.unit}
              </span>
            ) : null}
          </p>
        ) : null}
        <p
          data-testid="table-metric-card-count"
          className="truncate text-xs text-muted"
        >
          {result.snapshotAt
            ? t(I18nKey.FACTORY_CARDS$TABLE_ROW_COUNT, {
                total: totalRows.toLocaleString(i18n.language),
                asOf: t(I18nKey.FACTORY_CARDS$FOOTER_AS_OF, {
                  time: formatAsOf(result.snapshotAt, i18n.language),
                }),
              })
            : t(I18nKey.FACTORY_CARDS$NO_DATA)}
        </p>
      </div>
    );
  }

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
            // As in a Metric card's headline: the unit gives way only to an
            // inline description; otherwise it is cut short within the card.
            <span
              className={cn(
                "text-sm text-muted",
                descriptionInline && description
                  ? "shrink-0"
                  : "min-w-0 truncate",
              )}
            >
              {declaration.display.unit}
            </span>
          ) : null}
          {descriptionInline && description ? (
            <span
              data-testid="metric-card-description"
              className="ml-8 min-w-0 truncate text-xs text-muted"
            >
              {description}
            </span>
          ) : null}
        </div>
      ) : null}
      {!descriptionInline && description ? (
        <p
          data-testid="metric-card-description"
          className="mt-1 truncate text-xs text-muted"
        >
          {description}
        </p>
      ) : null}
      <div
        ref={boxRef}
        className="mt-3 min-h-0 flex-1 overflow-x-auto overflow-y-hidden"
      >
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
                  key={`${rowIndex}-${String(cellValue(row[0] ?? null))}`}
                  data-muted={rowIsMuted(row, mutedIndex) || undefined}
                  className={cn(
                    "border-b border-border last:border-b-0",
                    rowIsMuted(row, mutedIndex) && "text-text-dim opacity-60",
                  )}
                >
                  {columns.map((column) => {
                    const cellIndex = allColumns.indexOf(column);
                    const cell = row[cellIndex] ?? null;
                    const href = cellHref(cell);
                    const label = cellLabel(
                      cell,
                      column,
                      declaration.display.notation,
                      i18n.language,
                    );
                    return (
                      <td
                        key={column.name}
                        className={cn(
                          "truncate px-2 align-top",
                          rowStyle.compact ? "py-0.5" : "py-1.5",
                          isNumericColumn(column) && "text-right tabular-nums",
                          label === DASH && "text-text-dim",
                        )}
                        title={label}
                      >
                        {cellIndex === barIndex ? (
                          <BarCell
                            label={label}
                            value={numericValue(cell)}
                            max={barMax}
                          />
                        ) : cellIndex === flagIndex ? (
                          label === DASH ? null : (
                            <FlagBadge label={label} />
                          )
                        ) : href?.startsWith("/") ? (
                          // A path is a Canvas route, so the router adds the app's base path.
                          <Link
                            className={LINK_CLASS}
                            to={backendScopedPath(href)}
                          >
                            {label}
                          </Link>
                        ) : href ? (
                          <a
                            className={LINK_CLASS}
                            href={href}
                            target="_blank"
                            rel="noopener noreferrer"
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
            {/* A snapshot with no rows is an empty table, not missing data. */}
            {t(
              result.snapshotAt
                ? I18nKey.FACTORY_CARDS$TABLE_NO_ROWS
                : I18nKey.FACTORY_CARDS$NO_DATA,
            )}
          </p>
        )}
      </div>
      {footer ? (
        <p
          data-testid="metric-card-footer"
          className="mt-2 truncate text-right text-xs text-muted"
        >
          {footer}
        </p>
      ) : null}
    </>
  );
}
