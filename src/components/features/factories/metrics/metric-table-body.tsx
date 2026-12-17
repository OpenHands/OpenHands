import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { MetricTableCell, MetricTableRead } from "#/types/factory-metrics";
import { cn } from "#/utils/utils";

function cellText(cell: MetricTableCell): string {
  if (cell !== null && typeof cell === "object") {
    return cell.f ?? String(cell.v ?? "\u2014");
  }
  return cell === null ? "\u2014" : String(cell);
}

function Cell({ cell }: { cell: MetricTableCell }) {
  const href =
    cell !== null && typeof cell === "object" ? cell.href : undefined;
  if (href) {
    return (
      <a
        href={href}
        target="_blank"
        rel="noreferrer"
        className="text-link hover:underline"
      >
        {cellText(cell)}
      </a>
    );
  }
  return cellText(cell);
}

export function MetricTableBody({ read }: { read: MetricTableRead }) {
  const { t } = useTranslation();
  const total = read.total_rows ?? read.rows.length;
  return (
    <div className="mt-2 flex min-h-0 flex-1 flex-col">
      <div className="min-h-0 flex-1 overflow-auto">
        <table className="w-full text-xs">
          <thead>
            <tr className="border-b border-border-subtle text-left text-text-dim">
              {read.columns.map((column) => (
                <th
                  key={column.name}
                  scope="col"
                  className={cn(
                    "py-1.5 pr-2 font-medium",
                    column.type === "number" && "text-right",
                  )}
                >
                  {column.title ?? column.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {read.rows.map((row, r) => (
              // Rows have no identity; their position is the key.
              <tr key={r} className="border-b border-border-subtle/50">
                {row.map((cell, c) => (
                  <td
                    key={read.columns[c]?.name ?? c}
                    className={cn(
                      "py-1.5 pr-2 text-content",
                      read.columns[c]?.type === "number" &&
                        "text-right tabular-nums",
                    )}
                  >
                    <Cell cell={cell} />
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {total > read.rows.length && (
        <p className="pt-2 text-xs-plus text-text-dim">
          {t(I18nKey.FACTORY_METRICS$ROWS_SHOWN, {
            shown: read.rows.length,
            total,
          })}
        </p>
      )}
    </div>
  );
}
