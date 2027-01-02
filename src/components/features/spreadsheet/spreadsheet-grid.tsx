import { useVirtualizer } from "@tanstack/react-virtual";
import {
  type CSSProperties,
  type KeyboardEvent,
  useEffect,
  useId,
  useRef,
} from "react";
import { cellKey, columnLabel } from "#/spreadsheet/cell-ref";
import type { SpreadsheetSheet } from "#/spreadsheet/types";
import { cn } from "#/utils/utils";

export interface CellPosition {
  row: number;
  column: number;
}

interface SpreadsheetGridProps {
  sheet: SpreadsheetSheet;
  /** The changed cells of this sheet, as `cellKey` values. */
  changed: ReadonlySet<string>;
  /** What a changed cell is called, for readers who cannot see its color. */
  changedLabel: string;
  selected: CellPosition;
  onSelect: (cell: CellPosition) => void;
  label: string;
}

const ROW_HEIGHT = 28;
const COLUMN_WIDTH = 128;
const ROW_HEADER_WIDTH = 48;
// A sheet is drawn with empty rows and columns past its content, as
// spreadsheets are.
const MIN_ROWS = 30;
const MIN_COLUMNS = 12;
const PAGE_ROWS = 10;
// The size assumed until the panel has been measured.
const INITIAL_RECT = { width: 960, height: 480 };

const px = (value: number) => `${value}px`;

const clamp = (value: number, max: number) => Math.min(Math.max(value, 0), max);

/**
 * A read-only spreadsheet grid: column letters, row numbers, and only the
 * cells in view drawn. Arrow keys, Page Up/Down, Home and End move the
 * selected cell.
 */
export function SpreadsheetGrid({
  sheet,
  changed,
  changedLabel,
  selected,
  onSelect,
  label,
}: SpreadsheetGridProps) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const gridId = useId();
  const rowCount = Math.max(sheet.rowCount, MIN_ROWS);
  const columnCount = Math.max(sheet.columnCount, MIN_COLUMNS);

  // The header row and the row-number column sit in the padding, so a cell
  // scrolled into view is never left underneath them.
  const rows = useVirtualizer({
    count: rowCount,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => ROW_HEIGHT,
    overscan: 8,
    paddingStart: ROW_HEIGHT,
    scrollPaddingStart: ROW_HEIGHT,
    initialRect: INITIAL_RECT,
  });
  const columns = useVirtualizer({
    horizontal: true,
    count: columnCount,
    getScrollElement: () => scrollRef.current,
    estimateSize: () => COLUMN_WIDTH,
    overscan: 3,
    paddingStart: ROW_HEADER_WIDTH,
    scrollPaddingStart: ROW_HEADER_WIDTH,
    initialRect: INITIAL_RECT,
  });

  // A cell that is selected from outside the grid ("Show next change") is
  // brought into view like one reached with the keyboard.
  const { row: selectedRow, column: selectedColumn } = selected;
  useEffect(() => {
    rows.scrollToIndex(selectedRow);
    columns.scrollToIndex(selectedColumn);
  }, [rows, columns, selectedRow, selectedColumn]);

  const moveTo = (row: number, column: number) => {
    const next = {
      row: clamp(row, rowCount - 1),
      column: clamp(column, columnCount - 1),
    };
    onSelect(next);
    rows.scrollToIndex(next.row);
    columns.scrollToIndex(next.column);
  };

  const handleKeyDown = (event: KeyboardEvent<HTMLDivElement>) => {
    const { row, column } = selected;
    const toFirstCell = event.ctrlKey || event.metaKey;
    const moves: Record<string, [number, number]> = {
      ArrowUp: [row - 1, column],
      ArrowDown: [row + 1, column],
      ArrowLeft: [row, column - 1],
      ArrowRight: [row, column + 1],
      PageUp: [row - PAGE_ROWS, column],
      PageDown: [row + PAGE_ROWS, column],
      Home: [toFirstCell ? 0 : row, 0],
      End: [row, sheet.columnCount - 1],
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    moveTo(move[0], move[1]);
  };

  const cellId = (row: number, column: number) => `${gridId}-${row}-${column}`;

  return (
    <div
      ref={scrollRef}
      role="grid"
      // The grid is one tab stop; arrow keys move inside it.
      tabIndex={0}
      aria-label={label}
      aria-readonly="true"
      aria-rowcount={rowCount + 1}
      aria-colcount={columnCount + 1}
      aria-activedescendant={cellId(selected.row, selected.column)}
      onKeyDown={handleKeyDown}
      data-testid="spreadsheet-grid"
      // Focus shows on the selected cell, which is where the keyboard acts.
      className="group absolute inset-0 overflow-auto bg-surface text-xs text-contrast outline-none"
    >
      <div
        className="relative h-(--grid-height) w-(--grid-width)"
        style={
          {
            "--grid-height": px(rows.getTotalSize()),
            "--grid-width": px(columns.getTotalSize()),
          } as CSSProperties
        }
      >
        <div
          role="row"
          aria-rowindex={1}
          className="sticky top-0 z-20 h-7 w-full"
        >
          <div
            role="columnheader"
            aria-colindex={1}
            className="sticky left-0 z-30 h-7 w-12 border-b border-r border-border bg-surface-raised"
          />
          {columns.getVirtualItems().map((column) => (
            <div
              key={column.key}
              role="columnheader"
              aria-colindex={column.index + 2}
              className="absolute top-0 left-(--cell-left) flex h-7 w-(--cell-width) items-center justify-center border-b border-r border-border bg-surface-raised text-muted"
              style={
                {
                  "--cell-left": px(column.start),
                  "--cell-width": px(column.size),
                } as CSSProperties
              }
            >
              {columnLabel(column.index)}
            </div>
          ))}
        </div>

        {rows.getVirtualItems().map((row) => (
          <div
            key={row.key}
            role="row"
            aria-rowindex={row.index + 2}
            className="absolute top-(--row-top) left-0 h-7 w-full"
            style={{ "--row-top": px(row.start) } as CSSProperties}
          >
            <div
              role="rowheader"
              className="sticky left-0 z-10 flex h-7 w-12 items-center justify-center border-b border-r border-border bg-surface-raised text-muted"
            >
              {row.index + 1}
            </div>
            {columns.getVirtualItems().map((column) => {
              const cell = sheet.cells[row.index]?.[column.index];
              const isSelected =
                row.index === selected.row && column.index === selected.column;
              const isChanged = changed.has(cellKey(row.index, column.index));
              return (
                <div
                  key={column.key}
                  id={cellId(row.index, column.index)}
                  role="gridcell"
                  // Reached with the arrow keys, through the grid's own focus.
                  tabIndex={-1}
                  aria-colindex={column.index + 2}
                  aria-selected={isSelected}
                  data-changed={isChanged || undefined}
                  onMouseDown={() =>
                    onSelect({ row: row.index, column: column.index })
                  }
                  className={cn(
                    "absolute top-0 left-(--cell-left) h-7 w-(--cell-width) cursor-cell truncate border-b border-r border-border-subtle px-2 leading-7",
                    cell?.numeric && "text-right tabular-nums",
                    cell?.unresolved && "text-muted",
                    isChanged && "bg-warning-soft text-warning-soft-foreground",
                    isSelected &&
                      "z-1 outline-2 -outline-offset-2 outline-border group-focus:outline-focus",
                  )}
                  style={
                    {
                      "--cell-left": px(column.start),
                      "--cell-width": px(column.size),
                    } as CSSProperties
                  }
                >
                  {cell?.text}
                  {isChanged ? (
                    <span className="sr-only">{changedLabel}</span>
                  ) : null}
                </div>
              );
            })}
          </div>
        ))}
      </div>
    </div>
  );
}
