const LETTERS = 26;
const CODE_OF_A = 65;

/** A zero-based column index as spreadsheet letters: 0 → A, 26 → AA. */
export function columnLabel(columnIndex: number): string {
  let label = "";
  for (let rest = columnIndex; rest >= 0; rest = Math.floor(rest / LETTERS) - 1)
    label = String.fromCharCode(CODE_OF_A + (rest % LETTERS)) + label;
  return label;
}

/** A cell's name from its zero-based row and column: (2, 4) → E3. */
export function cellName(rowIndex: number, columnIndex: number): string {
  return `${columnLabel(columnIndex)}${rowIndex + 1}`;
}

/** The key a cell has in a list of changed cells. */
export function cellKey(rowIndex: number, columnIndex: number): string {
  return `${rowIndex}:${columnIndex}`;
}
