/** The run budget as typed in the setup form. */
export type RunBudgetInput =
  | { kind: "empty" }
  | { kind: "valid"; value: number }
  | { kind: "invalid" };

// Plain decimal dollars with a "." separator, as stored and shown: no sign,
// exponent, thousands separator or hex. A leading "." (".025") is accepted.
const RUN_BUDGET_PATTERN = /^(?:\d+(?:\.\d+)?|\.\d+)$/;
// JavaScript writes a positive number this way below 1e-6 and from 1e21.
const EXPONENT_NOTATION = /^(\d)(?:\.(\d+))?e([+-]\d+)$/;

/**
 * A positive finite number as a plain decimal, never in exponent notation.
 *
 * It keeps the digits of JavaScript's shortest round-trip form and only moves
 * the decimal point, so `Number()` of the result is the same number.
 */
function toPlainDecimal(value: number): string {
  const text = String(value);
  const match = EXPONENT_NOTATION.exec(text);
  if (!match) return text;
  const digits = match[1] + (match[2] ?? "");
  const point = 1 + Number(match[3]);
  if (point <= 0) return `0.${"0".repeat(-point)}${digits}`;
  if (point >= digits.length) return digits + "0".repeat(point - digits.length);
  return `${digits.slice(0, point)}.${digits.slice(point)}`;
}

/** Read the form's run budget text as an amount in USD. */
export function parseRunBudgetUsd(raw: string): RunBudgetInput {
  const text = raw.trim();
  if (!text) return { kind: "empty" };
  if (!RUN_BUDGET_PATTERN.test(text)) return { kind: "invalid" };
  const value = Number(text);
  return Number.isFinite(value) && value > 0
    ? { kind: "valid", value }
    : { kind: "invalid" };
}

/**
 * The form text for a stored run budget; empty when there is none. Any
 * positive finite budget reads back through {@link parseRunBudgetUsd} as the
 * same number, so an unrelated edit saves it unchanged.
 */
export function formatRunBudgetInput(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value) && value > 0
    ? toPlainDecimal(value)
    : "";
}

/**
 * A stored run budget in US dollars with every digit it was set with, at least
 * to the cent, in the same plain decimal the form takes. Like run costs, it is
 * not localized: a locale's rounding or separators would show another amount
 * than the one to type.
 */
export function formatRunBudgetUsd(value: number): string {
  const [whole, fraction = ""] = toPlainDecimal(value).split(".");
  return `$${whole}.${fraction.padEnd(2, "0")}`;
}
