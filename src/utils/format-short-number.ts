const THOUSAND = 1_000;
const BILLION = 1e9;

/**
 * The one short form of a number: 12.9k, 787.5M, 2.80B. A number under a
 * thousand keeps its digits. Callers choose when to shorten; this only writes
 * the short form. `options` carries a style (percent, currency) and the
 * fraction digits a number under a thousand keeps.
 */
export function formatShortNumber(
  value: number,
  locale = "en",
  options: Intl.NumberFormatOptions = {},
): string {
  const shown = options.style === "percent" ? value * 100 : value;
  if (Math.abs(shown) < THOUSAND) {
    return new Intl.NumberFormat(locale, options).format(value);
  }
  const digits = Math.abs(shown) >= BILLION ? 2 : 1;
  return new Intl.NumberFormat(locale, {
    ...options,
    notation: "compact",
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  })
    .format(value)
    .replace(/(\d)K/g, "$1k");
}
