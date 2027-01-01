export function parseDelimitedList(
  value: string,
  delimiter: string | RegExp,
): string[] {
  return [
    ...new Set(
      value
        .split(delimiter)
        .map((entry) => entry.trim())
        .filter(Boolean),
    ),
  ];
}
