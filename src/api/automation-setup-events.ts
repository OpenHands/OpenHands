import { parseDelimitedList } from "#/utils/parse-delimited-list";

/** The agent tool and persisted drafts share the comma-separated form value. */
export function parseAutomationEventKeys(value: string): string[] {
  return parseDelimitedList(value, ",");
}

export function formatAutomationEventKeys(on: unknown): string | undefined {
  if (typeof on === "string") return on;
  if (!Array.isArray(on)) return undefined;
  return on
    .filter((key): key is string => typeof key === "string")
    .map((key) => key.trim())
    .filter(Boolean)
    .join(",");
}

export function buildAutomationEventTrigger(
  source: string,
  eventKey: string,
  filter: string,
  existing?: Record<string, unknown>,
) {
  const keys = parseAutomationEventKeys(eventKey);
  const trigger: Record<string, unknown> = {
    ...existing,
    type: "event",
    source,
    on: keys.length === 1 ? keys[0] : keys,
  };
  if (filter.trim()) trigger.filter = filter;
  return trigger;
}
