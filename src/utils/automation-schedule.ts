import type { AutomationSetupFrequency } from "#/api/automation-setup-types";

export type SchedulePresetKind = "daily" | "weekdays" | "weekly";

export interface PresetSchedule {
  kind: SchedulePresetKind;
  hour: number;
  minute: number;
  weekday?: number;
}

export interface OnceSchedule {
  kind: "once";
  hour: number;
  minute: number;
  day: number;
  month: number;
  year: number;
}

export interface CustomSchedule {
  kind: "custom";
  raw: string;
  hour?: number;
  minute?: number;
}

export type ParsedSchedule = PresetSchedule | OnceSchedule | CustomSchedule;

const SINGLE_INT = /^(\d+)$/;

function parseSingleInt(
  field: string,
  min: number,
  max: number,
): number | null {
  const match = field.match(SINGLE_INT);
  if (!match) return null;
  const value = Number(match[1]);
  if (Number.isNaN(value) || value < min || value > max) return null;
  return value;
}

/**
 * The one-time shape `onceCron` writes: the service's cron parser
 * (croniter) takes optional second and year fields after the usual five,
 * so `minute hour day month * 0 year` fires on that single date and never
 * again. Anything else with seven fields stays custom.
 */
function parseOnceCron(raw: string, fields: string[]): ParsedSchedule {
  const [
    minuteField,
    hourField,
    domField,
    monthField,
    dowField,
    secondField,
    yearField,
  ] = fields;
  const minute = parseSingleInt(minuteField, 0, 59);
  const hour = parseSingleInt(hourField, 0, 23);
  const day = parseSingleInt(domField, 1, 31);
  const month = parseSingleInt(monthField, 1, 12);
  const year = parseSingleInt(yearField, 1970, 9999);
  if (
    minute === null ||
    hour === null ||
    day === null ||
    month === null ||
    year === null ||
    dowField !== "*" ||
    secondField !== "0"
  ) {
    return { kind: "custom", raw };
  }
  // Reject dates that do not exist (30 February) instead of naming a
  // one-time schedule the service would refuse to save.
  const date = new Date(Date.UTC(year, month - 1, day));
  if (
    date.getUTCFullYear() !== year ||
    date.getUTCMonth() !== month - 1 ||
    date.getUTCDate() !== day
  ) {
    return { kind: "custom", raw };
  }
  return { kind: "once", hour, minute, day, month, year };
}

export function parseCronSchedule(
  cron: string | undefined | null,
): ParsedSchedule {
  const raw = (cron ?? "").trim();
  if (!raw) return { kind: "custom", raw: "" };

  const fields = raw.split(/\s+/);
  if (fields.length === 7) return parseOnceCron(raw, fields);
  if (fields.length !== 5) return { kind: "custom", raw };

  const [minuteField, hourField, domField, monthField, dowField] = fields;

  const minute = parseSingleInt(minuteField, 0, 59);
  const hour = parseSingleInt(hourField, 0, 23);

  if (minute === null || hour === null) {
    return { kind: "custom", raw };
  }
  if (domField !== "*" || monthField !== "*") {
    return { kind: "custom", raw, hour, minute };
  }

  if (dowField === "*" || dowField === "0-6") {
    return { kind: "daily", hour, minute };
  }
  if (dowField === "1-5") {
    return { kind: "weekdays", hour, minute };
  }
  const weekday = parseSingleInt(dowField, 0, 6);
  if (weekday !== null) {
    return { kind: "weekly", hour, minute, weekday };
  }
  return { kind: "custom", raw, hour, minute };
}

export function formatTimeOfDay(hour: number, minute: number): string {
  const hh = String(hour).padStart(2, "0");
  const mm = String(minute).padStart(2, "0");
  return `${hh}:${mm}`;
}

export function formatEventOn(on: string | string[] | undefined): string {
  if (!on) return "—";
  if (Array.isArray(on)) return on.join(", ");
  return on;
}

/** The cron a custom or unparseable schedule falls back to: daily at 09:00. */
export const DEFAULT_CUSTOM_SCHEDULE = "0 9 * * *";

const HOURLY_CRON = "0 * * * *";

/** How the setup form's schedule controls describe one cron expression. */
export interface ScheduleFormValues {
  frequency: AutomationSetupFrequency;
  /** `HH:MM`, for daily, weekdays and weekly. */
  time: string;
  /** `0`-`6` (Sunday first), for weekly. */
  weekday: string;
  /** `YYYY-MM-DDTHH:MM`, for once. */
  scheduleDateTime: string;
  /** The raw expression, for custom. */
  customSchedule: string;
}

function onceCron(scheduleDateTime: string): string {
  const match = scheduleDateTime.match(
    /^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})$/,
  );
  if (!match) return DEFAULT_CUSTOM_SCHEDULE;
  const minute = Number(match[5]);
  const hour = Number(match[4]);
  const day = Number(match[3]);
  const month = Number(match[2]);
  const year = Number(match[1]);
  // Keep the year: a plain five-field cron would fire on this date every
  // year. The service's parser (croniter) accepts second and year fields
  // after the usual five, which pins the schedule to this one date.
  return `${minute} ${hour} ${day} ${month} * 0 ${year}`;
}

function cronWeekday(weekday: string): number {
  const value = Number(weekday);
  if (!Number.isInteger(value) || value < 0 || value > 6) return 1;
  return value;
}

/** The cron expression the setup form's schedule controls describe. */
export function scheduleToCron({
  frequency,
  time,
  weekday,
  scheduleDateTime,
  customSchedule,
}: ScheduleFormValues): string {
  if (frequency === "custom") return customSchedule || DEFAULT_CUSTOM_SCHEDULE;
  if (frequency === "once") return onceCron(scheduleDateTime);
  if (frequency === "hourly") return HOURLY_CRON;

  const [hour = "9", minute = "0"] = time.split(":");
  const cronTime = `${Number(minute)} ${Number(hour)}`;
  if (frequency === "weekdays") return `${cronTime} * * 1-5`;
  if (frequency === "weekly") return `${cronTime} * * ${cronWeekday(weekday)}`;
  return `${cronTime} * * *`;
}

/**
 * Map a cron expression onto the setup form's frequency controls.
 *
 * Presets the shared parser already understands (daily, weekdays, weekly)
 * stay presets, and a year-pinned one-time cron comes back as "once" with
 * its date. Hourly is recognized here because that parser treats
 * `0 * * * *` as custom. Everything else stays a raw cron so we do not
 * invent a date the expression does not contain: in particular a legacy
 * five-field date cron is indistinguishable from an intentional yearly
 * custom schedule, so it is not reinterpreted as one-time.
 */
export function cronToScheduleFields(
  schedule: string | undefined | null,
): Pick<ScheduleFormValues, "frequency"> &
  Partial<Omit<ScheduleFormValues, "frequency">> {
  const raw = schedule?.trim() ?? "";
  if (raw === HOURLY_CRON) return { frequency: "hourly" };

  const parsed = parseCronSchedule(raw);
  if (parsed.kind === "custom") {
    return { frequency: "custom", customSchedule: parsed.raw };
  }
  if (parsed.kind === "once") {
    const month = String(parsed.month).padStart(2, "0");
    const day = String(parsed.day).padStart(2, "0");
    return {
      frequency: "once",
      scheduleDateTime: `${parsed.year}-${month}-${day}T${formatTimeOfDay(parsed.hour, parsed.minute)}`,
    };
  }
  return {
    frequency: parsed.kind,
    time: formatTimeOfDay(parsed.hour, parsed.minute),
    ...(parsed.kind === "weekly"
      ? { weekday: String(parsed.weekday ?? 1) }
      : {}),
  };
}
