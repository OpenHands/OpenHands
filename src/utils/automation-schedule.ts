import type { AutomationSetupFrequency } from "#/api/automation-setup-types";

export type SchedulePresetKind = "daily" | "weekdays" | "weekly";

export interface PresetSchedule {
  kind: SchedulePresetKind;
  hour: number;
  minute: number;
  weekday?: number;
}

export interface CustomSchedule {
  kind: "custom";
  raw: string;
  hour?: number;
  minute?: number;
}

export type ParsedSchedule = PresetSchedule | CustomSchedule;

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

export function parseCronSchedule(
  cron: string | undefined | null,
): ParsedSchedule {
  const raw = (cron ?? "").trim();
  if (!raw) return { kind: "custom", raw: "" };

  const fields = raw.split(/\s+/);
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
  return `${minute} ${hour} ${day} ${month} *`;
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
 * stay presets. Hourly is recognized here because that parser treats
 * `0 * * * *` as custom. Everything else, including one-time dates, stays
 * a raw cron so we do not invent a date the expression does not contain.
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
  return {
    frequency: parsed.kind,
    time: formatTimeOfDay(parsed.hour, parsed.minute),
    ...(parsed.kind === "weekly"
      ? { weekday: String(parsed.weekday ?? 1) }
      : {}),
  };
}
