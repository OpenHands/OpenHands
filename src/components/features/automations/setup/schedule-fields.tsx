import { ChevronDown, Globe2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import type {
  AutomationSetupField,
  AutomationSetupFrequency,
} from "#/api/automation-setup-types";
import { I18nKey } from "#/i18n/declaration";
import { describeSchedule } from "#/utils/automation-trigger-description";
import {
  formControlBorderClassName,
  formControlFieldClassName,
  formControlRadiusClassName,
  formControlSurfaceClassName,
  formControlTransitionClassName,
} from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";
import { streamingHighlightClassName } from "./setup-field";

export type Frequency = AutomationSetupFrequency;

export const FREQUENCIES = [
  "once",
  "hourly",
  "daily",
  "weekdays",
  "weekly",
  "custom",
] as const satisfies readonly Frequency[];
export const TIMEZONE_OPTIONS = [
  "America/New_York",
  "America/Chicago",
  "America/Denver",
  "America/Los_Angeles",
  "America/Sao_Paulo",
  "Europe/London",
  "Europe/Paris",
  "Europe/Berlin",
  "Asia/Tokyo",
  "Asia/Shanghai",
  "Asia/Kolkata",
  "Australia/Sydney",
  "UTC",
] as const;

export function defaultScheduleDateTimeLocal(): string {
  const date = new Date();
  date.setSeconds(0, 0);
  date.setMinutes(0);
  date.setHours(date.getHours() + 1);
  const month = String(date.getMonth() + 1).padStart(2, "0");
  const day = String(date.getDate()).padStart(2, "0");
  const hour = String(date.getHours()).padStart(2, "0");
  const minute = String(date.getMinutes()).padStart(2, "0");
  return `${date.getFullYear()}-${month}-${day}T${hour}:${minute}`;
}

function frequencyLabelKey(frequency: Frequency): I18nKey {
  switch (frequency) {
    case "once":
      return I18nKey.AUTOMATION_SETUP$FREQUENCY_ONCE;
    case "hourly":
      return I18nKey.AUTOMATION_SETUP$FREQUENCY_HOURLY;
    case "daily":
      return I18nKey.AUTOMATIONS$FREQUENCY_DAILY;
    case "weekdays":
      return I18nKey.AUTOMATION_SETUP$FREQUENCY_WEEKDAYS;
    case "weekly":
      return I18nKey.AUTOMATION_SETUP$FREQUENCY_WEEKLY;
    case "custom":
      return I18nKey.AUTOMATION_SETUP$TYPE_CUSTOM;
  }
}

function frequencyTabClassName(selected: boolean) {
  return cn(
    "inline-flex h-8 shrink-0 items-center rounded-md px-1.5 text-sm",
    formControlTransitionClassName,
    selected
      ? cn(
          formControlBorderClassName,
          formControlSurfaceClassName,
          "border-interactive-hover text-content",
        )
      : "border border-transparent text-muted hover:text-content",
  );
}

const WEEKDAY_KEYS: I18nKey[] = [
  I18nKey.AUTOMATIONS$WEEKDAY_SUN,
  I18nKey.AUTOMATIONS$WEEKDAY_MON,
  I18nKey.AUTOMATIONS$WEEKDAY_TUE,
  I18nKey.AUTOMATIONS$WEEKDAY_WED,
  I18nKey.AUTOMATIONS$WEEKDAY_THU,
  I18nKey.AUTOMATIONS$WEEKDAY_FRI,
  I18nKey.AUTOMATIONS$WEEKDAY_SAT,
];

export function ScheduleFields({
  frequency,
  time,
  weekday,
  scheduleDateTime,
  timezone,
  customSchedule,
  updatedSuffixes = {},
  streamingField = null,
  frequencies = FREQUENCIES,
  timezoneOptions = TIMEZONE_OPTIONS,
  showTimezone = true,
  scheduleFieldName,
  timezoneFieldName,
  scheduleErrorId,
  timezoneErrorId,
  setFrequency,
  setTime,
  setWeekday,
  setScheduleDateTime,
  setTimezone,
  setCustomSchedule,
}: {
  frequency: Frequency;
  time: string;
  weekday: string;
  scheduleDateTime: string;
  timezone: string;
  customSchedule: string;
  updatedSuffixes?: Partial<
    Record<
      "frequency" | "time" | "scheduleDateTime" | "timezone" | "customSchedule",
      string | undefined
    >
  >;
  streamingField?: AutomationSetupField | null;
  /** The frequency tabs to offer, in order. Defaults to every frequency. */
  frequencies?: readonly Frequency[];
  /**
   * The timezones to offer. Defaults to a short common list; the current
   * value is always kept selectable.
   */
  timezoneOptions?: readonly string[];
  /** False when the schedule has no timezone to set. */
  showTimezone?: boolean;
  /** Manifest field identities and error descriptions, when used by template setup. */
  scheduleFieldName?: string;
  timezoneFieldName?: string;
  scheduleErrorId?: string;
  timezoneErrorId?: string;
  setFrequency: (value: Frequency) => void;
  setTime: (value: string) => void;
  setWeekday: (value: string) => void;
  setScheduleDateTime: (value: string) => void;
  setTimezone: (value: string) => void;
  setCustomSchedule: (value: string) => void;
}) {
  const { t, i18n } = useTranslation("openhands");
  // The detail page and list card word this cron the same way. A cron with
  // no plainer wording falls back to itself, which the input already shows.
  const describedCustomSchedule =
    frequency === "custom"
      ? describeSchedule(
          { type: "cron", schedule: customSchedule },
          t,
          i18n.language,
        )
      : null;
  const customSchedulePreview =
    describedCustomSchedule !== customSchedule.trim()
      ? describedCustomSchedule
      : null;
  const atUpdatedSuffix =
    updatedSuffixes.time ??
    updatedSuffixes.scheduleDateTime ??
    updatedSuffixes.timezone;
  const showTime =
    frequency === "daily" || frequency === "weekdays" || frequency === "weekly";
  const timezoneChoices = timezoneOptions.includes(timezone)
    ? timezoneOptions
    : [timezone, ...timezoneOptions];

  return (
    <section className="flex flex-col gap-2.5">
      {/* Both rows wrap rather than scroll: the tabs drop under the label,
          and the time, day and timezone controls drop onto their own lines. */}
      <div className="flex min-w-0 flex-wrap items-center gap-2">
        <span className="flex shrink-0 items-center gap-2 text-sm">
          <span>{t(I18nKey.AUTOMATION_SETUP$FREQUENCY)}</span>
          {updatedSuffixes.frequency && (
            <span className="text-xs font-normal text-muted">
              {updatedSuffixes.frequency}
            </span>
          )}
        </span>
        <div
          role="radiogroup"
          aria-label={t(I18nKey.AUTOMATION_SETUP$FREQUENCY)}
          className={cn(
            formControlRadiusClassName,
            "inline-flex min-h-9 max-w-full min-w-0 flex-wrap items-center gap-0.5 bg-surface-raised p-0.5",
            streamingHighlightClassName(streamingField === "frequency"),
          )}
        >
          {frequencies.map((item) => (
            <button
              key={item}
              type="button"
              role="radio"
              data-testid={`automation-setup-frequency-${item}`}
              aria-checked={frequency === item}
              data-setup-field={
                frequency === "hourly" && item === frequency
                  ? scheduleFieldName
                  : undefined
              }
              aria-invalid={
                frequency === "hourly" && item === frequency && scheduleErrorId
                  ? true
                  : undefined
              }
              aria-describedby={
                frequency === "hourly" && item === frequency
                  ? scheduleErrorId
                  : undefined
              }
              onClick={() => setFrequency(item)}
              className={frequencyTabClassName(frequency === item)}
            >
              {t(frequencyLabelKey(item))}
            </button>
          ))}
        </div>
      </div>
      <div
        data-testid="automation-setup-at-row"
        className="automation-setup-schedule-row flex w-full min-w-0 flex-wrap items-center gap-x-4 gap-y-2.5"
      >
        {frequency === "custom" ? (
          <label className="flex min-w-0 max-w-full items-center gap-2.5">
            <span className="shrink-0 text-sm text-content">
              {t(I18nKey.AUTOMATION_SETUP$TYPE_CUSTOM)}
            </span>
            <input
              data-testid="automation-setup-custom-schedule"
              data-setup-field={scheduleFieldName}
              aria-invalid={scheduleErrorId ? true : undefined}
              aria-describedby={scheduleErrorId}
              value={customSchedule}
              onChange={(event) => setCustomSchedule(event.target.value)}
              className={cn(
                formControlFieldClassName,
                "w-(--automation-setup-cron-width) min-w-0 max-w-full",
              )}
            />
          </label>
        ) : null}
        {frequency === "once" ? (
          <div className="flex min-w-0 max-w-full items-center gap-2.5">
            <span className="shrink-0 text-sm text-content">
              {t(I18nKey.AUTOMATION_SETUP$AT)}
            </span>
            <input
              aria-label={t(I18nKey.AUTOMATION_SETUP$AT)}
              data-testid="automation-setup-datetime"
              data-setup-field={scheduleFieldName}
              aria-invalid={scheduleErrorId ? true : undefined}
              aria-describedby={scheduleErrorId}
              type="datetime-local"
              value={scheduleDateTime || defaultScheduleDateTimeLocal()}
              onChange={(event) => setScheduleDateTime(event.target.value)}
              className={cn(
                formControlFieldClassName,
                "w-(--automation-setup-datetime-width) min-w-0 max-w-full",
              )}
            />
          </div>
        ) : null}
        {/* Weekly reads "Friday at 5:00 PM", so the day comes first. */}
        {frequency === "weekly" ? (
          <div
            className={cn(
              "relative w-fit shrink-0",
              streamingHighlightClassName(streamingField === "weekday"),
            )}
          >
            <select
              aria-label={t(I18nKey.AUTOMATIONS$WEEKDAY)}
              data-testid="automation-setup-weekday"
              value={weekday}
              onChange={(event) => setWeekday(event.target.value)}
              className={cn(
                formControlFieldClassName,
                "w-auto appearance-none pr-8",
              )}
            >
              {WEEKDAY_KEYS.map((key, index) => (
                <option key={key} value={String(index)}>
                  {t(key)}
                </option>
              ))}
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 text-muted"
              aria-hidden
            />
          </div>
        ) : null}
        {showTime ? (
          <div className="flex min-w-0 max-w-full items-center gap-2.5">
            <span
              className={cn(
                "shrink-0 text-sm text-content",
                frequency === "weekly" && "lowercase",
              )}
            >
              {t(I18nKey.AUTOMATION_SETUP$AT)}
            </span>
            <input
              aria-label={t(I18nKey.AUTOMATION_SETUP$AT)}
              data-testid="automation-setup-time"
              data-setup-field={scheduleFieldName}
              aria-invalid={scheduleErrorId ? true : undefined}
              aria-describedby={scheduleErrorId}
              type="time"
              value={time}
              onChange={(event) => setTime(event.target.value)}
              className={cn(
                formControlFieldClassName,
                "w-(--automation-setup-time-width) min-w-0 max-w-full",
              )}
            />
          </div>
        ) : null}
        {showTimezone ? (
          <div
            data-streaming-active={
              streamingField === "timezone" ? "true" : undefined
            }
            className={cn(
              "relative w-(--automation-setup-timezone-width) min-w-0 max-w-full",
              streamingHighlightClassName(streamingField === "timezone"),
            )}
          >
            <Globe2
              className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted"
              aria-hidden
            />
            <select
              aria-label={t(I18nKey.AUTOMATIONS$TIMEZONE)}
              data-testid="automation-setup-timezone"
              data-setup-field={timezoneFieldName}
              aria-invalid={timezoneErrorId ? true : undefined}
              aria-describedby={timezoneErrorId}
              value={timezone}
              onChange={(event) => setTimezone(event.target.value)}
              className={cn(
                formControlFieldClassName,
                "appearance-none pl-9 pr-8",
              )}
            >
              {timezoneChoices.map((option) => (
                <option key={option} value={option}>
                  {option}
                </option>
              ))}
            </select>
            <ChevronDown
              className="pointer-events-none absolute right-3 top-1/2 size-4 -translate-y-1/2 text-muted"
              aria-hidden
            />
          </div>
        ) : null}
        {atUpdatedSuffix && (
          <span className="shrink-0 text-xs font-normal text-muted">
            {atUpdatedSuffix}
          </span>
        )}
      </div>
      {customSchedulePreview ? (
        <p
          data-testid="automation-setup-custom-schedule-preview"
          className="text-xs text-muted"
        >
          {customSchedulePreview}
        </p>
      ) : null}
    </section>
  );
}
