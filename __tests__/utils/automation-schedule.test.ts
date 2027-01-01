import { describe, it, expect } from "vitest";
import {
  cronToScheduleFields,
  parseCronSchedule,
  scheduleToCron,
  type ScheduleFormValues,
} from "#/utils/automation-schedule";

describe("automation-schedule", () => {
  describe("parseCronSchedule", () => {
    it("decodes Daily / Weekdays / Weekly preset cron expressions", () => {
      // Arrange — three representative preset strings the edit modal
      // needs to round-trip into UI state.
      const cases = {
        daily: "0 9 * * *",
        weekdays: "30 8 * * 1-5",
        weekly: "0 14 * * 3",
      };

      // Act
      const daily = parseCronSchedule(cases.daily);
      const weekdays = parseCronSchedule(cases.weekdays);
      const weekly = parseCronSchedule(cases.weekly);

      // Assert
      expect(daily).toEqual({ kind: "daily", hour: 9, minute: 0 });
      expect(weekdays).toEqual({ kind: "weekdays", hour: 8, minute: 30 });
      expect(weekly).toEqual({
        kind: "weekly",
        hour: 14,
        minute: 0,
        weekday: 3,
      });
    });

    it("falls back to 'custom' for cron strings that don't match a preset", () => {
      // Arrange — schedules the UI must NOT silently rewrite when saving:
      // multi-value hour, monthly DOM, missing fields, garbage.
      const inputs = ["0 9,17 * * *", "0 9 1 * *", "every 5 minutes", ""];

      // Act
      const results = inputs.map(parseCronSchedule);

      // Assert — every non-preset stays as kind: "custom".
      expect(results.every((r) => r.kind === "custom")).toBe(true);
    });
  });

  describe("scheduleToCron and cronToScheduleFields", () => {
    const base: ScheduleFormValues = {
      frequency: "daily",
      time: "09:00",
      weekday: "1",
      scheduleDateTime: "",
      customSchedule: "",
    };

    it.each([
      ["hourly", { frequency: "hourly" }, "0 * * * *"],
      ["daily", { frequency: "daily", time: "07:30" }, "30 7 * * *"],
      ["weekdays", { frequency: "weekdays", time: "08:00" }, "0 8 * * 1-5"],
      [
        "weekly",
        { frequency: "weekly", time: "17:00", weekday: "5" },
        "0 17 * * 5",
      ],
    ] as const)(
      "round-trips a %s schedule through its cron",
      (_kind, patch, cron) => {
        // Act
        const written = scheduleToCron({ ...base, ...patch });
        const read = cronToScheduleFields(written);

        // Assert
        expect(written).toBe(cron);
        expect(read).toEqual(patch);
      },
    );

    it("round-trips a one-time schedule through a year-pinned cron", () => {
      // Arrange — a Once pick whose year a five-field cron would drop,
      // turning it into a yearly schedule.
      const once = {
        frequency: "once",
        scheduleDateTime: "2027-03-05T10:00",
      } as const;

      // Act
      const written = scheduleToCron({ ...base, ...once });
      const read = cronToScheduleFields(written);

      // Assert — the saved expression names the year, and reopening it
      // lands back on Once with the same date instead of Custom.
      expect(written).toBe("0 10 5 3 * 0 2027");
      expect(read).toEqual(once);
      expect(parseCronSchedule(written)).toEqual({
        kind: "once",
        hour: 10,
        minute: 0,
        day: 5,
        month: 3,
        year: 2027,
      });
    });

    it("does not reinterpret a legacy five-field date cron as one-time", () => {
      // Arrange — saved before Once kept its year, this is
      // indistinguishable from an intentional yearly custom schedule.
      const read = cronToScheduleFields("0 10 5 3 *");

      // Assert
      expect(read).toEqual({
        frequency: "custom",
        customSchedule: "0 10 5 3 *",
      });
    });

    it("keeps a year-pinned cron for a date that does not exist as custom", () => {
      expect(cronToScheduleFields("0 10 30 2 * 0 2027")).toEqual({
        frequency: "custom",
        customSchedule: "0 10 30 2 * 0 2027",
      });
    });

    it("keeps a cron the tabs cannot name as a custom expression", () => {
      // Act
      const read = cronToScheduleFields("*/15 * * * *");

      // Assert
      expect(read).toEqual({
        frequency: "custom",
        customSchedule: "*/15 * * * *",
      });
      expect(scheduleToCron({ ...base, ...read })).toBe("*/15 * * * *");
    });
  });
});
