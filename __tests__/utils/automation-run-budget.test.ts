import { describe, expect, it } from "vitest";
import {
  formatRunBudgetInput,
  formatRunBudgetUsd,
  parseRunBudgetUsd,
} from "#/utils/automation-run-budget";

describe("parseRunBudgetUsd", () => {
  it.each([
    ["", { kind: "empty" }],
    ["   ", { kind: "empty" }],
    ["5", { kind: "valid", value: 5 }],
    [" 2.50 ", { kind: "valid", value: 2.5 }],
    ["0.01", { kind: "valid", value: 0.01 }],
    [".025", { kind: "valid", value: 0.025 }],
  ])("reads %j as %j", (raw, expected) => {
    expect(parseRunBudgetUsd(raw)).toEqual(expected);
  });

  it.each([
    "0",
    "0.00",
    ".0",
    "-1",
    "+1",
    "1e3",
    "1e-7",
    "Infinity",
    "NaN",
    "1,5",
    "0x10",
    "5.",
    ".",
    "$5",
    "abc",
    "9".repeat(400),
  ])("refuses %j", (raw) => {
    expect(parseRunBudgetUsd(raw)).toEqual({ kind: "invalid" });
  });
});

describe("run budget round trip", () => {
  it.each([
    [2.5, "2.5", "$2.50"],
    [0.125, "0.125", "$0.125"],
    [1e-7, "0.0000001", "$0.0000001"],
    [1.5e-7, "0.00000015", "$0.00000015"],
    [1e21, "1000000000000000000000", "$1000000000000000000000.00"],
    [1.25e22, "12500000000000000000000", "$12500000000000000000000.00"],
  ])("writes %d as %j and shows it as %j", (value, text, shown) => {
    // Act
    const input = formatRunBudgetInput(value);

    // Assert
    expect(input).toBe(text);
    expect(parseRunBudgetUsd(input)).toEqual({ kind: "valid", value });
    expect(formatRunBudgetUsd(value)).toBe(shown);
  });

  it.each([Number.MIN_VALUE, 0.1 + 0.2, 123456.789, Number.MAX_VALUE])(
    "reads %d back unchanged from its form text",
    (value) => {
      expect(parseRunBudgetUsd(formatRunBudgetInput(value))).toEqual({
        kind: "valid",
        value,
      });
    },
  );

  it.each([null, undefined, 0, -1, Infinity, NaN])(
    "leaves the form empty for %s",
    (value) => {
      expect(formatRunBudgetInput(value)).toBe("");
    },
  );
});
