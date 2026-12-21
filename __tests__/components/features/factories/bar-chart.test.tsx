import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import {
  BarChart,
  type BarSpec,
} from "#/components/features/factories/metric-card/bar-chart";

const bar = (overrides: Partial<BarSpec>): BarSpec => ({
  key: "bar",
  testId: "bar",
  state: "complete",
  ariaLabel: "bar",
  tooltip: null,
  segments: [],
  ...overrides,
});

const stacked = [
  { id: "completed", value: 3, color: "text-content-2" },
  { id: "failed", value: 1, color: "text-text-dim" },
];

describe("BarChart", () => {
  it("hatches every segment of an open bar in that segment's own color", () => {
    // Arrange
    const bars = [
      bar({ key: "a", testId: "closed", segments: stacked }),
      bar({ key: "b", testId: "open", state: "partial", segments: stacked }),
    ];

    // Act
    render(<BarChart bars={bars} firstLabel="first" lastLabel="last" />);

    // Assert
    const segments = (testId: string) => [
      ...screen.getByTestId(testId).querySelectorAll("span"),
    ];
    expect(segments("closed").map((span) => span.className)).toEqual([
      expect.stringContaining("text-text-dim"),
      expect.stringContaining("text-content-2"),
    ]);
    expect(
      segments("closed").every((span) => span.classList.contains("bg-current")),
    ).toBe(true);
    const open = segments("open");
    expect(open).toHaveLength(2);
    expect(
      open.map((span) => span.classList.contains("metric-bar-partial")),
    ).toEqual([true, true]);
    expect(open[0]).toHaveClass("text-text-dim");
    expect(open[1]).toHaveClass("text-content-2");
  });

  it("leaves out a segment with no value in a stack, and keeps the stub of a single series", () => {
    // Arrange
    const bars = [
      bar({
        key: "a",
        testId: "stack",
        segments: [
          { id: "completed", value: 2, color: "text-content-2" },
          { id: "failed", value: 0, color: "text-text-dim" },
        ],
      }),
      bar({
        key: "b",
        testId: "single",
        segments: [{ id: "value", value: 0, color: "text-content-2" }],
      }),
    ];

    // Act
    render(<BarChart bars={bars} firstLabel="first" lastLabel="last" />);

    // Assert
    expect(screen.getByTestId("stack").querySelectorAll("span")).toHaveLength(
      1,
    );
    expect(screen.getByTestId("single").querySelectorAll("span")).toHaveLength(
      1,
    );
  });

  it("scales every bar to the tallest stack, and shows the first and last labels", () => {
    // Arrange
    const bars = [
      bar({ key: "a", testId: "tall", segments: stacked }),
      bar({
        key: "b",
        testId: "short",
        segments: [{ id: "completed", value: 2, color: "text-content-2" }],
      }),
    ];

    // Act
    render(<BarChart bars={bars} firstLabel="Dec 15" lastLabel="Dec 21" />);

    // Assert
    const share = (testId: string) =>
      screen
        .getByTestId(testId)
        .querySelector("span")
        ?.style.getPropertyValue("--share");
    // The first span is the top segment: 1 of a peak of 4.
    expect(share("tall")).toBe("25%");
    expect(share("short")).toBe("50%");
    expect(screen.getByText("Dec 15")).toBeInTheDocument();
    expect(screen.getByText("Dec 21")).toBeInTheDocument();
  });

  it("does not divide by zero when every bar is empty", () => {
    // Act
    render(
      <BarChart
        bars={[
          bar({
            segments: [{ id: "value", value: 0, color: "text-content-2" }],
          }),
        ]}
        firstLabel="a"
        lastLabel="b"
      />,
    );

    // Assert
    expect(
      screen
        .getByTestId("bar")
        .querySelector("span")
        ?.style.getPropertyValue("--share"),
    ).toBe("0%");
  });
});
