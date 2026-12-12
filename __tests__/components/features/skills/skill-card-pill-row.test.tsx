import React from "react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderWithProviders } from "test-utils";
import {
  SKILL_CARD_PILL_CLASS,
  SkillCardPillRow,
} from "#/components/features/skills/skill-card-pill-row";

describe("SkillCardPillRow", () => {
  const observedCallbacks: ResizeObserverCallback[] = [];

  beforeEach(() => {
    observedCallbacks.length = 0;
    vi.stubGlobal(
      "ResizeObserver",
      class {
        constructor(cb: ResizeObserverCallback) {
          observedCallbacks.push(cb);
        }

        observe() {
          const cb = observedCallbacks[observedCallbacks.length - 1];
          cb?.([], this as unknown as ResizeObserver);
        }

        disconnect() {}

        unobserve() {}
      },
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  function stubWidths(containerWidth: number, pillWidth: number) {
    const row = screen.getByTestId("skill-triggers-test");
    Object.defineProperty(row, "clientWidth", {
      configurable: true,
      get: () => containerWidth,
    });

    const measure = row
      .closest('[data-testid="skill-triggers-test-wrap"]')
      ?.querySelector('[aria-hidden="true"]') as HTMLElement;
    Array.from(measure.children).forEach((child) => {
      Object.defineProperty(child, "offsetWidth", {
        configurable: true,
        get: () => pillWidth,
      });
    });

    act(() => {
      for (const cb of observedCallbacks) {
        cb([], {} as ResizeObserver);
      }
    });
  }

  const eventTriggerText = "pull_request_review_comment.created (github)";
  const modelText = "review-fast";

  const pills = [
    {
      id: "event-trigger",
      node: <span className={SKILL_CARD_PILL_CLASS}>{eventTriggerText}</span>,
    },
    {
      id: "model",
      node: <span className={SKILL_CARD_PILL_CLASS}>{modelText}</span>,
    },
  ];

  it("keeps pills on a single nowrap row with overflow handling", () => {
    renderWithProviders(
      <SkillCardPillRow testId="skill-triggers-test" pills={pills} />,
    );

    const row = screen.getByTestId("skill-triggers-test");
    expect(row).toHaveClass("flex-nowrap");
    expect(row).toHaveClass("overflow-hidden");
    expect(row).not.toHaveClass("flex-wrap");
  });

  it("folds pills that do not fit into a +N popover", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <SkillCardPillRow testId="skill-triggers-test" pills={pills} />,
    );

    // Wide enough for one 80px pill + overflow reserve, not two.
    stubWidths(130, 80);

    await waitFor(() => {
      expect(
        screen.getByTestId("skill-triggers-test-overflow"),
      ).toBeInTheDocument();
    });

    expect(screen.getByTestId("skill-triggers-test")).toHaveTextContent(
      eventTriggerText,
    );
    expect(screen.getByTestId("skill-triggers-test")).not.toHaveTextContent(
      modelText,
    );

    const overflow = screen.getByTestId("skill-triggers-test-overflow");
    expect(overflow).toHaveAttribute(
      "aria-label",
      "SETTINGS$SKILLS_PILLS_OVERFLOW_ARIA",
    );

    await user.click(overflow);

    const popover = screen.getByTestId("skill-triggers-test-overflow-popover");
    // The appearance wrapper is display: contents, so the popover still lays out at body level.
    expect(popover.parentElement).toHaveClass("contents");
    expect(popover.parentElement?.parentElement).toBe(document.body);
    expect(
      within(popover).getByTestId("skill-triggers-test-overflow-item"),
    ).toHaveTextContent("review-fast");
  });

  it("opens the overflow popover without activating a wrapping card", async () => {
    const user = userEvent.setup();
    const onActivate = vi.fn();

    renderWithProviders(
      <div
        role="link"
        tabIndex={0}
        onClick={onActivate}
        onKeyDown={(event) => {
          if (event.key === "Enter") onActivate();
        }}
      >
        <SkillCardPillRow testId="skill-triggers-test" pills={pills} />
      </div>,
    );

    stubWidths(130, 80);

    await waitFor(() => {
      expect(
        screen.getByTestId("skill-triggers-test-overflow"),
      ).toBeInTheDocument();
    });

    await user.click(screen.getByTestId("skill-triggers-test-overflow"));

    expect(
      screen.getByTestId("skill-triggers-test-overflow-popover"),
    ).toBeInTheDocument();
    expect(onActivate).not.toHaveBeenCalled();
  });

  it("uses Escape for the overflow popover and keeps card activation scoped", async () => {
    const user = userEvent.setup();
    const onActivate = vi.fn();

    renderWithProviders(
      <div
        role="link"
        tabIndex={0}
        onClick={onActivate}
        onKeyDown={(event) => {
          if (event.key === "Enter" || event.key === " ") onActivate();
        }}
      >
        <SkillCardPillRow testId="skill-triggers-test" pills={pills} />
      </div>,
    );

    stubWidths(130, 80);
    await waitFor(() => {
      expect(
        screen.getByTestId("skill-triggers-test-overflow"),
      ).toBeInTheDocument();
    });

    const trigger = screen.getByTestId("skill-triggers-test-overflow");
    await user.click(trigger);
    await user.keyboard("{Escape}");

    expect(
      screen.queryByTestId("skill-triggers-test-overflow-popover"),
    ).not.toBeInTheDocument();
    expect(onActivate).not.toHaveBeenCalled();

    await user.keyboard("{Enter}");
    expect(
      screen.getByTestId("skill-triggers-test-overflow-popover"),
    ).toBeInTheDocument();
    expect(onActivate).not.toHaveBeenCalled();

    await user.keyboard("{Escape}");
    await user.keyboard(" ");
    expect(
      screen.getByTestId("skill-triggers-test-overflow-popover"),
    ).toBeInTheDocument();
    expect(onActivate).not.toHaveBeenCalled();
  });

  it("anchors the overflow popover below the +N pill", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <SkillCardPillRow testId="skill-triggers-test" pills={pills} />,
    );

    stubWidths(130, 80);

    await waitFor(() => {
      expect(
        screen.getByTestId("skill-triggers-test-overflow"),
      ).toBeInTheDocument();
    });

    const overflow = screen.getByTestId("skill-triggers-test-overflow");
    vi.spyOn(overflow, "getBoundingClientRect").mockReturnValue({
      x: 200,
      y: 100,
      top: 100,
      bottom: 118,
      left: 200,
      right: 236,
      width: 36,
      height: 18,
      toJSON: () => ({}),
    });

    await user.click(overflow);

    const popover = screen.getByTestId("skill-triggers-test-overflow-popover");
    expect(popover).toHaveStyle({
      "--overflow-popover-top": "122px",
      "--overflow-popover-left": "200px",
    });
  });
});
