import { beforeEach, describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import { TextShimmer } from "#/components/shared/text-shimmer";

const motion = vi.hoisted(() => ({ reduced: false }));

vi.mock("framer-motion", async () => {
  const actual =
    await vi.importActual<typeof import("framer-motion")>("framer-motion");
  return {
    ...actual,
    useReducedMotion: () => motion.reduced,
  };
});

describe("TextShimmer", () => {
  beforeEach(() => {
    motion.reduced = false;
  });

  it("keeps dynamic timing and band width local without injecting keyframes per instance", () => {
    const { container } = render(
      <TextShimmer
        data-testid="shimmer"
        duration={3}
        spread={2}
        style={{ marginTop: 7 }}
      >
        Sending...
      </TextShimmer>,
    );
    const shimmer = screen.getByTestId("shimmer");
    expect(shimmer.style.getPropertyValue("--text-shimmer-duration")).toBe(
      "3s",
    );
    expect(shimmer.style.getPropertyValue("--text-shimmer-start")).toBe("2%");
    expect(shimmer.style.getPropertyValue("--text-shimmer-end")).toBe("6%");
    expect(shimmer).toHaveStyle({ marginTop: "7px" });
    expect(container.querySelector("style")).toBeNull();
  });

  it("retains reduced-motion text and caller styling without animation data", () => {
    motion.reduced = true;
    render(
      <TextShimmer
        as="span"
        role="status"
        data-testid="shimmer"
        style={{ marginTop: 7 }}
      >
        Loading
      </TextShimmer>,
    );
    expect(screen.getByRole("status")).toHaveTextContent("Loading");
    expect(screen.getByTestId("shimmer")).toHaveStyle({ marginTop: "7px" });
    expect(
      screen
        .getByTestId("shimmer")
        .style.getPropertyValue("--text-shimmer-duration"),
    ).toBe("");
  });
});
