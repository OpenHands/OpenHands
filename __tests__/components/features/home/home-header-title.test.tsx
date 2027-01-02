import { screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { renderWithProviders } from "test-utils";
import { HomeHeaderTitle } from "#/components/features/home/home-header/home-header-title";

describe("HomeHeaderTitle", () => {
  it("frames the splash copy around engineering work, not greenfield building", () => {
    renderWithProviders(<HomeHeaderTitle />);

    expect(
      screen.getByRole("heading", { level: 1, name: "HOME$WHAT_TO_WORK_ON" }),
    ).toBeInTheDocument();
    expect(screen.getByTestId("home-header-subtitle")).toHaveTextContent(
      "HOME$ENGINEERING_TASKS_SUBHEADER",
    );
  });

  it("shows the flavor's own title and subtitle under its mount", () => {
    const globals = window as unknown as Record<string, unknown>;
    globals.__AGENT_CANVAS_MOUNT__ = "/cyber";

    try {
      renderWithProviders(<HomeHeaderTitle />);

      expect(
        screen.getByRole("heading", {
          level: 1,
          name: "FLAVOR$CYBER_HOME_TITLE",
        }),
      ).toBeInTheDocument();
      expect(screen.getByTestId("home-header-subtitle")).toHaveTextContent(
        "FLAVOR$CYBER_HOME_SUBTITLE",
      );
    } finally {
      delete globals.__AGENT_CANVAS_MOUNT__;
    }
  });
});
