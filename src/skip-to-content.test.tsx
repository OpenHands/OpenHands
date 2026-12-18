/* eslint-disable i18next/no-literal-string */
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { SkipToContent } from "#/components/skip-to-content";

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string) =>
      key === "NAV$SKIP_TO_CONTENT" ? "Skip to main content" : key,
  }),
}));

describe("Skip-to-content link", () => {
  it("moves focus to the main element when activated", async () => {
    const user = userEvent.setup();

    render(
      <>
        <SkipToContent />
        <main>
          <p>Main content area</p>
        </main>
      </>,
    );

    const link = screen.getByRole("link", { name: "Skip to main content" });
    await user.click(link);

    const main = document.querySelector("main")!;
    expect(main).toHaveFocus();
    expect(main.getAttribute("tabindex")).toBe("-1");
  });

  it("removes tabindex from main after focus is lost", async () => {
    const user = userEvent.setup();

    render(
      <>
        <SkipToContent />
        <main>
          <button type="button">Focusable child</button>
        </main>
      </>,
    );

    const link = screen.getByRole("link", { name: "Skip to main content" });
    await user.click(link);

    const main = document.querySelector("main")!;
    expect(main.getAttribute("tabindex")).toBe("-1");

    const button = screen.getByRole("button", { name: "Focusable child" });
    await user.click(button);

    expect(main.hasAttribute("tabindex")).toBe(false);
  });

  it("is visually hidden by default via sr-only class", () => {
    render(
      <>
        <SkipToContent />
        <main>Content</main>
      </>,
    );

    const link = screen.getByRole("link", { name: "Skip to main content" });
    expect(link.className).toContain("sr-only");
    expect(link.className).toContain("focus:not-sr-only");
  });

  it("does nothing when no main element exists", async () => {
    const user = userEvent.setup();

    render(<SkipToContent />);

    const link = screen.getByRole("link", { name: "Skip to main content" });
    await user.click(link);

    expect(document.activeElement).not.toBe(null);
  });
});
