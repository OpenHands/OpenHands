import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { createRef } from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { compile } from "@tailwindcss/node";
import { describe, expect, it } from "vitest";
import { Tooltip } from "#/components/shared/tooltip";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";

const actionLabel = "Action";
const phaseLabel = "Phase";

describe("tooltip trigger semantics", () => {
  it("keeps one button tab stop, its ref and click behavior, and opens on focus", async () => {
    const user = userEvent.setup();
    const ref = createRef<HTMLButtonElement>();
    let clicks = 0;
    render(
      <StyledTooltip content="Helpful detail">
        <button
          ref={ref}
          onClick={() => {
            clicks += 1;
          }}
        >
          {actionLabel}
        </button>
      </StyledTooltip>,
    );
    const button = screen.getByRole("button", { name: "Action" });
    expect(screen.getAllByRole("button")).toHaveLength(1);
    expect(ref.current).toBe(button);
    await user.tab();
    expect(button).toHaveFocus();
    expect(await screen.findByRole("tooltip")).toHaveTextContent(
      "Helpful detail",
    );
    await user.keyboard("{Escape}");
    await user.keyboard("{Enter}");
    expect(clicks).toBe(1);
  });

  it("keeps link semantics and leaves a nested phase label out of the tab order", async () => {
    const user = userEvent.setup();
    render(
      <Tooltip content="Run details">
        <a href="#run">
          <Tooltip content="Full phase">
            <span>{phaseLabel}</span>
          </Tooltip>
        </a>
      </Tooltip>,
    );
    const link = screen.getByRole("link");
    expect(screen.queryByRole("button")).not.toBeInTheDocument();
    expect(screen.getByText("Phase").closest("[tabindex]")).toBeNull();
    await user.tab();
    expect(link).toHaveFocus();
    await user.tab();
    expect(document.body).toHaveFocus();
  });
});

describe("tooltip prose wrapping", () => {
  it("overrides HeroUI's break-all so prose wraps at word boundaries", async () => {
    // Arrange — HeroUI v3 ships `word-break: break-all` on `.tooltip`, which
    // splits "external" into "exter / nal" under the x-small max width. The
    // shared content adds a utility to override it.
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const user = userEvent.setup();
    render(
      <Tooltip content="Connect an external Browser server">
        <button type="button">{actionLabel}</button>
      </Tooltip>,
    );

    // Act
    await user.tab();
    const tooltip = await screen.findByRole("tooltip");
    const overrides = Array.from(tooltip.classList).filter((name) =>
      name.startsWith("tooltip-word-break"),
    );
    const css = compiler.build(overrides);

    // Assert — the content sets a word-breaking mode of its own, so the
    // inherited `break-all` is no longer what applies.
    expect(overrides.length).toBeGreaterThan(0);
    expect(css).toMatch(/word-break: (break-word|normal)/);
  });
});
