import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { useState } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { AutomationEventPicker } from "#/components/features/automations/setup/automation-event-picker";

const options = [
  {
    key: "pr:opened",
    label: "Pull request opened",
    group: "Pull requests",
    kind: "event" as const,
  },
  {
    key: "pr:merged",
    label: "Pull request merged",
    group: "Pull requests",
    kind: "event" as const,
  },
];
function Editor({ initial = "" }: { initial?: string }) {
  const [value, setValue] = useState(initial);
  return (
    <>
      <AutomationEventPicker
        value={value}
        options={options}
        onChange={setValue}
      />
      <output data-testid="saved-keys">{value}</output>
    </>
  );
}

afterEach(() => vi.restoreAllMocks());

describe("automation event picker", () => {
  it("keeps the measured list cap in pixels across resize, scroll and reopening", async () => {
    const user = userEvent.setup();
    const { unmount } = render(<Editor />);
    const input = screen.getByRole("combobox");
    const control = input.parentElement!;
    let bottom = window.innerHeight - 216;
    vi.spyOn(control, "getBoundingClientRect").mockImplementation(
      () => ({ bottom }) as DOMRect,
    );
    await user.click(input);
    const menu = screen.getByRole("listbox");
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const selectors = new Set(
      [...menu.classList].map(
        (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
      ),
    );
    let maxHeight: string | undefined;
    parse(compiler.build([...menu.classList])).walkRules((rule) => {
      if (!selectors.has(rule.selector)) return;
      rule.walkDecls("max-height", (decl) => {
        maxHeight = decl.value;
      });
    });
    expect(maxHeight).toMatch(/^var\(--[\w-]+\)$/);
    const measuredHeight = () =>
      menu.style.getPropertyValue(maxHeight!.slice(4, -1));
    expect(measuredHeight()).toBe("200px");
    expect(menu.style.maxHeight).toBe("");

    bottom = window.innerHeight - 80;
    fireEvent.resize(window);
    expect(measuredHeight()).toBe("120px");
    bottom = 0;
    fireEvent.scroll(window);
    expect(measuredHeight()).toBe("288px");

    await user.keyboard("{Escape}");
    bottom = window.innerHeight - 256;
    fireEvent.scroll(window);
    expect(measuredHeight()).toBe("288px");
    await user.click(input);
    expect(measuredHeight()).toBe("240px");
    unmount();
  });

  it("gives the event list toggle a distinct accessible name", async () => {
    const user = userEvent.setup();
    render(<Editor />);
    const toggle = screen.getByRole("button", {
      name: "AUTOMATION_SETUP$BROWSE_EVENTS",
    });
    expect(
      screen.getByRole("combobox", { name: "AUTOMATION_SETUP$EVENT_KEY" }),
    ).toBeVisible();

    await user.click(toggle);

    expect(toggle).toHaveAttribute("aria-expanded", "true");
    expect(
      screen.getByRole("listbox", { name: "AUTOMATION_SETUP$EVENT_KEY" }),
    ).toBeVisible();
  });

  it("keeps the selection when Alt+Up closes the list on a highlighted option", async () => {
    const user = userEvent.setup();
    render(<Editor initial="pr:opened" />);
    const input = screen.getByRole("combobox");
    await user.click(input);
    await user.keyboard("{ArrowDown}");
    expect(input).toHaveAttribute(
      "aria-activedescendant",
      screen.getByRole("option", { name: /AUTOMATION_SETUP\$ALL_EVENTS/ }).id,
    );

    await user.keyboard("{Alt>}{ArrowUp}{/Alt}");

    expect(input).toHaveAttribute("aria-expanded", "false");
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^pr:opened$/);
  });

  it("selects multiple events by keyboard and removes a selected event", async () => {
    const user = userEvent.setup();
    render(<Editor />);
    const input = screen.getByRole("combobox");
    await user.type(input, "opened");
    await user.keyboard("{ArrowDown}{Enter}");
    await user.type(input, "merged");
    await user.keyboard("{ArrowDown}{Enter}");
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(
      "pr:opened, pr:merged",
    );
    await user.click(
      screen.getByRole("button", { name: /Remove.*Pull request opened/i }),
    );
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^pr:merged$/);
  });

  it.each([false, true])(
    "keeps the search and selection when tabbing away (shift: %s)",
    async (shift) => {
      const user = userEvent.setup();
      render(<Editor initial="pr:opened" />);
      const input = screen.getByRole("combobox");
      await user.type(input, "merged");
      await user.keyboard("{ArrowDown}");
      expect(input).toHaveAttribute(
        "aria-activedescendant",
        screen.getByRole("option", { name: /Pull request merged/ }).id,
      );

      await user.tab({ shift });

      expect(input).not.toHaveFocus();
      expect(input).toHaveAttribute("aria-expanded", "false");
      expect(input).toHaveValue("merged");
      expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^pr:opened$/);
    },
  );

  it("keeps a typed custom key when Enter has no highlighted option", async () => {
    const user = userEvent.setup();
    render(<Editor initial="pr:opened" />);
    const input = screen.getByRole("combobox");
    await user.type(input, "custom:foo");

    await user.keyboard("{Enter}");

    expect(input).toHaveValue("custom:foo");
    expect(screen.getByRole("option", { name: /custom:foo/ })).toBeVisible();
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^pr:opened$/);

    await user.keyboard("{ArrowDown}{Enter}");
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(
      /^pr:opened, custom:foo$/,
    );
    expect(input).toHaveValue("");
  });

  it("requires explicit custom-key selection and preserves unknown existing keys", async () => {
    const user = userEvent.setup();
    render(<Editor initial="custom:old" />);
    await user.type(screen.getByRole("combobox"), "custom:*");
    await user.keyboard("{Escape}");
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^custom:old$/);
    await user.click(screen.getByRole("combobox"));
    await user.click(screen.getByRole("option", { name: /custom:\*/ }));
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(
      "custom:old, custom:*",
    );
  });

  it("keeps All events as a wildcard and allows narrowing it explicitly", async () => {
    const user = userEvent.setup();
    render(<Editor initial="*" />);
    await user.type(screen.getByRole("combobox"), "opened");
    await user.click(
      screen.getByRole("option", { name: /Pull request opened/ }),
    );
    expect(screen.getByTestId("saved-keys")).toHaveTextContent(/^pr:opened$/);
  });
});
