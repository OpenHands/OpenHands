import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import { beforeAll, describe, expect, it, vi } from "vitest";
import userEvent from "@testing-library/user-event";
import { screen } from "@testing-library/react";
import { MemoryRouter } from "react-router";
import { renderWithProviders } from "test-utils";
import DeviceVerify from "#/routes/device-verify";
import { blockquote as Blockquote } from "#/components/features/markdown/blockquote";
import { DiffView } from "#/components/features/chat/tool-visualizers/primitives/diff-view";
import { OutputPane } from "#/components/features/chat/tool-visualizers/primitives/output-pane";
import { bashVisualizer } from "#/components/features/chat/tool-visualizers/bash/bash";
import { SecurityRisk } from "#/types/agent-server/core";
import { bashAction } from "../components/features/chat/tool-visualizers/test-utils";

vi.mock("#/hooks/query/use-is-authed", () => ({
  useIsAuthed: () => ({ data: true, isLoading: false }),
}));

let compiler: Awaited<ReturnType<typeof compile>>;
beforeAll(async () => {
  compiler = await compile(
    await readFile(resolve("src/tailwind.css"), "utf8"),
    {
      base: resolve("src"),
      onDependency: () => {},
    },
  );
});

// Read declarations shipped for the actual rendered element, rather than
// asserting class spelling. Fixed roles must compile to fixed paint in either
// appearance; theme-aware/context ink continues to use its existing host hook.
function paint(element: Element) {
  const candidates = [...element.classList];
  const selectors = new Set(
    candidates.map(
      (candidate) => `.${candidate.replace(/([^a-zA-Z0-9_-])/g, "\\$1")}`,
    ),
  );
  const result: Record<string, string> = {};
  parse(compiler.build(candidates)).walkRules((rule) => {
    if (!selectors.has(rule.selector)) return;
    rule.each((node) => {
      if (
        node.type === "decl" &&
        ["color", "background-color"].includes(node.prop)
      )
        result[node.prop] = node.value.replace(/\s/g, "");
    });
  });
  return result;
}

const failure = { color: "#fda4af", "background-color": "rgba(244,63,94,0.1)" };
const Body = bashVisualizer.Body;

describe("Fixed legacy owner paint", () => {
  it("keeps quote ink fixed while diff context uses the host muted role", () => {
    renderWithProviders(
      <>
        <Blockquote>Quoted text</Blockquote>
        <DiffView oldText={"context\nremoved"} newText={"context\nadded"} />
      </>,
    );
    expect(paint(screen.getByText("Quoted text"))).toEqual({
      color: "#8c8c8c",
    });
    expect(paint(screen.getByText("- removed"))).toEqual(failure);
    expect(paint(screen.getByText("+ added"))).toEqual({
      color: "#6ee7b7",
      "background-color": "rgba(16,185,129,0.1)",
    });
    expect(paint(screen.getByText("context"))).toEqual({
      color: "var(--oh-muted)",
    });
  });

  it.each([SecurityRisk.HIGH, SecurityRisk.MEDIUM])(
    "preserves %s risk ink",
    (risk) => {
      renderWithProviders(<Body action={bashAction("echo risk", risk)} />);
      expect(
        paint(
          screen.getByText(
            risk === SecurityRisk.HIGH
              ? "SECURITY$HIGH_RISK"
              : "SECURITY$MEDIUM_RISK",
          ),
        ),
      ).toEqual({ color: failure.color });
    },
  );

  it.each([null, undefined, 0, -1, 2])(
    "keeps exit %s badge visibility and translucent failure paint",
    (exitCode) => {
      renderWithProviders(
        <OutputPane output="command output" exitCode={exitCode} />,
      );
      const badge = screen.queryByText("OBSERVATION$EXIT_CODE");
      if (exitCode === 2) {
        expect(badge).not.toBeNull();
        expect(paint(badge!)).toEqual(failure);
      } else expect(badge).toBeNull();
    },
  );

  it.each(["continue", "retry"])(
    "keeps device %s primary buttons inheriting ink",
    async (state) => {
      const user = userEvent.setup();
      const fetchMock = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValue({ ok: false } as Response);
      try {
        renderWithProviders(
          <MemoryRouter
            initialEntries={[
              state === "retry"
                ? "/device-verify?user_code=ABC-123"
                : "/device-verify",
            ]}
          >
            <DeviceVerify />
          </MemoryRouter>,
        );
        if (state === "retry")
          await user.click(
            screen.getByRole("button", { name: "DEVICE$AUTHORIZE" }),
          );
        const button = await screen.findByRole("button", {
          name: state === "retry" ? "DEVICE$TRY_AGAIN" : "DEVICE$CONTINUE",
        });
        expect(paint(button)).toEqual({
          "background-color": "var(--oh-color-primary)",
        });
      } finally {
        fetchMock.mockRestore();
      }
    },
  );
});
