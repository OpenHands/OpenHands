import React from "react";
import { act, fireEvent, render, screen } from "@testing-library/react";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { compile, optimize } from "@tailwindcss/node";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { FileContentViewer } from "#/components/features/files-tab/file-content-viewer";
import type { ViewMode } from "#/components/features/files-tab/view-mode";
import { useWorkspaceMutationCounter } from "#/stores/use-workspace-mutation-counter";
import { AGENT_SERVER_UI_DEFAULT_CSS_VARIABLES } from "#/styles/agent-server-ui-style-scope";
import {
  applyColorTheme,
  COLOR_THEMES,
  DEFAULT_COLOR_THEME,
  type ColorThemeKey,
} from "#/themes/color-themes";

// Mock the *services* the file-content hook depends on — not the hook itself —
// so the real classification (text decoded, then flipped to binary on a NUL
// sniff) runs end to end through the viewer.
const useWorkspaceSessionMock = vi.fn();
vi.mock("#/hooks/query/use-workspace-session", async (importOriginal) => {
  const real =
    await importOriginal<
      typeof import("#/hooks/query/use-workspace-session")
    >();
  return {
    ...real, // keep the real joinWorkspaceUrl the hook builds its fetch URL with
    useWorkspaceSession: () => useWorkspaceSessionMock(),
  };
});

const useActiveConversationMock = vi.fn();
vi.mock("#/hooks/query/use-active-conversation", () => ({
  useActiveConversation: () => useActiveConversationMock(),
}));

const useRuntimeIsReadyMock = vi.fn();
vi.mock("#/hooks/use-runtime-is-ready", () => ({
  useRuntimeIsReady: () => useRuntimeIsReadyMock(),
}));

const getActiveBackendMock = vi.fn();
vi.mock("#/api/backend-registry/active-store", () => ({
  getActiveBackend: () => getActiveBackendMock(),
}));

vi.mock("react-i18next", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-i18next")>()),
  useTranslation: () => ({
    t: (key: string, values?: { path?: string }) =>
      `${key} ${values?.path ?? ""}`,
  }),
}));

const downloadFileMock = vi.fn();
vi.mock("#/api/runtime-service/agent-server-runtime-service", () => ({
  default: { downloadFile: (...args: unknown[]) => downloadFileMock(...args) },
}));

const fetchMock = vi.fn();

const BASE_URL =
  "https://agent.example.com/api/conversations/conv-1/workspace/";

function renderViewer(path: string, viewMode: ViewMode = "rich") {
  const client = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  return render(
    <QueryClientProvider client={client}>
      <FileContentViewer path={path} viewMode={viewMode} />
    </QueryClientProvider>,
  );
}

describe("FileContentViewer", () => {
  beforeEach(() => {
    vi.stubGlobal("fetch", fetchMock);
    fetchMock.mockReset();
    downloadFileMock.mockReset();
    useWorkspaceSessionMock.mockReset();
    useActiveConversationMock.mockReset();
    useRuntimeIsReadyMock.mockReset();
    getActiveBackendMock.mockReset();

    useRuntimeIsReadyMock.mockReturnValue(true);
    useActiveConversationMock.mockReturnValue({
      data: {
        id: "conv-1",
        conversation_url: "https://agent.example.com/api/conversations/conv-1",
        session_api_key: "session-key",
      },
    });
    useWorkspaceSessionMock.mockReturnValue({
      data: { baseUrl: BASE_URL },
      isLoading: false,
      isError: false,
      error: null,
    });
    getActiveBackendMock.mockReturnValue({
      backend: { id: "local-1", kind: "local", host: "http://localhost:8000" },
      orgId: null,
    });
    useWorkspaceMutationCounter.setState({ count: 0 });
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  // The acceptance criteria require the clear message in BOTH view modes. The
  // plain-mode fallback and the rich-mode binary branch both route through
  // UnpreviewableFallback, so one parametrized spec covers both code paths.
  it.each(["rich", "plain"] as const)(
    "shows a clear unsupported-document message for an Office file (.pptx) in %s mode",
    async (viewMode) => {
      // Arrange: the workspace fileserver returns real .pptx bytes — a ZIP whose
      // header carries a NUL, so the hook classifies the file as binary.
      fetchMock.mockResolvedValue({
        ok: true,
        status: 200,
        arrayBuffer: () =>
          Promise.resolve(
            new Uint8Array([0x50, 0x4b, 0x03, 0x04, 0x00]).buffer,
          ),
      });

      // Act
      renderViewer("demo.pptx", viewMode);

      // Assert: the format-aware "no preview" message replaces the generic
      // binary fallback in both modes, so the pane is never blank.
      expect(
        await screen.findByTestId("file-content-viewer-unsupported-document"),
      ).toBeInTheDocument();
    },
  );

  it.each(["html", "md"])(
    "explains why an absolute %s cannot load sibling assets instead of a broken rich preview",
    async (extension) => {
      const path = `/outside/report.${extension}`;
      const source = "<p>Report with sibling assets</p>";
      downloadFileMock.mockResolvedValue(
        new TextEncoder().encode(source).buffer,
      );
      renderViewer(path);
      expect(
        await screen.findByTestId("file-content-viewer-relative-assets"),
      ).toHaveTextContent(path);
      expect(
        screen.queryByTestId("file-content-viewer-iframe"),
      ).not.toBeInTheDocument();
      expect(
        screen.queryByTestId("file-content-viewer-markdown"),
      ).not.toBeInTheDocument();
    },
  );

  it.each(["html", "md"])(
    "keeps the absolute %s source available in Plain",
    async (extension) => {
      downloadFileMock.mockResolvedValue(
        new TextEncoder().encode("Report source").buffer,
      );
      renderViewer(`/outside/report.${extension}`, "plain");
      expect(
        await screen.findByTestId("file-content-viewer-highlighted"),
      ).toHaveTextContent("Report source");
      expect(
        screen.queryByTestId("file-content-viewer-relative-assets"),
      ).not.toBeInTheDocument();
    },
  );

  it("names the absolute file when its download loses the connection", async () => {
    downloadFileMock.mockRejectedValue(new TypeError("Failed to fetch"));
    renderViewer("/outside/chart.png");
    const error = await screen.findByTestId("file-content-viewer-error");
    expect(error).toHaveTextContent("/outside/chart.png");
    expect(error).toHaveTextContent("Disconnected");
  });

  it("replaces an undecodable image with a named error instead of a broken icon", async () => {
    downloadFileMock.mockResolvedValue(
      new TextEncoder().encode("not an image").buffer,
    );
    renderViewer("/outside/broken.png");
    const img = await screen.findByRole("img", { name: "/outside/broken.png" });
    fireEvent.error(img);
    expect(
      await screen.findByTestId("file-content-viewer-image-error"),
    ).toHaveTextContent("/outside/broken.png");
    expect(
      screen.queryByRole("img", { name: "/outside/broken.png" }),
    ).not.toBeInTheDocument();
  });

  it("keeps alert prose descendants readable without recoloring ordinary Markdown or links", async () => {
    // Use the real file hook, viewer, prose wrapper and Markdown components.
    const markdown = [
      "**Ordinary emphasis**",
      "",
      "> [!NOTE]",
      "> **Alert emphasis** and `alert-code`.",
      ">",
      "> ##### Alert heading",
      ">",
      "> <kbd>Alert key</kbd>",
      ">",
      "> <figure><figcaption>Alert caption</figcaption></figure>",
      ">",
      "> 1. Ordered alert item",
      ">",
      "> - Bulleted alert item",
      ">",
      "> [**Linked emphasis**](https://example.com/qa)",
      ">",
      "> > [!CAUTION]",
      "> > **Nested emphasis**",
    ].join("\n");
    fetchMock.mockResolvedValue({
      ok: true,
      status: 200,
      arrayBuffer: async () => new TextEncoder().encode(markdown).buffer,
    });
    act(() => applyColorTheme(DEFAULT_COLOR_THEME));
    // The theme override targets the agent-server-ui scope attribute; without
    // it the injected <style> has no selector to match and computed styles
    // fall back to the raw palette rather than the active theme.
    document.body.setAttribute("data-agent-server-ui", "");
    const { container } = renderViewer("alerts.md");
    const viewer = await screen.findByTestId("file-content-viewer-markdown");
    const compiler = await compile(
      readFileSync(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const css = optimize(
      compiler.build(
        [...container.querySelectorAll("[class]")].flatMap((element) => [
          ...element.classList,
        ]),
      ),
    ).code;
    // Flatten build layers/supports for jsdom, retaining emitted selectors,
    // cascade order, custom properties and modern translucent color branches.
    const rules = [...css.matchAll(/([^{}]+)\{([^{}]*)\}/g)].filter(
      ([, selector]) => !selector.trim().startsWith("@"),
    );
    const sheet = document.createElement("style");
    sheet.textContent = rules
      .map(([, selector, declarations]) => `${selector}{${declarations}}`)
      .join("\n");
    document.head.appendChild(sheet);
    try {
      for (const key of Object.keys(COLOR_THEMES) as ColorThemeKey[]) {
        act(() => applyColorTheme(key));
        const theme = COLOR_THEMES[key];
        const variables: Record<string, string> = {
          ...AGENT_SERVER_UI_DEFAULT_CSS_VARIABLES,
          ...theme.scale,
          ...theme.tokens,
        };
        // jsdom 31 resolves color-mix() and modern color spaces into their
        // serialized forms (oklab/oklch/color()). Convert those to sRGB so the
        // contrast math below keeps working against the shipped palette.
        const oklabToSrgb = (l: number, a: number, b: number): number[] => {
          const l_ = l + 0.3963377774 * a + 0.2158037573 * b;
          const m_ = l - 0.1055613458 * a - 0.0638541728 * b;
          const s_ = l - 0.0894841775 * a - 1.291485548 * b;
          const cube = (x: number) => x * x * x;
          const rLin =
            4.0767416621 * cube(l_) -
            3.3077115913 * cube(m_) +
            0.2309699292 * cube(s_);
          const gLin =
            -1.2684380046 * cube(l_) +
            2.6097574011 * cube(m_) -
            0.3413193965 * cube(s_);
          const bLin =
            -0.0041960863 * cube(l_) -
            0.7034186147 * cube(m_) +
            1.707614701 * cube(s_);
          const gamma = (x: number) =>
            x <= 0.0031308 ? 12.92 * x : 1.055 * x ** (1 / 2.4) - 0.055;
          return [gamma(rLin), gamma(gLin), gamma(bLin)];
        };
        const parseColor = (
          value: string,
        ): { rgb: number[]; alpha: number } => {
          const oklab = value.match(
            /^oklab\(([-\d.]+) ([-\d.]+) ([-\d.]+)(?:\s*\/\s*([-\d.]+))?\)$/,
          );
          if (oklab)
            return {
              rgb: oklabToSrgb(
                Number(oklab[1]),
                Number(oklab[2]),
                Number(oklab[3]),
              ),
              alpha: oklab[4] == null ? 1 : Number(oklab[4]),
            };
          const oklch = value.match(
            /^oklch\(([-\d.]+) ([-\d.]+) ([-\d.]+)(?:\s*\/\s*([-\d.]+))?\)$/,
          );
          if (oklch) {
            const h = (Number(oklch[3]) * Math.PI) / 180;
            return {
              rgb: oklabToSrgb(
                Number(oklch[1]),
                Number(oklch[2]) * Math.cos(h),
                Number(oklch[2]) * Math.sin(h),
              ),
              alpha: oklch[4] == null ? 1 : Number(oklch[4]),
            };
          }
          const srgb = value.match(
            /^color\(srgb\s+([-\d.]+) ([-\d.]+) ([-\d.]+)(?:\s*\/\s*([-\d.]+))?\)$/,
          );
          if (srgb)
            return {
              rgb: [Number(srgb[1]), Number(srgb[2]), Number(srgb[3])],
              alpha: srgb[4] == null ? 1 : Number(srgb[4]),
            };
          if (value.startsWith("#"))
            return {
              rgb: [1, 3, 5].map(
                (offset) => parseInt(value.slice(offset, offset + 2), 16) / 255,
              ),
              alpha: 1,
            };
          const rgb = value.match(/^rgb\((\d+), (\d+), (\d+)\)$/);
          expect(rgb, value).not.toBeNull();
          return {
            rgb: rgb!.slice(1).map((channel) => Number(channel) / 255),
            alpha: 1,
          };
        };
        // jsdom retains var() in computed colors; resolve the actual inherited
        // prose variables against this shipped palette rather than guessing ink.
        const color = (element: Element, value: string): number[] => {
          const reference = /^var\((--[\w-]+)\)$/.exec(value);
          if (reference) {
            const name = reference[1];
            let resolved = variables[name];
            for (
              let owner: Element | null = element;
              !resolved && owner;
              owner = owner.parentElement
            ) {
              resolved = getComputedStyle(owner).getPropertyValue(name).trim();
            }
            expect(resolved, `${key} ${name}`).toBeTruthy();
            return color(element, resolved);
          }
          if (value === "inherit")
            return color(
              element.parentElement!,
              getComputedStyle(element.parentElement!).color,
            );
          return parseColor(value).rgb;
        };
        const background = (element: Element): number[] => {
          const value = getComputedStyle(element).backgroundColor;
          if (element.parentElement == null)
            return color(element, variables["--oh-background"] ?? "#000000");
          if (!value || value === "rgba(0, 0, 0, 0)")
            return background(element.parentElement);
          const { rgb, alpha } = parseColor(value);
          if (alpha >= 1) return rgb;
          const parent = background(element.parentElement);
          return rgb.map(
            (channel, index) => channel * alpha + parent[index] * (1 - alpha),
          );
        };
        const luminance = (channels: number[]) => {
          const linear = channels.map((channel) =>
            channel <= 0.04045
              ? channel / 12.92
              : ((channel + 0.055) / 1.055) ** 2.4,
          );
          return linear[0] * 0.2126 + linear[1] * 0.7152 + linear[2] * 0.0722;
        };
        const contrast = (ink: number[], surface: number[]) => {
          const [dark, light] = [luminance(ink), luminance(surface)].sort(
            (a, b) => a - b,
          );
          return (light + 0.05) / (dark + 0.05);
        };
        const alert = viewer.querySelector(
          '[data-testid="markdown-alert-note"]',
        )!;
        for (const element of alert.querySelectorAll(
          "strong, h5, code, kbd, figcaption",
        )) {
          expect(
            contrast(
              color(element, getComputedStyle(element).color),
              background(element),
            ),
            `${key} ${element.textContent}`,
          ).toBeGreaterThanOrEqual(4.5);
        }
        for (const item of alert.querySelectorAll("li")) {
          let markerColor = getComputedStyle(item).color;
          for (const [, selector, declarations] of rules) {
            if (
              selector.includes("::marker") &&
              item.matches(
                selector
                  .replaceAll(" ::marker", " *")
                  .replaceAll("::marker", ""),
              )
            ) {
              markerColor =
                declarations.match(/(?:^|;)\s*color:\s*([^;]+);/)?.[1] ??
                markerColor;
            }
          }
          expect(
            contrast(color(item, markerColor), background(item)),
            `${key} ${item.textContent} marker`,
          ).toBeGreaterThanOrEqual(
            item.parentElement!.tagName === "OL" ? 4.5 : 3,
          );
        }
        const ordinary = screen.getByText("Ordinary emphasis");
        // jsdom 31 resolves the var() chain in computed colors. Compare the
        // element's computed color against the foreground it inherits from
        // the prose container, rather than a specific palette value.
        const ordinaryColor = getComputedStyle(ordinary).color;
        expect(color(ordinary, ordinaryColor)).toEqual(
          color(ordinary, getComputedStyle(ordinary.parentElement!).color),
        );
        const linked = screen.getByText("Linked emphasis");
        const linkedColor = getComputedStyle(linked).color;
        expect(color(linked, linkedColor)).toEqual(
          color(linked, getComputedStyle(linked.parentElement!).color),
        );
      }
    } finally {
      sheet.remove();
      document.body.removeAttribute("data-agent-server-ui");
      act(() => applyColorTheme(DEFAULT_COLOR_THEME));
    }
  });
});
