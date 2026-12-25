import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { compile } from "@tailwindcss/node";
import { parse } from "postcss";
import {
  act,
  fireEvent,
  screen,
  waitFor,
  within,
} from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { CommandMenu } from "#/components/features/command-menu/command-menu";
import { CommandMenuTrigger } from "#/components/features/command-menu/command-menu-trigger";
import { COMMAND_MENU_ROUTE } from "#/components/features/command-menu/command-menu-items";
import { getInterfaceCopy } from "#/manifests/automation-interface";
import {
  NavigationProvider,
  type NavigationContextValue,
} from "#/context/navigation-context";
import { ConversationCardActions } from "#/components/features/conversation-panel/conversation-card/conversation-card-actions";
import { useCommandMenuStore } from "#/stores/command-menu-store";
import { useSidebarStore } from "#/stores/sidebar-store";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import {
  setActiveSelection,
  setRegisteredBackends,
} from "#/api/backend-registry/active-store";
import { renderWithProviders } from "../../../../test-utils";

vi.mock("react-i18next", async (importOriginal) => ({
  ...(await importOriginal<typeof import("react-i18next")>()),
  useTranslation: (namespace?: string) => ({
    t: (key: string) =>
      namespace === "openhands" ? key : `missing-namespace:${key}`,
    i18n: {
      language: "en",
      exists: () => false,
    },
  }),
}));

const OPEN_LABEL_KEY = "COMMAND_MENU$OPEN_LABEL";
const SEARCH_LABEL_KEY = "COMMAND_MENU$SEARCH_LABEL";
const CLEAR_SEARCH_LABEL_KEY = "COMMAND_MENU$CLEAR_SEARCH_LABEL";
const NO_RESULTS_TITLE_KEY = "COMMAND_MENU$NO_RESULTS_TITLE";
const NAVIGATION_GROUP_KEY = "COMMAND_MENU$GROUP_NAVIGATION";
const SETTINGS_GROUP_KEY = "COMMAND_MENU$GROUP_SETTINGS";
const ACTIONS_GROUP_KEY = "COMMAND_MENU$GROUP_ACTIONS";
// The automation interface manifest owns the automations command's copy, so
// its title renders as the manifest literal rather than a translation key.
const AUTOMATIONS_TITLE_KEY = getInterfaceCopy().commandMenuTitle;
const NEW_CHAT_TITLE_KEY = "COMMAND_MENU$NEW_CHAT_TITLE";
const AGENT_SETTINGS_TITLE_KEY = "COMMAND_MENU$AGENT_SETTINGS_TITLE";
const TOGGLE_SIDEBAR_TITLE_KEY = "COMMAND_MENU$TOGGLE_SIDEBAR_TITLE";
const APPLE_SHORTCUT_KEY = "COMMAND_MENU$SHORTCUT";
const CTRL_SHORTCUT_KEY = "COMMAND_MENU$SHORTCUT_CTRL";
const MAC_USER_AGENT =
  "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36";
const IPHONE_USER_AGENT =
  "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1";
const LINUX_USER_AGENT =
  "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36";
const WINDOWS_USER_AGENT =
  "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36";
const SEARCH_INPUT_ID = "command-menu-search";
const RESULTS_LISTBOX_ID = "command-menu-results";
const NEW_CHAT_OPTION_ID = "command-menu-option-new-chat";

const navigateMock = vi.fn();

function renderCommandMenu(navigate = navigateMock) {
  const view = renderWithProviders(<CommandMenu />, {
    navigation: { navigate },
  });

  return { ...view, navigate };
}

function withNavigation(navigate: NavigationContextValue["navigate"]) {
  return (
    <NavigationProvider
      value={{
        currentPath: "/",
        conversationId: null,
        isNavigating: false,
        navigate,
      }}
    >
      <CommandMenu />
    </NavigationProvider>
  );
}

beforeEach(() => {
  navigateMock.mockReset();
  window.localStorage.clear();
  setRegisteredBackends([]);
  setActiveSelection(null);
  useCommandMenuStore.setState({ isOpen: false });
  useSidebarStore.setState({ collapsed: false });
});

describe("CommandMenu", () => {
  it("updates backend-specific settings when switching Local to Cloud and back without remounting", async () => {
    setRegisteredBackends([
      {
        id: "local",
        name: "Local",
        kind: "local",
        host: "http://local.test",
        apiKey: "",
      },
      {
        id: "cloud",
        name: "Cloud",
        kind: "cloud",
        host: "https://cloud.test",
        apiKey: "",
      },
    ]);
    setActiveSelection({ backendId: "local", orgId: null });
    renderWithProviders(
      <ActiveBackendProvider>
        <CommandMenu />
      </ActiveBackendProvider>,
    );
    fireEvent.keyDown(window, { key: "k", metaKey: true });
    const experimental = "NAV_EXPERIMENTAL";
    const condenser = "CONDENSER_SETTINGS_TITLE";
    expect(
      await screen.findByRole("option", { name: new RegExp(experimental) }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("option", { name: new RegExp(condenser) }),
    ).not.toBeInTheDocument();

    act(() => setActiveSelection({ backendId: "cloud", orgId: "qa-org" }));
    expect(
      screen.queryByRole("option", { name: new RegExp(experimental) }),
    ).not.toBeInTheDocument();
    expect(
      await screen.findByRole("option", { name: new RegExp(condenser) }),
    ).toBeInTheDocument();

    act(() => setActiveSelection({ backendId: "local", orgId: null }));
    expect(
      await screen.findByRole("option", { name: new RegExp(experimental) }),
    ).toBeInTheDocument();
    expect(
      screen.queryByRole("option", { name: new RegExp(condenser) }),
    ).not.toBeInTheDocument();
  });

  it("opens from the global command-k shortcut and closes with escape", async () => {
    renderCommandMenu();

    fireEvent.keyDown(window, { key: "k", metaKey: true });

    const searchInput = await screen.findByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    await waitFor(() => expect(searchInput).toHaveFocus());
    expect(screen.getByTestId("command-menu")).toBeInTheDocument();

    await userEvent.keyboard("{Escape}");

    await waitFor(() => {
      expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    });
  });

  it("closes with escape while a command option has focus", async () => {
    const user = userEvent.setup();
    renderCommandMenu();
    fireEvent.keyDown(window, { key: "k", ctrlKey: true });
    const searchInput = await screen.findByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    await waitFor(() => expect(searchInput).toHaveFocus());

    await user.tab();
    expect(document.activeElement?.id).toBe(NEW_CHAT_OPTION_ID);
    await user.keyboard("{Escape}");

    expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
  });

  it("returns focus to the element that had it before opening", async () => {
    const user = userEvent.setup();
    renderWithProviders(
      <>
        <textarea data-testid="composer" />
        <CommandMenu />
      </>,
      { navigation: { navigate: navigateMock } },
    );
    const composer = screen.getByTestId("composer");
    composer.focus();

    await user.keyboard("{Control>}k{/Control}");
    const searchInput = await screen.findByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    await waitFor(() => expect(searchInput).toHaveFocus());
    await user.keyboard("{Escape}");

    expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    expect(composer).toHaveFocus();
  });

  it("closes itself, not a card menu left open underneath, on Escape", async () => {
    const user = userEvent.setup();
    const onContextMenuToggle = vi.fn();
    renderWithProviders(
      <>
        <textarea data-testid="composer" />
        <ConversationCardActions
          contextMenuOpen
          onContextMenuToggle={onContextMenuToggle}
          onDelete={vi.fn()}
        />
        <CommandMenu />
      </>,
      { navigation: { navigate: navigateMock } },
    );
    const composer = screen.getByTestId("composer");
    composer.focus();

    await user.keyboard("{Control>}k{/Control}");
    const searchInput = await screen.findByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    await waitFor(() => expect(searchInput).toHaveFocus());
    await user.keyboard("{Escape}");

    expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    expect(onContextMenuToggle).not.toHaveBeenCalled();
    expect(screen.getByTestId("context-menu")).toBeInTheDocument();
    expect(screen.getByTestId("ellipsis-button")).not.toHaveFocus();
    expect(composer).toHaveFocus();

    // The next Escape reaches the card menu.
    await user.keyboard("{Escape}");
    expect(onContextMenuToggle).toHaveBeenCalledWith(false);
  });

  it("opens from the global ctrl-k shortcut", async () => {
    renderCommandMenu();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });

    const searchInput = await screen.findByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    await waitFor(() => expect(searchInput).toHaveFocus());
  });

  it("ignores unmodified and unrelated global shortcuts", () => {
    renderCommandMenu();

    fireEvent.keyDown(window, { key: "k" });
    fireEvent.keyDown(window, { key: "x", metaKey: true });

    expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    expect(useCommandMenuStore.getState().isOpen).toBe(false);
  });

  it("removes the global shortcut listener when unmounted", () => {
    const { unmount } = renderCommandMenu();
    unmount();

    fireEvent.keyDown(window, { key: "k", ctrlKey: true });

    expect(useCommandMenuStore.getState().isOpen).toBe(false);
  });

  it("filters commands by page and setting keywords", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "agent",
    );

    expect(screen.getByText(AGENT_SETTINGS_TITLE_KEY)).toBeInTheDocument();
    expect(screen.queryByText(NEW_CHAT_TITLE_KEY)).not.toBeInTheDocument();
    expect(screen.getByText(SETTINGS_GROUP_KEY)).toBeInTheDocument();
    expect(screen.queryByText(NAVIGATION_GROUP_KEY)).not.toBeInTheDocument();
    expect(screen.queryByText(ACTIONS_GROUP_KEY)).not.toBeInTheDocument();
  });

  it("finds the page where provider connections are managed", async () => {
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "connection",
    );
    const option = screen.getByRole("option", {
      name: /COMMAND_MENU\$PROVIDER_CONNECTIONS_SETTINGS_TITLE/,
    });
    expect(screen.queryByText(NEW_CHAT_TITLE_KEY)).not.toBeInTheDocument();

    await userEvent.click(option);

    expect(navigate).toHaveBeenCalledWith(COMMAND_MENU_ROUTE.agentSettings);
  });

  it("keeps translated search fields separated", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "titlecommand",
    );

    expect(screen.getByText(NO_RESULTS_TITLE_KEY)).toBeInTheDocument();
  });

  it("navigates to the selected command and closes the menu", async () => {
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();

    await userEvent.click(screen.getByText(AUTOMATIONS_TITLE_KEY));

    expect(navigate).toHaveBeenCalledWith(COMMAND_MENU_ROUTE.automations);
    await waitFor(() => {
      expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    });
  });

  it("hides the cloud-only Model Router settings page on a local backend", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "meta_llm",
    );
    expect(screen.getByText(NO_RESULTS_TITLE_KEY)).toBeInTheDocument();
  });

  it("finds the agent context settings page and opens it", async () => {
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "agent_context",
    );
    await userEvent.keyboard("{Enter}");

    expect(navigate).toHaveBeenCalledWith(
      COMMAND_MENU_ROUTE.agentContextSettings,
    );
    await waitFor(() => {
      expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    });
  });

  it("supports arrow-key navigation and enter selection", async () => {
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });

    await userEvent.type(searchInput, "settings");
    await userEvent.keyboard("{ArrowDown}{ArrowUp}{Enter}");

    expect(navigate).toHaveBeenCalledWith(COMMAND_MENU_ROUTE.settings);
    await waitFor(() => {
      expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument();
    });
  });

  it("wraps arrow-up navigation from the first to the last command", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    const options = screen.getAllByRole("option");

    await userEvent.type(searchInput, "{arrowup}");

    expect(options.at(-1)).toHaveAttribute("aria-selected", "true");
    expect(searchInput).toHaveAttribute(
      "aria-activedescendant",
      options.at(-1)?.id,
    );
  });

  it("runs local actions from the menu", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    await userEvent.type(
      screen.getByRole("combobox", { name: SEARCH_LABEL_KEY }),
      "toggle",
    );
    await userEvent.click(screen.getByText(TOGGLE_SIDEBAR_TITLE_KEY));

    expect(useSidebarStore.getState().collapsed).toBe(true);
  });

  it("shows an empty state and ignores selection keys when nothing matches", async () => {
    const user = userEvent.setup();
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });

    await user.type(searchInput, "no matching command");

    expect(screen.getByText(NO_RESULTS_TITLE_KEY)).toBeInTheDocument();
    expect(searchInput).not.toHaveAttribute("aria-activedescendant");

    await user.keyboard("{ArrowDown}{ArrowUp}{Enter}");

    expect(navigate).not.toHaveBeenCalled();
    expect(screen.getByTestId("command-menu")).toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: CLEAR_SEARCH_LABEL_KEY }),
    );

    const firstOption = screen.getAllByRole("option")[0];
    expect(firstOption).toHaveAttribute("aria-selected", "true");
    expect(searchInput).toHaveAttribute(
      "aria-activedescendant",
      NEW_CHAT_OPTION_ID,
    );
  });

  it("scrolls the newly active option into view", () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    const options = screen.getAllByRole("option");
    const nextOption = options[1];
    const scrollIntoView = vi.fn();
    Object.defineProperty(nextOption, "scrollIntoView", {
      configurable: true,
      value: scrollIntoView,
    });

    fireEvent.keyDown(searchInput, { key: "ArrowDown" });

    expect(searchInput).toHaveAttribute("id", SEARCH_INPUT_ID);
    expect(searchInput).toHaveAttribute("aria-controls", RESULTS_LISTBOX_ID);
    expect(screen.getByRole("listbox")).toHaveAttribute(
      "id",
      RESULTS_LISTBOX_ID,
    );
    expect(options[0]).toHaveAttribute("id", NEW_CHAT_OPTION_ID);
    expect(options[0]).toHaveAttribute("aria-selected", "false");
    expect(nextOption).toHaveAttribute("aria-selected", "true");
    expect(searchInput).toHaveAttribute("aria-activedescendant", nextOption.id);
    expect(scrollIntoView).toHaveBeenCalledWith({ block: "nearest" });
  });

  it("preserves and clamps pointer selection when filtering", async () => {
    const user = userEvent.setup();
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    const allOptions = screen.getAllByRole("option");

    await user.hover(allOptions[1]);
    expect(allOptions[1]).toHaveAttribute("aria-selected", "true");
    await user.hover(allOptions.at(-1) as HTMLElement);
    expect(allOptions.at(-1)).toHaveAttribute("aria-selected", "true");

    await user.type(searchInput, "settings");

    const filteredOptions = screen.getAllByRole("option");
    expect(filteredOptions.length).toBeLessThan(allOptions.length);
    expect(filteredOptions.at(-1)).toHaveAttribute("aria-selected", "true");
    expect(searchInput).toHaveAttribute(
      "aria-activedescendant",
      filteredOptions.at(-1)?.id,
    );
  });

  it("clears the search and restores the full command list", async () => {
    const user = userEvent.setup();
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });

    await user.type(searchInput, "secrets");
    expect(screen.queryByText(NEW_CHAT_TITLE_KEY)).not.toBeInTheDocument();

    await user.click(
      screen.getByRole("button", { name: CLEAR_SEARCH_LABEL_KEY }),
    );

    expect(searchInput).toHaveValue("");
    expect(searchInput).toHaveFocus();
    expect(screen.getByText(NEW_CHAT_TITLE_KEY)).toBeInTheDocument();
    expect(
      screen.queryByRole("button", { name: CLEAR_SEARCH_LABEL_KEY }),
    ).not.toBeInTheDocument();
  });

  it("resets search and selection after closing and reopening", async () => {
    const user = userEvent.setup();
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    const searchInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    const optionCount = screen.getAllByRole("option").length;

    await user.type(searchInput, "secrets");
    await user.keyboard("{Escape}");
    await waitFor(() =>
      expect(screen.queryByTestId("command-menu")).not.toBeInTheDocument(),
    );

    act(() => useCommandMenuStore.getState().open());

    const reopenedInput = screen.getByRole("combobox", {
      name: SEARCH_LABEL_KEY,
    });
    expect(reopenedInput).toHaveValue("");
    expect(screen.getAllByRole("option")).toHaveLength(optionCount);
    expect(screen.getAllByRole("option")[0]).toHaveAttribute(
      "aria-selected",
      "true",
    );
  });

  it("uses the latest navigation context when a command runs", async () => {
    const firstNavigate = vi.fn();
    const latestNavigate = vi.fn();
    useCommandMenuStore.getState().open();
    const { rerender } = renderWithProviders(withNavigation(firstNavigate));

    rerender(withNavigation(latestNavigate));
    await userEvent.click(screen.getByText(AUTOMATIONS_TITLE_KEY));

    expect(firstNavigate).not.toHaveBeenCalled();
    expect(latestNavigate).toHaveBeenCalledWith(COMMAND_MENU_ROUTE.automations);
  });

  it("renders navigation commands as links and local actions as buttons", () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    expect(screen.getByText(NEW_CHAT_TITLE_KEY).closest("a")).toHaveAttribute(
      "href",
      COMMAND_MENU_ROUTE.conversations,
    );
    expect(
      screen.getByText(TOGGLE_SIDEBAR_TITLE_KEY).closest("button"),
    ).toHaveAttribute("type", "button");
  });

  it("exposes command groups with accessible names", () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();

    const navigationGroup = screen.getByRole("group", {
      name: NAVIGATION_GROUP_KEY,
    });

    expect(
      within(navigationGroup).getByRole("option", {
        name: (name) => name.includes(NEW_CHAT_TITLE_KEY),
      }),
    ).toBeInTheDocument();
  });

  it("compiles the palette geometry, effects and inherited hint typography", async () => {
    useCommandMenuStore.getState().open();
    renderCommandMenu();
    renderWithProviders(<CommandMenuTrigger collapsed={false} />);
    const dialog = screen.getByRole("dialog");
    const backdrop = dialog.children[0] as HTMLElement;
    const surface = dialog.children[1] as HTMLElement;
    const [activeOption, inactiveOption] = screen.getAllByRole("option");
    const heading = screen.getByText(NAVIGATION_GROUP_KEY);
    const shortcut = surface.querySelector("kbd")!;
    const resultHint = activeOption.lastElementChild!;
    const footer = screen.getByText("COMMAND_MENU$FOOTER_HINT");
    const triggerHint = screen
      .getByTestId("command-menu-trigger")
      .querySelector("kbd")!;
    const elements = [
      dialog,
      backdrop,
      surface,
      activeOption,
      inactiveOption,
      heading,
      shortcut,
      resultHint,
      footer,
      triggerHint,
    ];
    const compiler = await compile(
      await readFile(resolve("src/tailwind.css"), "utf8"),
      { base: resolve("src"), onDependency: () => {} },
    );
    const stylesheet = parse(
      compiler.build(elements.flatMap((element) => [...element.classList])),
    );
    const declarations = (element: Element) => {
      const selectors = [...element.classList].map(
        (name) => `.${name.replace(/([^\w-])/g, "\\$1")}`,
      );
      const values: Record<string, string> = {};
      stylesheet.walkRules((rule) => {
        if (rule.selectors.some((selector) => selectors.includes(selector))) {
          rule.walkDecls(({ prop, value }) => {
            values[prop] = value;
          });
        }
      });
      return values;
    };

    expect(declarations(dialog)).toMatchObject({
      "z-index": "70",
      "padding-top": "10vh",
    });
    expect(declarations(surface)["max-height"]).toBe("min(720px, 78vh)");
    const blur = declarations(backdrop);
    expect(blur["--tw-backdrop-blur"]).toBe("blur(2px)");
    expect(blur["backdrop-filter"]).toContain("var(--tw-backdrop-blur, )");
    expect(blur["backdrop-filter"]).toContain(
      "var(--tw-backdrop-brightness, )",
    );
    expect(blur["-webkit-backdrop-filter"]).toBe(blur["backdrop-filter"]);
    const panelShadow = declarations(surface);
    expect(panelShadow["--tw-shadow"]).toContain("0 24px 90px");
    expect(panelShadow["--tw-shadow"]).toContain("rgba(0,0,0,0.52)");
    expect(panelShadow["--tw-shadow"]).toContain("rgba(255,255,255,0.03)");
    const selectionShadow = declarations(activeOption);
    expect(selectionShadow["--tw-shadow"]).toContain(
      "color-mix(in srgb,var(--oh-contrast) 8%,transparent)",
    );
    expect(selectionShadow["--tw-shadow"]).toContain("inset");
    for (const shadow of [panelShadow, selectionShadow]) {
      expect(shadow["box-shadow"]).toBe(
        "var(--tw-inset-shadow), var(--tw-inset-ring-shadow), var(--tw-ring-offset-shadow), var(--tw-ring-shadow), var(--tw-shadow)",
      );
    }
    expect(declarations(inactiveOption)["box-shadow"]).toBeUndefined();
    for (const [element, size, tracking] of [
      [heading, "11px", "0.18em"],
      [shortcut, "11px", "0.18em"],
      [resultHint, "10px", "0.14em"],
      [triggerHint, "10px", "0.12em"],
      [footer, "11px", undefined],
    ] as const) {
      const typography = declarations(element);
      expect(typography["font-size"]).toBe(size);
      expect(typography["line-height"]).toBeUndefined();
      expect(typography["letter-spacing"]).toBe(tracking);
      expect(typography["--tw-tracking"]).toBe(tracking);
    }
  });

  it("leaves modified command links to native browser behavior", () => {
    useCommandMenuStore.getState().open();
    const { navigate } = renderCommandMenu();
    const commandLink = screen.getByText(NEW_CHAT_TITLE_KEY).closest("a");
    expect(commandLink).not.toBeNull();
    commandLink?.addEventListener("click", (event) => event.preventDefault(), {
      once: true,
    });

    fireEvent.click(commandLink as HTMLAnchorElement, { metaKey: true });

    expect(navigate).not.toHaveBeenCalled();
    expect(screen.getByTestId("command-menu")).toBeInTheDocument();
  });

  it("does not render the browser portal when open during server rendering", async () => {
    const serverStoreState = {
      isOpen: true,
      open: () => undefined,
      close: () => undefined,
      toggle: () => undefined,
    };
    vi.resetModules();
    vi.doMock("#/stores/command-menu-store", () => ({
      useCommandMenuStore: (
        selector: (state: typeof serverStoreState) => unknown,
      ) => selector(serverStoreState),
    }));
    const { CommandMenu: ServerCommandMenu } =
      await import("#/components/features/command-menu/command-menu");
    const originalDocument = globalThis.document;
    Object.defineProperty(globalThis, "document", {
      configurable: true,
      value: undefined,
    });

    try {
      expect(
        renderToStaticMarkup(
          <QueryClientProvider client={new QueryClient()}>
            <ServerCommandMenu />
          </QueryClientProvider>,
        ),
      ).toBe("");
    } finally {
      Object.defineProperty(globalThis, "document", {
        configurable: true,
        value: originalDocument,
      });
      vi.doUnmock("#/stores/command-menu-store");
      vi.resetModules();
    }
  });
});

describe("the command menu shortcut hint", () => {
  afterEach(() => {
    vi.restoreAllMocks();
  });

  it.each([
    ["macOS", MAC_USER_AGENT, APPLE_SHORTCUT_KEY],
    ["iOS", IPHONE_USER_AGENT, APPLE_SHORTCUT_KEY],
    ["Linux", LINUX_USER_AGENT, CTRL_SHORTCUT_KEY],
    ["Windows", WINDOWS_USER_AGENT, CTRL_SHORTCUT_KEY],
  ])(
    "on %s reads the same in the sidebar trigger and the menu header",
    (_platform, userAgent, expectedShortcutKey) => {
      // Arrange
      vi.spyOn(window.navigator, "userAgent", "get").mockReturnValue(userAgent);
      useCommandMenuStore.getState().open();

      // Act
      renderWithProviders(
        <>
          <CommandMenuTrigger collapsed={false} />
          <CommandMenu />
        </>,
      );

      // Assert
      expect(
        within(screen.getByRole("button", { name: OPEN_LABEL_KEY })).getByText(
          expectedShortcutKey,
        ),
      ).toBeInTheDocument();
      expect(
        within(screen.getByTestId("command-menu")).getByText(
          expectedShortcutKey,
        ),
      ).toBeInTheDocument();
    },
  );
});

describe("CommandMenuTrigger", () => {
  it("opens the command menu from the sidebar trigger", async () => {
    renderWithProviders(
      <>
        <CommandMenuTrigger collapsed={false} />
        <CommandMenu />
      </>,
    );

    await userEvent.click(screen.getByRole("button", { name: OPEN_LABEL_KEY }));

    expect(
      await screen.findByRole("combobox", { name: SEARCH_LABEL_KEY }),
    ).toBeInTheDocument();
  });
});
