import { describe, expect, it } from "vitest";
import {
  AGENT_SERVER_UI_SCOPE_SELECTOR,
  transformAgentServerUISelector,
} from "#/styles/agent-server-ui-style-scope";

describe("transformAgentServerUISelector", () => {
  it("prefixes ordinary selectors under the scoped root", () => {
    expect(
      transformAgentServerUISelector(
        AGENT_SERVER_UI_SCOPE_SELECTOR,
        ".button-base",
        `${AGENT_SERVER_UI_SCOPE_SELECTOR} .button-base`,
      ),
    ).toBe(`${AGENT_SERVER_UI_SCOPE_SELECTOR} .button-base`);
  });

  it("keeps only the exact owned drag-image shell outside the root", () => {
    const selector = "[data-agent-server-ui-drag-image]";
    expect(
      transformAgentServerUISelector(
        AGENT_SERVER_UI_SCOPE_SELECTOR,
        selector,
        `${AGENT_SERVER_UI_SCOPE_SELECTOR} ${selector}`,
      ),
    ).toBe(selector);
  });

  it.each([
    "[data-agent-server-ui-drag-image] .truncate",
    "[data-agent-server-ui-drag-image]:hover",
    "[data-agent-server-ui-drag-image-other]",
    '[data-agent-server-ui-drag-image="true"]',
    ".host [data-agent-server-ui-drag-image]",
    ".other",
  ])("still scopes selectors other than the exact shell: %s", (selector) => {
    const prefixed = `${AGENT_SERVER_UI_SCOPE_SELECTOR} ${selector}`;
    expect(
      transformAgentServerUISelector(
        AGENT_SERVER_UI_SCOPE_SELECTOR,
        selector,
        prefixed,
      ),
    ).toBe(prefixed);
  });

  it("replaces :host selectors with the scoped root", () => {
    expect(
      transformAgentServerUISelector(
        AGENT_SERVER_UI_SCOPE_SELECTOR,
        ":host",
        `${AGENT_SERVER_UI_SCOPE_SELECTOR} :host`,
      ),
    ).toBe(AGENT_SERVER_UI_SCOPE_SELECTOR);
  });

  it.each([":root", "body", "html"])(
    "maps %s selectors directly to the scoped root",
    (selector) => {
      expect(
        transformAgentServerUISelector(
          AGENT_SERVER_UI_SCOPE_SELECTOR,
          selector,
          `${AGENT_SERVER_UI_SCOPE_SELECTOR} ${selector}`,
        ),
      ).toBe(AGENT_SERVER_UI_SCOPE_SELECTOR);
    },
  );

  it("does not double-prefix selectors that are already scoped", () => {
    const selector = `${AGENT_SERVER_UI_SCOPE_SELECTOR} .xterm`;

    expect(
      transformAgentServerUISelector(
        AGENT_SERVER_UI_SCOPE_SELECTOR,
        selector,
        `${AGENT_SERVER_UI_SCOPE_SELECTOR} ${selector}`,
      ),
    ).toBe(selector);
  });
});
