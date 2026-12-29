import React from "react";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, describe, expect, it, vi } from "vitest";

import { MarkdownRenderer } from "#/components/features/markdown/markdown-renderer";
import { slugify } from "#/components/features/markdown/rehype-heading-ids";

const TOC = [
  "# Guide",
  "",
  "- [Setup](#setup)",
  "- [Usage & Tips](#usage--tips)",
  "- [Setup again](#setup-1)",
  "- [Raw anchor](#raw-target)",
  "- [Café](#café)",
  "- [Outside](https://example.com/docs#setup)",
  "",
  "## Setup",
  "",
  "First.",
  "",
  "## Usage & Tips",
  "",
  "Second.",
  "",
  "## Setup",
  "",
  'Third. <a id="raw-target"></a>Target.',
  "",
  "### Café",
].join("\n");

function renderToc(markdown = TOC) {
  return render(
    <MarkdownRenderer includeStandard includeHeadings inPageLinks>
      {markdown}
    </MarkdownRenderer>,
  );
}

function scrolledElements() {
  return vi
    .mocked(HTMLElement.prototype.scrollIntoView)
    .mock.contexts.map((el) => (el as HTMLElement).textContent);
}

afterEach(() => {
  vi.mocked(HTMLElement.prototype.scrollIntoView).mockClear();
});

describe("slugify", () => {
  it.each([
    ["Setup", "setup"],
    ["Usage & Tips", "usage--tips"],
    ["What's new?", "whats-new"],
    ["Café au lait", "café-au-lait"],
    ["snake_case", "snake_case"],
    ["API v2.1", "api-v21"],
  ])("turns %j into %j, as GitHub does", (heading, slug) => {
    expect(slugify(heading)).toBe(slug);
  });
});

describe("MarkdownRenderer inPageLinks", () => {
  it("gives each heading the id GitHub would give it", () => {
    renderToc();

    const ids = screen
      .getAllByRole("heading")
      .map((heading) => heading.getAttribute("id"));
    expect(ids).toEqual([
      "user-content-guide",
      "user-content-setup",
      "user-content-usage--tips",
      "user-content-setup-1",
      "user-content-café",
    ]);
  });

  it("keeps a heading id the author wrote", () => {
    renderToc('## Setup\n\n<h2 id="mine">Other</h2>');

    expect(screen.getByRole("heading", { name: "Setup" })).toHaveAttribute(
      "id",
      "user-content-setup",
    );
    expect(screen.getByRole("heading", { name: "Other" })).toHaveAttribute(
      "id",
      "user-content-mine",
    );
  });

  it("scrolls to the heading a table-of-contents link names", async () => {
    const user = userEvent.setup();
    renderToc();

    await user.click(screen.getByRole("link", { name: "Usage & Tips" }));

    expect(scrolledElements()).toEqual(["Usage & Tips"]);
  });

  it("scrolls to the second of two headings with the same text", async () => {
    const user = userEvent.setup();
    renderToc();
    const [firstSetup, secondSetup] = screen.getAllByRole("heading", {
      name: "Setup",
    });

    await user.click(screen.getByRole("link", { name: "Setup" }));
    await user.click(screen.getByRole("link", { name: "Setup again" }));

    const targets = vi
      .mocked(HTMLElement.prototype.scrollIntoView)
      .mock.contexts.map((el) => el);
    expect(targets).toEqual([firstSetup, secondSetup]);
  });

  it("scrolls to a heading with non-ASCII letters", async () => {
    const user = userEvent.setup();
    renderToc();

    await user.click(screen.getByRole("link", { name: "Café" }));

    expect(scrolledElements()).toEqual(["Café"]);
  });

  it("scrolls to an <a id> the author placed, shown as a span", async () => {
    const user = userEvent.setup();
    renderToc();

    await user.click(screen.getByRole("link", { name: "Raw anchor" }));

    const target = vi.mocked(HTMLElement.prototype.scrollIntoView).mock
      .contexts[0] as HTMLElement;
    expect(target.tagName).toBe("SPAN");
    expect(target).toHaveAttribute("id", "user-content-raw-target");
  });

  it("keeps the page and the address as they are, and opens no tab", async () => {
    const user = userEvent.setup();
    const open = vi.spyOn(window, "open").mockImplementation(() => null);
    const before = window.location.href;
    renderToc();
    const link = screen.getByRole("link", { name: "Setup" });

    await user.click(link);

    expect(link).not.toHaveAttribute("target");
    expect(window.location.href).toBe(before);
    expect(open).not.toHaveBeenCalled();
    open.mockRestore();
  });

  it("does nothing when a link names no heading", async () => {
    const user = userEvent.setup();
    renderToc("[Nowhere](#missing)\n\n## Setup");

    await user.click(screen.getByRole("link", { name: "Nowhere" }));

    expect(HTMLElement.prototype.scrollIntoView).not.toHaveBeenCalled();
  });

  it("leaves a click with a modifier key to the browser", async () => {
    const user = userEvent.setup();
    renderToc();

    await user.keyboard("{Control>}");
    await user.click(screen.getByRole("link", { name: "Setup" }));
    await user.keyboard("{/Control}");

    expect(HTMLElement.prototype.scrollIntoView).not.toHaveBeenCalled();
  });

  it("still opens an outside link in a new tab", () => {
    renderToc();

    expect(screen.getByRole("link", { name: "Outside" })).toHaveAttribute(
      "target",
      "_blank",
    );
    expect(screen.getByRole("link", { name: "Outside" })).toHaveAttribute(
      "rel",
      "noopener noreferrer",
    );
  });

  it("keeps ids from reaching a page that did not ask for in-page links", () => {
    render(
      <MarkdownRenderer includeStandard includeHeadings>
        {TOC}
      </MarkdownRenderer>,
    );

    expect(screen.getByRole("heading", { name: "Guide" })).not.toHaveAttribute(
      "id",
    );
    expect(screen.getByRole("link", { name: "Setup" })).toHaveAttribute(
      "target",
      "_blank",
    );
  });

  it("cannot let an author id take the place of an app element", () => {
    renderToc('<h2 id="root">Hijack</h2>');

    expect(screen.getByRole("heading", { name: "Hijack" })).toHaveAttribute(
      "id",
      "user-content-root",
    );
    expect(document.getElementById("root")).toBeNull();
  });
});
