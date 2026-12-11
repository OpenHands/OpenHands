import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { CatalogErrors } from "#/components/features/marketplaces/catalog-errors";

describe("CatalogErrors", () => {
  it("renders nothing without errors", () => {
    const { container } = render(<CatalogErrors errors={[]} />);

    expect(container).toBeEmptyDOMElement();
  });

  it("names the entry, or the marketplace when no entry failed", () => {
    render(
      <CatalogErrors
        errors={[
          {
            marketplace: "acme",
            kind: "skill",
            entry: "skills/bad",
            message: "No SKILL.md",
          },
          {
            marketplace: "acme",
            kind: "agent_profile",
            entry: null,
            message: "Invalid glob",
          },
          { marketplace: "beta", kind: null, entry: null, message: "Offline" },
        ]}
      />,
    );

    const rows = screen.getAllByRole("listitem").map((row) => row.textContent);
    expect(rows).toEqual([
      "skills/bad (MARKETPLACES$KIND_SKILL): No SKILL.md",
      "acme (agent_profile): Invalid glob",
      "beta: Offline",
    ]);
  });
});
