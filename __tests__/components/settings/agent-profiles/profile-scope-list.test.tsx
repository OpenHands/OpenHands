import { render, screen } from "@testing-library/react";
import { describe, expect, it, vi } from "vitest";
import { ProfileScopeList } from "#/components/features/settings/agent-profiles/profile-scope-list";

describe("ProfileScopeList", () => {
  it("lets a long name truncate beside its delete button", () => {
    const longName = "OPENHANDS_AUTOMATION_API_KEY_WITH_A_VERY_LONG_SUFFIX";
    render(
      <ProfileScopeList
        testId="qa-scope"
        items={[{ name: longName }]}
        selected={[longName]}
        onToggle={vi.fn()}
        onDelete={vi.fn()}
        deletableNames={[longName]}
      />,
    );

    const name = screen.getByTitle(longName);
    expect(name).toHaveClass("block", "truncate");

    // Every box between the switch label and the name can shrink, so the
    // ellipsis appears instead of the text running under the delete button.
    const label = name.closest("label");
    expect(label).toHaveClass("min-w-0", "max-w-full");
    let node = name.parentElement;
    while (node && node !== label) {
      expect(node).toHaveClass("min-w-0");
      node = node.parentElement;
    }
  });
});
