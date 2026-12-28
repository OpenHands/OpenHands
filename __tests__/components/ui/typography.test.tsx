import { render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { Typography, Text, Paragraph } from "#/ui/typography";

describe("Body Typography", () => {
  it("keeps inline and paragraph semantics, nested content and test identifiers with appearance variants", () => {
    // Arrange / Act
    render(
      <>
        <Text
          testId="inline-copy"
          size="xs"
          weight="medium"
          family="mono"
          leading="4"
          tracking="metadata"
          casing="uppercase"
        >
          <a href="#details">View details</a>
        </Text>
        <Paragraph testId="paragraph-copy" size="xs" leading="5">
          Description
        </Paragraph>
        <Typography.Text testId="attached-copy" size="menuDetail">
          Attached copy
        </Typography.Text>
        <Typography variant="p" testId="generic-copy" weight="bold">
          Generic copy
        </Typography>
      </>,
    );

    // Assert
    const inline = screen.getByTestId("inline-copy");
    expect(inline.tagName).toBe("SPAN");
    expect(
      within(inline).getByRole("link", { name: "View details" }),
    ).toHaveAttribute("href", "#details");
    expect(screen.getByTestId("paragraph-copy").tagName).toBe("P");
    expect(screen.getByTestId("attached-copy").tagName).toBe("SPAN");
    expect(screen.getByTestId("generic-copy").tagName).toBe("P");
  });
});
