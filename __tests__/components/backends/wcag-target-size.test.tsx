import { describe, expect, it, vi } from "vitest";
import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { ActiveBackendProvider } from "#/contexts/active-backend-context";
import { SegmentedToggle } from "#/components/features/files-tab/segmented-toggle";
import { BackendConnectionOptions } from "#/components/features/backends/backend-form-modal";
import { CheckBackendStep } from "#/components/features/onboarding/steps/check-backend-step";

vi.mock("#/hooks/query/use-backends-health", () => ({
  useBackendsHealth: () =>
    new Proxy({}, { get: () => ({ isConnected: true }) }),
}));

describe("WCAG 2.5.8 minimum target size (24px / min-h-6) for backend controls", () => {
  it("applies min-h-6 and min-w-6 to SegmentedToggle radio options and updates selection", async () => {
    const user = userEvent.setup();
    const onChange = vi.fn();

    render(
      <SegmentedToggle
        value="local"
        options={[
          { value: "local", label: "Local" },
          { value: "cloud", label: "Cloud" },
        ]}
        onChange={onChange}
        ariaLabel="Backend type"
        testId="onboarding-backend-kind"
      />,
    );

    const localBtn = screen.getByTestId("onboarding-backend-kind-option-local");
    const cloudBtn = screen.getByTestId("onboarding-backend-kind-option-cloud");

    expect(localBtn).toHaveClass("min-h-6", "min-w-6");
    expect(cloudBtn).toHaveClass("min-h-6", "min-w-6");
    expect(localBtn).toHaveAttribute("aria-checked", "true");
    expect(cloudBtn).toHaveAttribute("aria-checked", "false");

    await user.click(cloudBtn);
    expect(onChange).toHaveBeenCalledWith("cloud");
  });

  it("applies min-h-6 to the Cloud Advanced disclosure and toggles aria-expanded", async () => {
    const user = userEvent.setup();

    render(
      <BackendConnectionOptions
        onConnected={vi.fn()}
        testIdRoot="add-backend"
      />,
    );

    const advancedBtn = screen.getByTestId("add-backend-advanced-toggle");
    expect(advancedBtn).toHaveClass("min-h-6");
    expect(advancedBtn).toHaveAttribute("aria-expanded", "false");

    await user.click(advancedBtn);
    expect(advancedBtn).toHaveAttribute("aria-expanded", "true");
  });

  it("applies min-h-6 to the onboarding Show/Hide configuration disclosure", async () => {
    const user = userEvent.setup();
    const queryClient = new QueryClient({
      defaultOptions: {
        queries: { retry: false },
        mutations: { retry: false },
      },
    });

    render(
      <QueryClientProvider client={queryClient}>
        <ActiveBackendProvider>
          <CheckBackendStep onNext={vi.fn()} />
        </ActiveBackendProvider>
      </QueryClientProvider>,
    );

    const showConfigBtn = screen.getByTestId(
      "onboarding-backend-show-configuration",
    );
    expect(showConfigBtn).toHaveClass("min-h-6");
    expect(showConfigBtn).toHaveAttribute("aria-expanded", "false");

    await user.click(showConfigBtn);
    expect(showConfigBtn).toHaveAttribute("aria-expanded", "true");
  });
});
