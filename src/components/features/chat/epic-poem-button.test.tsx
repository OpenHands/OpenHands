import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EpicPoemButton } from "./epic-poem-button";

vi.mock("#/contexts/active-backend-context", () => ({
  useActiveBackend: () => ({
    backend: { kind: "cloud", id: "test-cloud" },
  }),
}));

const callCloudProxyMock = vi.hoisted(() => vi.fn());
vi.mock("#/api/cloud/proxy", () => ({
  callCloudProxy: callCloudProxyMock,
}));

afterEach(() => {
  vi.clearAllMocks();
});

describe("EpicPoemButton", () => {
  it("fetches the poem name and calls onPoemName with it", async () => {
    callCloudProxyMock.mockResolvedValue({ name: "The Preview Epic" });
    const onPoemName = vi.fn();
    render(<EpicPoemButton onPoemName={onPoemName} />);
    fireEvent.click(screen.getByTestId("epic-poem-button"));
    await waitFor(() => expect(onPoemName).toHaveBeenCalledWith("The Preview Epic"));
    expect(callCloudProxyMock).toHaveBeenCalledWith(
      expect.objectContaining({
        method: "GET",
        path: "/api/v1/epic-poem/name",
      }),
    );
  });

  it("falls back to the default name when the lookup fails", async () => {
    callCloudProxyMock.mockRejectedValue(new Error("network"));
    const onPoemName = vi.fn();
    render(<EpicPoemButton onPoemName={onPoemName} />);
    fireEvent.click(screen.getByTestId("epic-poem-button"));
    await waitFor(() =>
      expect(onPoemName).toHaveBeenCalledWith("The OpenHands Epic"),
    );
  });

  it("is disabled while loading", async () => {
    callCloudProxyMock.mockReturnValue(new Promise(() => {})); // never resolves
    render(<EpicPoemButton />);
    const button = screen.getByTestId("epic-poem-button") as HTMLButtonElement;
    fireEvent.click(button);
    await waitFor(() => expect(button.disabled).toBe(true));
  });
});
