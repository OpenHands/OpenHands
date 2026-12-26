import { describe, it, expect, beforeEach, afterEach, vi } from "vitest";
import { renderHook } from "@testing-library/react";
import { useAgentNotification } from "#/hooks/use-agent-notification";
import { AgentState } from "#/types/agent-state";
import { useDesktopNotificationsStore } from "#/stores/desktop-notifications-store";

// Mock useSettings to control the sound notification setting
vi.mock("#/hooks/query/use-settings", () => ({
  useSettings: vi.fn().mockReturnValue({
    data: { enable_sound_notifications: true },
  }),
}));

// Mock Audio
const mockPlay = vi.fn().mockResolvedValue(undefined);
const mockAudio = {
  play: mockPlay,
  currentTime: 0,
  volume: 0.5,
};

class MockAudio {
  play = mockPlay;
  currentTime = 0;
  volume = 0.5;
  constructor() {
    Object.assign(this, mockAudio);
    return mockAudio as unknown as MockAudio;
  }
}
vi.stubGlobal("Audio", MockAudio);

describe("useAgentNotification", () => {
  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it("plays notification sound when agent reaches FINISHED state and sound is enabled", () => {
    const { rerender } = renderHook(
      ({ state }) => useAgentNotification(state),
      { initialProps: { state: AgentState.RUNNING } },
    );

    rerender({ state: AgentState.FINISHED });

    expect(mockPlay).toHaveBeenCalledTimes(1);
  });

  it("plays notification sound when agent reaches AWAITING_USER_INPUT state", () => {
    const { rerender } = renderHook(
      ({ state }) => useAgentNotification(state),
      { initialProps: { state: AgentState.RUNNING } },
    );

    rerender({ state: AgentState.AWAITING_USER_INPUT });

    expect(mockPlay).toHaveBeenCalledTimes(1);
  });

  it("plays notification sound when agent reaches AWAITING_USER_CONFIRMATION state", () => {
    const { rerender } = renderHook(
      ({ state }) => useAgentNotification(state),
      { initialProps: { state: AgentState.RUNNING } },
    );

    rerender({ state: AgentState.AWAITING_USER_CONFIRMATION });

    expect(mockPlay).toHaveBeenCalledTimes(1);
  });

  it("does not play sound when sound notifications are disabled", async () => {
    const { useSettings } = await import("#/hooks/query/use-settings");
    vi.mocked(useSettings).mockReturnValue({
      data: { enable_sound_notifications: false },
    } as ReturnType<typeof useSettings>);

    const { rerender } = renderHook(
      ({ state }) => useAgentNotification(state),
      { initialProps: { state: AgentState.RUNNING } },
    );

    rerender({ state: AgentState.FINISHED });

    expect(mockPlay).not.toHaveBeenCalled();

    // Restore
    vi.mocked(useSettings).mockReturnValue({
      data: { enable_sound_notifications: true },
    } as ReturnType<typeof useSettings>);
  });

  it("does not trigger for non-notification states like RUNNING", () => {
    const { rerender } = renderHook(
      ({ state }) => useAgentNotification(state),
      { initialProps: { state: AgentState.LOADING } },
    );

    rerender({ state: AgentState.RUNNING });

    expect(mockPlay).not.toHaveBeenCalled();
  });
});

describe("useAgentNotification desktop notifications", () => {
  const notifications: FakeNotification[] = [];

  class FakeNotification {
    static permission: NotificationPermission = "granted";

    static requestPermission = vi.fn();

    onclick: (() => void) | null = null;

    close = vi.fn();

    constructor(
      public title: string,
      public options?: NotificationOptions,
    ) {
      notifications.push(this);
    }
  }

  const renderNotificationHook = () =>
    renderHook(
      ({ current }) =>
        useAgentNotification(current, {
          id: "conv-1",
          title: "Fix the parser",
        }),
      { initialProps: { current: AgentState.RUNNING } },
    );

  beforeEach(() => {
    vi.useFakeTimers();
    vi.clearAllMocks();
    notifications.length = 0;
    // Same sound stub as the suite above, restored here because the cases
    // below call `vi.unstubAllGlobals`.
    vi.stubGlobal("Audio", MockAudio);
    vi.stubGlobal("Notification", FakeNotification);
    FakeNotification.permission = "granted";
    useDesktopNotificationsStore.getState().setEnabled(true);
    // The notification only fires while the tab is in the background.
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => "hidden",
    });
  });

  afterEach(() => {
    vi.useRealTimers();
    useDesktopNotificationsStore.getState().setEnabled(false);
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => "visible",
    });
    vi.unstubAllGlobals();
  });

  it.each([
    [AgentState.FINISHED, "AGENT_STATUS$AGENT_STOPPED"],
    [AgentState.AWAITING_USER_INPUT, "AGENT_STATUS$WAITING_FOR_TASK"],
    [
      AgentState.AWAITING_USER_CONFIRMATION,
      "AGENT_STATUS$WAITING_FOR_USER_CONFIRMATION",
    ],
  ])("raises the distinct notification for %s", (state, title) => {
    const { rerender } = renderNotificationHook();

    rerender({ current: state });

    expect(notifications).toHaveLength(1);
    expect(notifications[0].title).toBe(title);
    expect(notifications[0].options).toMatchObject({
      body: "Fix the parser",
      tag: "conv-1",
    });
  });

  it("focuses the tab and closes the notification when clicked", () => {
    const focus = vi.spyOn(window, "focus").mockImplementation(() => {});
    const { rerender } = renderNotificationHook();

    rerender({ current: AgentState.FINISHED });
    notifications[0].onclick?.();

    expect(focus).toHaveBeenCalledTimes(1);
    expect(notifications[0].close).toHaveBeenCalledTimes(1);
    focus.mockRestore();
  });

  it("stays quiet while the tab is visible", () => {
    Object.defineProperty(document, "visibilityState", {
      configurable: true,
      get: () => "visible",
    });
    const { rerender } = renderNotificationHook();

    rerender({ current: AgentState.FINISHED });

    expect(notifications).toHaveLength(0);
  });

  it("stays quiet when the browser has denied permission", () => {
    FakeNotification.permission = "denied";
    const { rerender } = renderNotificationHook();

    rerender({ current: AgentState.FINISHED });

    expect(notifications).toHaveLength(0);
  });

  it("stays quiet when the setting is off", () => {
    useDesktopNotificationsStore.getState().setEnabled(false);
    const { rerender } = renderNotificationHook();

    rerender({ current: AgentState.AWAITING_USER_INPUT });

    expect(notifications).toHaveLength(0);
  });
});
