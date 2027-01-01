import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";

/**
 * Whether the app may raise a desktop notification when the agent reaches a
 * state that needs the user. Off by default; the browser asks for permission
 * only when the user switches it on, never on page load.
 */
interface DesktopNotificationsState {
  enabled: boolean;
  setEnabled: (enabled: boolean) => void;
}

export const useDesktopNotificationsStore = create<DesktopNotificationsState>()(
  persist(
    (set) => ({
      enabled: false,
      setEnabled: (enabled) => set({ enabled }),
    }),
    {
      name: "desktop-notifications", // unique name for localStorage
      storage: createJSONStorage(() => localStorage),
    },
  ),
);
