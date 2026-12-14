import { useSyncExternalStore } from "react";

/** Browser-local switch for the quiet conversation view; off unless set. */
export const QUIET_VIEW_STORAGE_KEY = "openhands-quiet-conversation-view";
const QUIET_VIEW_CHANGE_EVENT = "openhands-quiet-conversation-view-change";

const readQuietView = (): boolean =>
  typeof window !== "undefined" &&
  window.localStorage.getItem(QUIET_VIEW_STORAGE_KEY) === "true";

const subscribeQuietView = (onChange: () => void) => {
  window.addEventListener("storage", onChange);
  window.addEventListener(QUIET_VIEW_CHANGE_EVENT, onChange);
  return () => {
    window.removeEventListener("storage", onChange);
    window.removeEventListener(QUIET_VIEW_CHANGE_EVENT, onChange);
  };
};

/** The one writer: the Application settings switch. */
export const writeQuietView = (enabled: boolean) => {
  window.localStorage.setItem(QUIET_VIEW_STORAGE_KEY, String(enabled));
  window.dispatchEvent(new Event(QUIET_VIEW_CHANGE_EVENT));
};

/** Whether finished turns fold their steps into one line. */
export const useQuietView = (): boolean =>
  useSyncExternalStore(subscribeQuietView, readQuietView, () => false);
