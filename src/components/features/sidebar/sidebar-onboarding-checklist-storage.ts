import {
  SIDEBAR_ONBOARDING_CHECKLIST_CUSTOMIZE_EXPLORED_STORAGE_KEY,
  SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_CHANGE_EVENT,
  SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY,
  SIDEBAR_ONBOARDING_CHECKLIST_MINIMIZED_STORAGE_KEY,
  SIDEBAR_ONBOARDING_CHECKLIST_SLACK_JOINED_STORAGE_KEY,
} from "./sidebar-onboarding-checklist.constants";

function readFlag(key: string): boolean {
  if (typeof window === "undefined") {
    return false;
  }
  try {
    return window.localStorage.getItem(key) === "true";
  } catch {
    return false;
  }
}

function writeFlag(key: string, value: boolean): void {
  if (typeof window === "undefined") {
    return;
  }
  try {
    window.localStorage.setItem(key, value ? "true" : "false");
  } catch {
    // Ignore storage quota or security errors in restricted environments.
  }
}

export function readSidebarOnboardingChecklistDismissed(): boolean {
  return readFlag(SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY);
}

export function getSidebarOnboardingChecklistDismissedSnapshot(): boolean {
  return readSidebarOnboardingChecklistDismissed();
}

export function subscribeSidebarOnboardingChecklistDismissed(
  onStoreChange: () => void,
): () => void {
  const handleChange = () => onStoreChange();
  window.addEventListener("storage", handleChange);
  window.addEventListener(
    SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_CHANGE_EVENT,
    handleChange,
  );

  return () => {
    window.removeEventListener("storage", handleChange);
    window.removeEventListener(
      SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_CHANGE_EVENT,
      handleChange,
    );
  };
}

export function writeSidebarOnboardingChecklistDismissed(
  dismissed: boolean,
): void {
  writeFlag(SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_STORAGE_KEY, dismissed);
  window.dispatchEvent(
    new Event(SIDEBAR_ONBOARDING_CHECKLIST_DISMISSED_CHANGE_EVENT),
  );
}

export function readSidebarOnboardingChecklistMinimized(): boolean {
  return readFlag(SIDEBAR_ONBOARDING_CHECKLIST_MINIMIZED_STORAGE_KEY);
}

export function writeSidebarOnboardingChecklistMinimized(
  minimized: boolean,
): void {
  writeFlag(SIDEBAR_ONBOARDING_CHECKLIST_MINIMIZED_STORAGE_KEY, minimized);
}

export function readSidebarOnboardingChecklistCustomizeExplored(): boolean {
  return readFlag(SIDEBAR_ONBOARDING_CHECKLIST_CUSTOMIZE_EXPLORED_STORAGE_KEY);
}

export function writeSidebarOnboardingChecklistCustomizeExplored(
  explored: boolean,
): void {
  writeFlag(
    SIDEBAR_ONBOARDING_CHECKLIST_CUSTOMIZE_EXPLORED_STORAGE_KEY,
    explored,
  );
}

export function readSidebarOnboardingChecklistSlackJoined(): boolean {
  return readFlag(SIDEBAR_ONBOARDING_CHECKLIST_SLACK_JOINED_STORAGE_KEY);
}

export function writeSidebarOnboardingChecklistSlackJoined(
  joined: boolean,
): void {
  writeFlag(SIDEBAR_ONBOARDING_CHECKLIST_SLACK_JOINED_STORAGE_KEY, joined);
}
