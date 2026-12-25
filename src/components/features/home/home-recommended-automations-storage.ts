import {
  HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_CHANGE_EVENT,
  HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY,
} from "./home-recommended-automations.constants";

export function readHomeRecommendedAutomationsDismissed(): boolean {
  if (typeof window === "undefined") {
    return false;
  }

  try {
    return (
      window.localStorage.getItem(
        HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY,
      ) === "true"
    );
  } catch {
    return false;
  }
}

export function getHomeRecommendedAutomationsDismissedSnapshot(): boolean {
  return readHomeRecommendedAutomationsDismissed();
}

export function subscribeHomeRecommendedAutomationsDismissed(
  onStoreChange: () => void,
): () => void {
  const handleChange = () => onStoreChange();
  window.addEventListener("storage", handleChange);
  window.addEventListener(
    HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_CHANGE_EVENT,
    handleChange,
  );

  return () => {
    window.removeEventListener("storage", handleChange);
    window.removeEventListener(
      HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_CHANGE_EVENT,
      handleChange,
    );
  };
}

// @spec HL-002 — The Home X and the Application settings switch share this one writer.
export function writeHomeRecommendedAutomationsDismissed(
  dismissed: boolean,
): void {
  if (typeof window === "undefined") {
    return;
  }

  try {
    window.localStorage.setItem(
      HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_STORAGE_KEY,
      dismissed ? "true" : "false",
    );
  } catch {
    // Ignore storage quota or security errors in restricted environments.
  }
  window.dispatchEvent(
    new Event(HOME_RECOMMENDED_AUTOMATIONS_DISMISSED_CHANGE_EVENT),
  );
}
