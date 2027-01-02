import type { FlavorDefinition } from "./types";

const STORAGE_KEY = "openhands-flavor-last-location";
const CONVERSATION_PATH = /^\/conversations\/[^/]+$/;

function readLocations(): Record<string, string> {
  try {
    const parsed = JSON.parse(window.localStorage.getItem(STORAGE_KEY) ?? "{}");
    return parsed && typeof parsed === "object" ? parsed : {};
  } catch {
    return {};
  }
}

/**
 * Remember the conversation the user has open in a flavor, so switching away
 * and back returns them to it. Other pages are not remembered: coming back
 * then opens the flavor's home.
 */
export function rememberFlavorLocation(flavorId: string, path: string): void {
  const locations = readLocations();
  if (CONVERSATION_PATH.test(path)) locations[flavorId] = path;
  else delete locations[flavorId];

  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(locations));
  } catch {
    // Storage is full or blocked: switching still works, from the home screen.
  }
}

/** Where switching to `flavor` lands: its last conversation, else its home. */
export function getFlavorEntryPath(flavor: FlavorDefinition): string {
  const last = readLocations()[flavor.id];
  const path =
    typeof last === "string" && CONVERSATION_PATH.test(last) ? last : "/";
  return `${flavor.mount}${path}`;
}
