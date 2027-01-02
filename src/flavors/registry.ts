import { getAgentCanvasRuntimeMount } from "#/utils/base-path";
import { codeFlavor } from "./definitions/code";
import { cyberFlavor } from "./definitions/cyber";
import { financeFlavor } from "./definitions/finance";
import type { FlavorDefinition, FlavorPanel } from "./types";

/** Every flavor, in the order the switcher lists them. */
export const FLAVORS: readonly FlavorDefinition[] = [
  codeFlavor,
  cyberFlavor,
  financeFlavor,
];

/**
 * The flavor this page was opened as, from the mount the server declared.
 * Null at the build's own path, where nothing about flavors applies.
 */
export function getActiveFlavor(): FlavorDefinition | null {
  const mount = getAgentCanvasRuntimeMount();
  if (!mount) return null;
  return FLAVORS.find((flavor) => flavor.mount === mount) ?? null;
}

/** The flavor of the conversations this page lists, starts and opens. */
export function getActiveConversationFlavor(): string | null {
  return getActiveFlavor()?.conversationFlavor ?? null;
}

/** Whether the flavor this page was opened as adds `panel` to conversations. */
export function activeFlavorHasPanel(panel: FlavorPanel): boolean {
  return getActiveFlavor()?.panels?.includes(panel) ?? false;
}
