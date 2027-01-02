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

/**
 * Whether a conversation's chat shows the controls for working on a
 * repository. A flavor is not about code, so its conversations show them only
 * when they work on one.
 */
export function showsRepositoryControls(repository?: string | null): boolean {
  return getActiveConversationFlavor() === null || Boolean(repository);
}

/** The tab a conversation opens on: the flavor's own panel, or the files. */
export function getDefaultConversationTab(): FlavorPanel | "files" {
  return getActiveFlavor()?.panels?.[0] ?? "files";
}

/**
 * Whether a conversation opens with its right panel showing. A flavor's own
 * panel (the spreadsheet, the findings) is what its conversations are for, so
 * it shows until the user closes it. Elsewhere the panel starts closed.
 */
export function opensConversationPanel(): boolean {
  return Boolean(getActiveFlavor()?.panels?.length);
}

/**
 * The tabs of a conversation's right panel under a flavor: its own panel,
 * the files and the terminal, and the commits when the conversation works on
 * a repository. Null outside a flavor, where every tab is shown.
 */
export function getFlavorConversationTabs(
  repository?: string | null,
): ReadonlySet<string> | null {
  const flavor = getActiveFlavor();
  if (!flavor?.conversationFlavor) return null;
  return new Set([
    // Findings belong to a security test, which has no repository. The
    // conversation of an agent fixing one works on code and has none.
    ...(flavor.panels ?? []).filter(
      (panel) => !(panel === "findings" && repository),
    ),
    "files",
    "terminal",
    ...(repository ? ["commits"] : []),
  ]);
}
