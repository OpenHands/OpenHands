import type { Backend } from "#/api/backend-registry/types";

/**
 * Groundbox sandboxes, desktop app only. The Electron main process holds the
 * Groundbox key and talks to the Groundbox API (see
 * scripts/groundbox-bridge.mjs); the page gets back an ordinary agent-server
 * URL and session key.
 */
export interface GroundboxAuthState {
  signedIn: boolean;
  /** False when the key lives only in memory until the app quits. */
  isPersistent: boolean;
}

export interface GroundboxSandbox {
  sandboxId: string;
  /** HTTPS URL of the agent-server in the sandbox. */
  host: string;
  sessionApiKey: string;
}

export interface GroundboxBridge {
  getAuthState: () => Promise<GroundboxAuthState>;
  /** Opens the system browser; resolves once the key is saved. */
  signIn: (options?: { signUp?: boolean }) => Promise<GroundboxAuthState>;
  signOut: () => Promise<GroundboxAuthState>;
  launchSandbox: () => Promise<GroundboxSandbox>;
  deleteSandbox: (sandboxId: string) => Promise<void>;
}

declare global {
  interface Window {
    groundboxBridge?: GroundboxBridge;
  }
}

export function getGroundboxBridge(): GroundboxBridge | null {
  if (typeof window === "undefined") return null;
  return window.groundboxBridge ?? null;
}

export function requireGroundboxBridge(): GroundboxBridge {
  const bridge = getGroundboxBridge();
  if (!bridge) {
    throw new Error(
      "window.groundboxBridge is unavailable — Groundbox sandboxes need the Electron desktop build.",
    );
  }
  return bridge;
}

const IPC_ERROR_PREFIX =
  /^Error invoking remote method '[^']+': (?:\w*Error: )?/;

/** A failed bridge call's message, without Electron's IPC wrapper. */
export function getGroundboxErrorMessage(error: unknown): string | null {
  const message = error instanceof Error ? error.message : null;
  return message ? message.replace(IPC_ERROR_PREFIX, "") : null;
}

export const GROUNDBOX_BACKEND_NAME = "Groundbox";

/** The sandbox's agent-server, registered like any remote agent-server. */
export function buildGroundboxBackendInput(
  sandbox: GroundboxSandbox,
): Omit<Backend, "id" | "connectionRevision"> {
  return {
    name: `${GROUNDBOX_BACKEND_NAME} ${sandbox.sandboxId}`,
    host: sandbox.host,
    apiKey: sandbox.sessionApiKey,
    kind: "local",
    authMode: "api-key",
    groundboxSandboxId: sandbox.sandboxId,
  };
}
