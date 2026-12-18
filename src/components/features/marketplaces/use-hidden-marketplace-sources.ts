import React from "react";
import { toggleMember, withoutMember } from "./set-utils";

const HIDDEN_MARKETPLACE_SOURCES_STORAGE_KEY =
  "openhands-marketplace-hidden-sources";

const listeners = new Set<() => void>();
let cachedRaw: string | null | undefined;
let cachedSet: ReadonlySet<string> = new Set();

function readFromStorage(): ReadonlySet<string> {
  if (typeof window === "undefined") return cachedSet;
  try {
    const raw = window.localStorage.getItem(
      HIDDEN_MARKETPLACE_SOURCES_STORAGE_KEY,
    );
    if (raw === cachedRaw) return cachedSet;
    cachedRaw = raw;
    if (!raw) {
      cachedSet = new Set();
      return cachedSet;
    }
    const parsed: unknown = JSON.parse(raw);
    if (Array.isArray(parsed)) {
      cachedSet = new Set(
        parsed.filter((item): item is string => typeof item === "string"),
      );
      return cachedSet;
    }
  } catch {
    // Ignore storage quota or malformed data errors.
  }
  cachedSet = new Set();
  return cachedSet;
}

function writeToStorage(next: ReadonlySet<string>): void {
  const sorted = Array.from(next).sort();
  const serialized = JSON.stringify(sorted);
  cachedRaw = serialized;
  cachedSet = new Set(sorted);
  if (typeof window !== "undefined") {
    try {
      if (sorted.length === 0) {
        window.localStorage.removeItem(HIDDEN_MARKETPLACE_SOURCES_STORAGE_KEY);
        cachedRaw = null;
      } else {
        window.localStorage.setItem(
          HIDDEN_MARKETPLACE_SOURCES_STORAGE_KEY,
          serialized,
        );
      }
    } catch {
      // Keep the in-memory set even if storage writes fail.
    }
  }
  for (const listener of listeners) {
    listener();
  }
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  if (typeof window === "undefined") {
    return () => {
      listeners.delete(listener);
    };
  }
  const onStorage = (event: StorageEvent) => {
    if (event.key === HIDDEN_MARKETPLACE_SOURCES_STORAGE_KEY) {
      cachedRaw = undefined;
      listener();
    }
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener("storage", onStorage);
  };
}

/**
 * Persisted catalog visibility for marketplace sources. Hiding a source mutes
 * its entries from the browse catalog without removing the source or
 * uninstalling its items.
 */
export function useHiddenMarketplaceSources() {
  const hiddenSources = React.useSyncExternalStore(
    subscribe,
    readFromStorage,
    () => cachedSet,
  );

  const hideSource = React.useCallback((name: string) => {
    const current = readFromStorage();
    if (current.has(name)) return;
    writeToStorage(new Set([...current, name]));
  }, []);

  const showSource = React.useCallback((name: string) => {
    const current = readFromStorage();
    if (!current.has(name)) return;
    writeToStorage(withoutMember(current, name));
  }, []);

  const toggleSourceVisibility = React.useCallback((name: string) => {
    writeToStorage(toggleMember(readFromStorage(), name));
  }, []);

  const showAllSources = React.useCallback(() => {
    if (readFromStorage().size === 0) return;
    writeToStorage(new Set());
  }, []);

  return {
    hiddenSources,
    hideSource,
    showSource,
    toggleSourceVisibility,
    showAllSources,
  };
}
