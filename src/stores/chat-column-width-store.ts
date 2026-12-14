import { create } from "zustand";
import { persist, createJSONStorage } from "zustand/middleware";
import type { Mutate, StateCreator, StoreApi, UseBoundStore } from "zustand";

/**
 * Width of the centered chat transcript column on the desktop conversation
 * view. Three presets are enough to cover the "reduce/increase margins"
 * request without a drag handle: narrow for readability, normal (the existing
 * behavior), and wide for widescreen monitors.
 *
 * The presets are enforced bounds, not free-form pixels: each one maps to a
 * single `max-w-*` utility, so the column can never render wider than `wide`
 * or narrower than `narrow`, and it still shrinks below its cap on a narrow
 * desktop viewport (`w-full max-w-*`). At mobile breakpoints the column keeps
 * its existing full-width behavior.
 *
 * This store is the single writer of the durable preference. It is persisted
 * in localStorage through the same `zustand/persist` pattern as
 * `conversation-panel-preferences-store`, so the choice survives reloads and
 * new sessions.
 */
export type ChatColumnWidth = "narrow" | "normal" | "wide";

export const CHAT_COLUMN_WIDTHS: readonly ChatColumnWidth[] = [
  "narrow",
  "normal",
  "wide",
] as const;

/**
 * `normal` keeps the historical `max-w-200` (50rem) cap so existing users see
 * no change until they opt in.
 */
export const DEFAULT_CHAT_COLUMN_WIDTH: ChatColumnWidth = "normal";

/**
 * One bounded `max-w-*` cap per preset. 40rem / 50rem / 80rem; `normal` is the
 * historical cap, and `wide` still leaves the page's own gutter on a laptop.
 */
const CHAT_COLUMN_WIDTH_CLASS_NAMES: Record<ChatColumnWidth, string> = {
  narrow: "max-w-160",
  normal: "max-w-200",
  wide: "max-w-320",
};

export function isChatColumnWidth(value: unknown): value is ChatColumnWidth {
  return (
    typeof value === "string" &&
    (CHAT_COLUMN_WIDTHS as readonly string[]).includes(value)
  );
}

export function chatColumnWidthClassName(width: ChatColumnWidth): string {
  return CHAT_COLUMN_WIDTH_CLASS_NAMES[width];
}

interface ChatColumnWidthState {
  chatColumnWidth: ChatColumnWidth;
  setChatColumnWidth: (width: ChatColumnWidth) => void;
}

const DEFAULT_STATE: Pick<ChatColumnWidthState, "chatColumnWidth"> = {
  chatColumnWidth: DEFAULT_CHAT_COLUMN_WIDTH,
};

type ChatColumnWidthPersisted = Pick<ChatColumnWidthState, "chatColumnWidth">;

type PersistedChatColumnWidthStore = Mutate<
  StoreApi<ChatColumnWidthState>,
  [["zustand/persist", ChatColumnWidthPersisted]]
>;

const useBaseChatColumnWidthStore = create<ChatColumnWidthState>()(
  createChatColumnWidthStore() as StateCreator<ChatColumnWidthState, [], []>,
);

// `persist` installs its rehydrate API on the literal returned by `create`,
// but the composed types do not carry it; cast once here so callers (and tests
// simulating a reload) can rehydrate from storage explicitly.
export const useChatColumnWidthStore: UseBoundStore<PersistedChatColumnWidthStore> =
  useBaseChatColumnWidthStore as unknown as UseBoundStore<PersistedChatColumnWidthStore>;

// The initializer and its `persist` options are built once per module, not on
// every `getInitialState()`: under Vite's SSR module runner `getInitialState()`
// re-runs the initializer, and a re-created `persist` hydrates from (and
// writes its fresh defaults over) storage when merely asked for it.
function createChatColumnWidthStore(): StateCreator<
  ChatColumnWidthState,
  [],
  [["zustand/persist", ChatColumnWidthPersisted]]
> {
  return persist<ChatColumnWidthState, [], [], ChatColumnWidthPersisted>(
    (set) => ({
      ...DEFAULT_STATE,

      // Clamp at the store boundary so an invalid caller (or persisted value)
      // can never reach the layout with a width class that does not exist.
      setChatColumnWidth: (width) =>
        set(() => ({
          chatColumnWidth: isChatColumnWidth(width)
            ? width
            : DEFAULT_CHAT_COLUMN_WIDTH,
        })),
    }),
    {
      name: "chat-column-width",
      storage: createJSONStorage(() => localStorage),
      partialize: (state) => ({
        chatColumnWidth: isChatColumnWidth(state.chatColumnWidth)
          ? state.chatColumnWidth
          : DEFAULT_CHAT_COLUMN_WIDTH,
      }),
      // `persist` merges the top-level payload with the live state, so an
      // unknown value (hand-edited storage, an older build) would otherwise
      // survive as-is; fall back to the default instead. This is a pure merge:
      // writing through the store here would also persist to storage, and a
      // sanitize-on-save policy belongs to `partialize` above.
      merge: (persisted, current) => {
        const persistedWidth = (
          persisted as { chatColumnWidth?: unknown } | undefined
        )?.chatColumnWidth;
        return {
          ...current,
          chatColumnWidth: isChatColumnWidth(persistedWidth)
            ? persistedWidth
            : DEFAULT_CHAT_COLUMN_WIDTH,
        };
      },
    },
  );
}
