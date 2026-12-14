import { beforeEach, describe, expect, it } from "vitest";
import {
  chatColumnWidthClassName,
  CHAT_COLUMN_WIDTHS,
  DEFAULT_CHAT_COLUMN_WIDTH,
  useChatColumnWidthStore,
} from "#/stores/chat-column-width-store";

const STORAGE_KEY = "chat-column-width";

function resetStore() {
  window.localStorage.clear();
  useChatColumnWidthStore.setState(
    useChatColumnWidthStore.getInitialState(),
    true,
  );
}

describe("chat-column-width store", () => {
  beforeEach(resetStore);

  it("defaults to the normal width so the existing layout is unchanged", () => {
    expect(useChatColumnWidthStore.getState().chatColumnWidth).toBe(
      DEFAULT_CHAT_COLUMN_WIDTH,
    );
    expect(DEFAULT_CHAT_COLUMN_WIDTH).toBe("normal");
  });

  it("maps every selectable preset to one bounded max-width class", () => {
    // Narrow < normal (the historical max-w-200) < wide: the presets are the
    // enforced bounds, never free-form pixels.
    expect(CHAT_COLUMN_WIDTHS.map(chatColumnWidthClassName)).toEqual([
      "max-w-160",
      "max-w-200",
      "max-w-320",
    ]);
  });

  it("updates the width immediately and persists it to localStorage", () => {
    useChatColumnWidthStore.getState().setChatColumnWidth("wide");

    expect(useChatColumnWidthStore.getState().chatColumnWidth).toBe("wide");

    const persisted = JSON.parse(
      window.localStorage.getItem(STORAGE_KEY) ?? "{}",
    );
    expect(persisted.state.chatColumnWidth).toBe("wide");
  });

  it("restores the saved width when the stored preference is read back", async () => {
    // A reload creates a new store from whatever storage holds. Rehydrating
    // the store that saved the value reads exactly that record back.
    useChatColumnWidthStore.getState().setChatColumnWidth("narrow");

    await useChatColumnWidthStore.persist.rehydrate();

    expect(useChatColumnWidthStore.getState().chatColumnWidth).toBe("narrow");
  });

  it("falls back to the default width for an unknown persisted value", async () => {
    window.localStorage.setItem(
      STORAGE_KEY,
      JSON.stringify({
        state: { chatColumnWidth: "gigantic" },
        version: 0,
      }),
    );

    await useChatColumnWidthStore.persist.rehydrate();

    expect(useChatColumnWidthStore.getState().chatColumnWidth).toBe("normal");
  });
});
