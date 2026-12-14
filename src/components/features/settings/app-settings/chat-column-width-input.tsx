import React from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { SettingsDropdownInput } from "../settings-dropdown-input";
import {
  CHAT_COLUMN_WIDTHS,
  isChatColumnWidth,
  useChatColumnWidthStore,
  type ChatColumnWidth,
} from "#/stores/chat-column-width-store";

const CHAT_COLUMN_WIDTH_LABEL_KEYS: Record<ChatColumnWidth, I18nKey> = {
  narrow: I18nKey.CHAT_COLUMN_WIDTH$NARROW,
  normal: I18nKey.CHAT_COLUMN_WIDTH$NORMAL,
  wide: I18nKey.CHAT_COLUMN_WIDTH$WIDE,
};

/**
 * Picks the transcript column width preset. It writes straight to the
 * persisted store, so the change applies immediately in the conversation view
 * and survives a reload without pressing the form's Save button.
 */
export function ChatColumnWidthInput() {
  const { t } = useTranslation("openhands");
  const chatColumnWidth = useChatColumnWidthStore(
    (state) => state.chatColumnWidth,
  );
  const setChatColumnWidth = useChatColumnWidthStore(
    (state) => state.setChatColumnWidth,
  );

  const handleSelectionChange = React.useCallback(
    (key: React.Key | null) => {
      if (isChatColumnWidth(key)) setChatColumnWidth(key);
    },
    [setChatColumnWidth],
  );

  return (
    <SettingsDropdownInput
      testId="chat-column-width-input"
      name="chat-column-width-input"
      label={t(I18nKey.CHAT_COLUMN_WIDTH$LABEL)}
      items={CHAT_COLUMN_WIDTHS.map((width) => ({
        key: width,
        label: t(CHAT_COLUMN_WIDTH_LABEL_KEYS[width]),
      }))}
      selectedKey={chatColumnWidth}
      inputValue={t(CHAT_COLUMN_WIDTH_LABEL_KEYS[chatColumnWidth])}
      onSelectionChange={handleSelectionChange}
      isClearable={false}
      wrapperClassName="w-full min-w-0"
    />
  );
}
