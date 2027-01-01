import type { ReactNode } from "react";
import { useTranslation } from "react-i18next";
import { ApiKeyModalBase } from "#/components/features/settings/api-key-modal-base";
import type { ModalWidth } from "#/components/shared/modals/modal-body";
import { I18nKey } from "#/i18n/declaration";

/**
 * Popup for one item an agent uses. These items belong to every agent, so it
 * says up front that they save at once, unlike the agent's own form.
 */
export function AgentItemPopup({
  testId,
  title,
  width = "md",
  footer = null,
  onClose,
  children,
}: {
  testId: string;
  title: string;
  width?: ModalWidth;
  footer?: ReactNode;
  onClose: () => void;
  children: ReactNode;
}) {
  const { t } = useTranslation("openhands");
  return (
    <ApiKeyModalBase
      isOpen
      width={width}
      title={title}
      footer={footer}
      onClose={onClose}
    >
      <p className="text-sm text-tertiary-light">
        {t(I18nKey.SETTINGS$AGENT_EDITOR_SHARED_ITEM_NOTE)}
      </p>
      <div
        data-testid={testId}
        className="agent-inline-llm-editor-height overflow-y-auto max-sm:max-h-none max-sm:overflow-y-visible"
      >
        {children}
      </div>
    </ApiKeyModalBase>
  );
}
