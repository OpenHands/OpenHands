import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { AllHandsViewer } from "#/api/cloud/all-hands-service.api";

/** Everyone who has the conversation open right now. */
export function AllHandsViewers({ viewers }: { viewers: AllHandsViewer[] }) {
  const { t } = useTranslation("openhands");
  if (viewers.length === 0) return null;

  return (
    <div data-testid="all-hands-viewers" className="text-sm text-muted">
      {t(I18nKey.ALL_HANDS$VIEWING_NOW)}:{" "}
      {viewers.map((viewer) => viewer.email ?? viewer.user_id).join(", ")}
    </div>
  );
}
