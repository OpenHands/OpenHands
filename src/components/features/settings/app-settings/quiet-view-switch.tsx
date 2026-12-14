import { useTranslation } from "react-i18next";
import { SettingsSwitch } from "#/components/features/settings/settings-switch";
import {
  useQuietView,
  writeQuietView,
} from "#/components/conversation-events/chat/quiet-view-setting";
import { I18nKey } from "#/i18n/declaration";

export function QuietViewSwitch() {
  const { t } = useTranslation("openhands");
  const enabled = useQuietView();

  return (
    <SettingsSwitch
      testId="quiet-view-switch"
      isToggled={enabled}
      onToggle={writeQuietView}
    >
      {t(I18nKey.SETTINGS$QUIET_VIEW)}
    </SettingsSwitch>
  );
}
