import { useIsReadMember } from "#/hooks/query/use-member-sign-in";
import { SdkSectionPage } from "#/components/features/settings/sdk-settings/sdk-section-page";

function ConversationLimitsSettingsScreen() {
  const isReadOnly = useIsReadMember();
  return (
    <SdkSectionPage
      isReadOnly={isReadOnly}
      settingsSources={[
        { settingsSource: "conversation_settings", sectionKeys: ["general"] },
      ]}
      testId="conversation-limits-settings-screen"
    />
  );
}

export default ConversationLimitsSettingsScreen;
