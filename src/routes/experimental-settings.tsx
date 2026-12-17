import { useIsReadMember } from "#/hooks/query/use-member-sign-in";
import { useTranslation } from "react-i18next";
import type { ExperimentalFeature } from "@openhands/typescript-client/clients";
import { ASK_USER_EXPERIMENTAL_FEATURE } from "#/components/conversation-events/chat/event-message-components/decision-card";
import { CONVERSATION_REACTIONS_EXPERIMENTAL_FEATURE } from "#/components/features/chat/message-reactions";
import { CONVERSATION_MENTIONS_FEATURE_KEY } from "#/components/features/markdown/conversation-mention";
import { PROJECTS_FEATURE_KEY } from "#/hooks/query/use-projects";
import { SettingsSwitch } from "#/components/features/settings/settings-switch";
import { SwitchSkeleton } from "#/components/features/settings/switch-skeleton";
import { useExperimentalFeatures } from "#/hooks/query/use-experimental-features";
import { useUpdateExperimentalFeature } from "#/hooks/mutation/use-update-experimental-feature";
import { I18nKey } from "#/i18n/declaration";
import { displayApiErrorToast } from "#/utils/custom-toast-handlers";

/**
 * Features Projects is built with: its agents react, ask on decision cards,
 * mention conversations and edit their messages. Turning Projects on turns
 * these on too, so the user sees them switch on and can turn any back off.
 */
const TURNED_ON_WITH_PROJECTS = [
  CONVERSATION_REACTIONS_EXPERIMENTAL_FEATURE,
  ASK_USER_EXPERIMENTAL_FEATURE,
  CONVERSATION_MENTIONS_FEATURE_KEY,
  "message_edits",
];

/**
 * The other switches to turn on with `feature`: only those the server
 * lists and that are off. Turning a feature off changes nothing else.
 */
function switchesTurnedOnWith(
  feature: string,
  enabled: boolean,
  features: ExperimentalFeature[],
): string[] {
  if (!enabled || feature !== PROJECTS_FEATURE_KEY) return [];
  return features
    .filter((f) => TURNED_ON_WITH_PROJECTS.includes(f.key) && !f.enabled)
    .map((f) => f.key);
}

/**
 * Experimental features the user can turn on or off for themselves. The list, labels and
 * descriptions come from the agent server (`GET /api/settings/experimental`), so a
 * new experimental feature needs no Canvas change to appear here.
 */
function ExperimentalSettingsScreen() {
  const { t } = useTranslation("openhands");
  const { data: features, isLoading, isError } = useExperimentalFeatures();
  const { mutate: updateExperimentalFeature, isPending } =
    useUpdateExperimentalFeature();
  const readOnly = useIsReadMember();
  const switchFeature = (key: string, enabled: boolean) =>
    updateExperimentalFeature(
      { key, enabled },
      {
        onError: (error) =>
          displayApiErrorToast(
            error,
            t(I18nKey.SETTINGS$EXPERIMENTAL_UPDATE_FAILED),
          ),
      },
    );

  if (isLoading) {
    return (
      <div data-testid="experimental-settings-screen">
        <SwitchSkeleton />
      </div>
    );
  }

  if (isError) {
    return (
      <div data-testid="experimental-settings-screen">
        <p className="text-sm text-danger">
          {t(I18nKey.SETTINGS$EXPERIMENTAL_LOAD_FAILED)}
        </p>
      </div>
    );
  }

  if (!features?.length) {
    return (
      <div data-testid="experimental-settings-screen">
        <p className="text-sm text-muted">
          {t(I18nKey.SETTINGS$EXPERIMENTAL_EMPTY)}
        </p>
      </div>
    );
  }

  return (
    <div
      data-testid="experimental-settings-screen"
      className="flex flex-col gap-6"
    >
      {features.map((feature) => (
        <div key={feature.key} className="flex flex-col gap-1">
          <SettingsSwitch
            testId={`experimental-switch-${feature.key}`}
            name={`experimental-switch-${feature.key}`}
            isToggled={feature.enabled}
            isDisabled={readOnly || isPending}
            onToggle={(enabled) => {
              if (readOnly) return;
              switchFeature(feature.key, enabled);
              switchesTurnedOnWith(feature.key, enabled, features).forEach(
                (key) => switchFeature(key, true),
              );
            }}
          >
            {feature.label}
          </SettingsSwitch>
          <p className="max-w-prose pl-12 text-xs text-muted">
            {feature.description}
          </p>
        </div>
      ))}
      <p
        data-testid="experimental-notice"
        className="max-w-prose border-t border-border pt-4 text-xs text-muted"
      >
        {t(I18nKey.SETTINGS$EXPERIMENTAL_NOTICE)}
      </p>
    </div>
  );
}

export default ExperimentalSettingsScreen;
