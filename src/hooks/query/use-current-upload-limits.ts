import { useMemo } from "react";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useSettings } from "#/hooks/query/use-settings";
import {
  providerForLlmSelection,
  type LlmProviderSelection,
} from "#/utils/provider-upload-limits";
import { resolveUploadLimits } from "#/utils/file-validation";

/** Read the provider-naming fields out of the normalized `agent_settings.llm`. */
function llmSelectionFromSettings(
  settings: Record<string, unknown> | null | undefined,
): LlmProviderSelection {
  const llm = settings?.llm;
  const record =
    llm && typeof llm === "object" ? (llm as Record<string, unknown>) : null;
  return {
    authType: record?.auth_type,
    subscriptionVendor: record?.subscription_vendor,
  };
}

/**
 * The upload limits that apply to the attachments the user is adding now.
 *
 * The limit belongs to the provider that will receive the attachment, so it is
 * resolved from the model the active conversation runs (falling back to the
 * configured default model on the home screen, before a conversation exists).
 *
 * The provider comes from the model's provider prefix when it has one. A bare
 * id — what subscription profiles and the advanced-view custom model input
 * persist — is not ambiguous when the profile is a subscription, so the auth
 * type and vendor in the settings name the provider instead of falling back to
 * the 3MB default for a provider whose limit is known.
 */
export function useCurrentUploadLimits() {
  const { data: conversation } = useActiveConversation();
  const { data: settings } = useSettings();

  return useMemo(() => {
    const model = conversation?.llm_model ?? settings?.llm_model ?? null;
    const fromSettings = llmSelectionFromSettings(
      settings?.agent_settings as Record<string, unknown> | null | undefined,
    );
    return resolveUploadLimits(
      providerForLlmSelection({ ...fromSettings, model }),
    );
  }, [conversation?.llm_model, settings?.llm_model, settings?.agent_settings]);
}
