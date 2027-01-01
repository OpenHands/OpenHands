import React from "react";
import { useTranslation } from "react-i18next";
import { useChatInputLlmProfileState } from "#/hooks/use-chat-input-llm-profile-state";
import { useChatInputProfileState } from "#/hooks/use-chat-input-profile-state";
import SettingsGearIcon from "#/icons/settings-gear.svg?react";
import CheckIcon from "#/icons/checkmark.svg?react";
import { Sparkles } from "lucide-react";
import { NavigationLink } from "#/components/shared/navigation-link";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { Divider } from "#/ui/divider";
import { Typography } from "#/ui/typography";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import { getLockedCloudHost } from "#/api/agent-server-config";
import { useFreeModels } from "#/hooks/query/use-free-models";
import { formatModelPillLabel } from "#/utils/format-model-name";
import { useModelCatalogWarning } from "#/hooks/use-model-catalog-warning";
import { ModelCatalogWarning } from "#/components/shared/model-catalog-warning";
import { LlmProfileSourceMeta, MissingSourceBadge } from "./llm-profile-source";

interface ChatInputLlmProfileMenuContentProps {
  onClose: () => void;
  dividerInset?: "menu";
  settingsLinkClassName?: string;
  settingsIconClassName?: string;
  onAddProfileToConversation?: () => void;
  filterQuery?: string;
  hideSectionLabel?: boolean;
  hideFooter?: boolean;
  /** Rendered at the end of the active row, before its checkmark. */
  currentRowAccessory?: React.ReactNode;
}

/**
 * The in-conversation OpenHands LLM-profile switcher list. Selecting a profile
 * live-swaps the running conversation's LLM via `/switch_profile` (the ACP
 * analog is {@link ChatInputModelMenuContent}). Shared by the combined
 * agent/model picker and the chat-input overflow submenu.
 */
export function ChatInputLlmProfileMenuContent({
  onClose,
  dividerInset,
  settingsLinkClassName,
  settingsIconClassName,
  onAddProfileToConversation,
  filterQuery,
  hideSectionLabel = false,
  hideFooter = false,
  currentRowAccessory,
}: ChatInputLlmProfileMenuContentProps) {
  const { t } = useTranslation("openhands");
  const freeModels = useFreeModels();
  const isModelUnlisted = useModelCatalogWarning();
  const {
    profiles,
    currentProfileName,
    currentProfileModel,
    canSwitchProfile,
    profileSources,
    selectProfile,
  } = useChatInputLlmProfileState();
  const sources = profileSources ?? {};
  // A profile that is no longer offered is named by the active surface (with a
  // missing-source state) but is not a selectable choice.
  const listedProfiles = profiles.filter(
    (profile) => !sources[profile.name]?.missing,
  );
  // A read-only surface (a cloud start-task route) still names the active
  // profile — the same shape ChatInputModelMenuContent uses when the ACP
  // picker is gated off.
  const showProfileList = canSwitchProfile && listedProfiles.length > 0;
  const readOnlyProfileName = canSwitchProfile ? null : currentProfileName;
  const readOnlyProfileSource = readOnlyProfileName
    ? sources[readOnlyProfileName]
    : undefined;
  // The conversation's own profile is gone: name it (with its model and the
  // missing-source state) up top rather than leaving only the other choices.
  const missingCurrentName = canSwitchProfile ? currentProfileName : null;
  const missingCurrentSource = missingCurrentName
    ? sources[missingCurrentName]
    : undefined;
  const showMissingCurrent = Boolean(
    missingCurrentName && missingCurrentSource?.missing,
  );
  // Locked-to-Cloud blocks the Canvas LLM page this links to (OHE-3457).
  const agentProfileState = useChatInputProfileState();
  const showSettingsLink =
    !hideFooter &&
    agentProfileState.isAvailable &&
    getLockedCloudHost() === null &&
    !onAddProfileToConversation;
  const normalizedFilter = filterQuery?.trim().toLowerCase() ?? "";
  const filteredProfiles = normalizedFilter
    ? listedProfiles.filter(
        (profile) =>
          profile.name.toLowerCase().includes(normalizedFilter) ||
          (profile.model?.toLowerCase().includes(normalizedFilter) ?? false),
      )
    : listedProfiles;

  const handleSelect = (profileName: string) => {
    selectProfile(profileName);
    onClose();
  };

  return (
    <>
      {showMissingCurrent && (
        <li
          className="text-sm"
          data-testid="chat-input-llm-profile-missing-current"
        >
          <div className="flex flex-col gap-0.5 p-2 leading-5 text-foreground">
            <span className="flex min-w-0 items-center gap-2">
              <span
                className="truncate"
                title={missingCurrentName ?? undefined}
              >
                {missingCurrentName}
              </span>
              <MissingSourceBadge />
            </span>
            {currentProfileModel && (
              <span className="flex min-w-0 items-center gap-1.5 text-xs leading-4 text-muted">
                <span className="truncate">
                  {formatModelPillLabel(currentProfileModel, freeModels)}
                </span>
              </span>
            )}
          </div>
        </li>
      )}
      {showMissingCurrent && showProfileList && (
        <Divider inset={dividerInset} />
      )}
      {showProfileList && (
        <>
          {/* role="presentation" keeps this a valid <li> child of the
              ContextMenu <ul> without exposing the label as a menu item. */}
          {!hideSectionLabel && (
            <li role="presentation" className="px-2 pt-1 pb-0.5">
              <Typography.Text
                size="menuCaption"
                weight="medium"
                casing="uppercase"
                tracking="wide"
                leading="4"
                className="text-text-dim"
              >
                {t(I18nKey.SETTINGS$AVAILABLE_PROFILES)}
              </Typography.Text>
            </li>
          )}
          {filteredProfiles.length === 0 ? (
            <li
              role="presentation"
              data-testid="chat-input-llm-profile-empty"
              className="px-2 py-4 text-center text-xs text-muted"
            >
              {t(I18nKey.CHAT$NO_MATCHING_PROFILES)}
            </li>
          ) : (
            filteredProfiles.map((profile) => {
              const isCurrent = profile.name === currentProfileName;
              const source = sources[profile.name];
              const displayModel = formatModelPillLabel(
                profile.model,
                freeModels,
              );
              return (
                <ContextMenuListItem
                  key={profile.name}
                  testId={`chat-input-llm-profile-option-${profile.name}`}
                  onClick={(event) => {
                    event.preventDefault();
                    event.stopPropagation();
                    if (isCurrent) {
                      onClose();
                      return;
                    }
                    handleSelect(profile.name);
                  }}
                  className={cn(
                    "flex flex-col items-stretch gap-0.5",
                    isCurrent && "bg-interactive-hover",
                  )}
                >
                  <span className="flex items-center gap-2">
                    <span
                      className="flex-1 truncate text-sm leading-5"
                      title={profile.model ?? profile.name}
                    >
                      {profile.name}
                    </span>
                    {isCurrent && currentRowAccessory}
                    {isCurrent && (
                      <CheckIcon
                        width={14}
                        height={14}
                        className="shrink-0"
                        aria-hidden
                      />
                    )}
                  </span>
                  {(displayModel || source) && (
                    <span className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs leading-4 text-muted">
                      {displayModel && (
                        <span className="truncate">{displayModel}</span>
                      )}
                      <LlmProfileSourceMeta source={source} />
                    </span>
                  )}
                  {isModelUnlisted(profile.model) && <ModelCatalogWarning />}
                </ContextMenuListItem>
              );
            })
          )}
        </>
      )}
      {readOnlyProfileName && (
        <li className="text-sm" data-testid="chat-input-llm-profile-current">
          <div className="flex flex-col gap-0.5 p-2 leading-5 text-foreground">
            <span className="flex min-w-0 items-center gap-2">
              <span className="truncate" title={readOnlyProfileName}>
                {readOnlyProfileName}
              </span>
              {readOnlyProfileSource?.missing && <MissingSourceBadge />}
            </span>
            {(currentProfileModel || readOnlyProfileSource) && (
              <span className="flex min-w-0 flex-wrap items-center gap-1.5 text-xs leading-4 text-muted">
                {currentProfileModel && (
                  <span className="truncate">
                    {formatModelPillLabel(currentProfileModel, freeModels)}
                  </span>
                )}
                <LlmProfileSourceMeta source={readOnlyProfileSource} />
              </span>
            )}
            {isModelUnlisted(currentProfileModel) && <ModelCatalogWarning />}
          </div>
        </li>
      )}
      {!hideFooter &&
        onAddProfileToConversation &&
        (showProfileList || readOnlyProfileName || showMissingCurrent) && (
          <Divider inset={dividerInset} />
        )}
      {!hideFooter && onAddProfileToConversation && (
        <li className="text-sm">
          <ContextMenuListItem
            testId="chat-input-add-llm-profile-to-conversation"
            onClick={(event) => {
              event.preventDefault();
              event.stopPropagation();
              onClose();
              onAddProfileToConversation();
            }}
          >
            <span className="flex items-center gap-2">
              <Sparkles className="size-4 shrink-0" aria-hidden />
              <span>{t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}</span>
            </span>
          </ContextMenuListItem>
        </li>
      )}
      {showSettingsLink &&
        (showProfileList ||
          readOnlyProfileName ||
          onAddProfileToConversation) && <Divider inset={dividerInset} />}
      {showSettingsLink && (
        <li className="text-sm">
          <NavigationLink
            to="/agents"
            onClick={onClose}
            className={cn(
              "flex h-7.5 items-center gap-2 rounded p-2 leading-5 text-foreground hover:bg-interactive-hover transition-colors",
              settingsLinkClassName,
            )}
          >
            <SettingsGearIcon
              width={16}
              height={16}
              className={cn("shrink-0", settingsIconClassName)}
              aria-hidden
            />
            <span>{t(I18nKey.DO_AGENTS$MANAGE)}</span>
          </NavigationLink>
        </li>
      )}
    </>
  );
}
