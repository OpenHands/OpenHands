import React from "react";
import { Lock } from "lucide-react";
import { useTranslation } from "react-i18next";
import {
  AgentProfileMark,
  type AgentMarkStyle,
} from "#/components/shared/agent-profile-mark";
import { NavigationLink } from "#/components/shared/navigation-link";
import { ModelCatalogWarning } from "#/components/shared/model-catalog-warning";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import { ComboboxCaretInline } from "#/ui/combobox-caret";
import { Divider } from "#/ui/divider";
import { Typography } from "#/ui/typography";
import CheckIcon from "#/icons/checkmark.svg?react";
import SettingsGearIcon from "#/icons/settings-gear.svg?react";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useActiveAcpProfileDetail } from "#/hooks/query/use-active-acp-profile-detail";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { useChatInputProfileState } from "#/hooks/use-chat-input-profile-state";
import { useChatInputLlmProfileState } from "#/hooks/use-chat-input-llm-profile-state";
import { useChatInputModelState } from "#/hooks/use-chat-input-model-state";
import { useModelCatalogWarning } from "#/hooks/use-model-catalog-warning";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { useCloseOnEscape } from "#/hooks/use-close-on-escape";
import { getLockedCloudHost } from "#/api/agent-server-config";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import {
  chatInputPillButtonClassName,
  chatInputPillLockedClassName,
  chatInputPillOpenClassName,
} from "#/utils/form-control-classes";
import { resolvePickerKind } from "./resolve-picker-kind";
import { ChatInputLlmProfileMenuContent } from "./chat-input-llm-profile-picker";
import { ChatInputModelMenuContent } from "./chat-input-model";

const MODEL_LABEL_MAX_CHARS = 22;

function truncateLabel(label: string): string {
  return label.length <= MODEL_LABEL_MAX_CHARS
    ? label
    : `${label.slice(0, MODEL_LABEL_MAX_CHARS)}…`;
}

export interface ChatInputAgentModelPickerProps {
  hasStartedConversation?: boolean;
  markStyle?: AgentMarkStyle;
  onAddProfileToConversation?: () => void;
}

/**
 * Combined Focus-Forward pill for Agent Profile + LLM / ACP Model selection.
 *
 * - Quiet ghost-until-hover trigger (`h-7`) inside the composer toolbar.
 * - Opens a wide two-column popover (Agent Profile on the left, live LLM
 *   Profile / ACP Model + Reasoning Effort on the right) when agent profiles
 *   are available, or a compact model-only popover otherwise.
 * - In active conversations, the Agent half shows a subtle lock while the
 *   Model half stays live-switchable.
 */
export function ChatInputAgentModelPicker({
  hasStartedConversation,
  markStyle = "brand-auto",
  onAddProfileToConversation,
}: ChatInputAgentModelPickerProps = {}) {
  const { t } = useTranslation("openhands");
  const { conversationId } = useOptionalConversationId();
  const { data: conversation } = useActiveConversation();
  const activeAcpProfile = useActiveAcpProfileDetail();
  const agentProfilesAvailable = useAgentProfileAvailability();
  const profileState = useChatInputProfileState();
  const llmProfileState = useChatInputLlmProfileState();
  const modelState = useChatInputModelState();
  const isModelUnlisted = useModelCatalogWarning();

  const [isOpen, setIsOpen] = React.useState(false);
  const triggerRef = React.useRef<HTMLButtonElement>(null);
  const popoverRef = useClickOutsideElement<HTMLDivElement>(
    () => setIsOpen(false),
    triggerRef,
  );
  useCloseOnEscape(isOpen, () => setIsOpen(false), triggerRef);

  const pickerKind = resolvePickerKind({ isAcp: modelState.isAcpContext });
  const isTaskRoute = conversationId?.startsWith("task-") ?? false;
  const isPreStart = !conversationId || hasStartedConversation === false;
  const hasAgentProfiles =
    agentProfilesAvailable && profileState.profiles.length > 0;
  const canSwitchAgentProfile = isPreStart && hasAgentProfiles && !isTaskRoute;

  const hasLlmSurface =
    pickerKind === "model"
      ? Boolean(modelState.displayModel)
      : !llmProfileState.isLoading &&
        (llmProfileState.profiles.length > 0 ||
          Boolean(onAddProfileToConversation));

  const isLoading =
    (agentProfilesAvailable && profileState.isLoading && !hasLlmSurface) ||
    (pickerKind === "llm-profile" &&
      llmProfileState.isLoading &&
      !hasAgentProfiles);

  if (isLoading || (!hasAgentProfiles && !hasLlmSurface)) {
    return null;
  }

  const currentProfile =
    profileState.profiles.find(
      (profile) =>
        profile.id != null && profile.id === profileState.currentProfileId,
    ) ?? null;

  const activeAcpServer =
    conversation?.acp_server ?? activeAcpProfile?.acp_server ?? null;
  const activeAgentKind =
    currentProfile?.agent_kind ??
    (modelState.isAcpContext ? "acp" : "openhands");
  const activeAgentName =
    profileState.currentProfileName ??
    (hasAgentProfiles ? t(I18nKey.CHAT$AGENT_PROFILE_PLACEHOLDER) : null);

  const rawModelLabel =
    pickerKind === "model"
      ? modelState.displayModel
      : (llmProfileState.currentProfileName ??
        (hasLlmSurface ? t(I18nKey.LLM$SELECT_MODEL_PLACEHOLDER) : null));
  const displayModelLabel = rawModelLabel ? truncateLabel(rawModelLabel) : null;

  const canSwitchModel =
    pickerKind === "model"
      ? modelState.showAcpPicker
      : llmProfileState.canSwitchProfile && llmProfileState.profiles.length > 0;

  const showSettingsLink = getLockedCloudHost() === null;
  const isCompletelyLocked =
    !canSwitchAgentProfile &&
    !canSwitchModel &&
    !showSettingsLink &&
    !onAddProfileToConversation;
  const isBusy = profileState.isSwitching || llmProfileState.isSwitching;

  const tooltipLabel = [activeAgentName, rawModelLabel]
    .filter(Boolean)
    .join(" · ");

  const pillContent = (
    <>
      {hasAgentProfiles && activeAgentName ? (
        <>
          <span
            className={cn(
              "inline-flex min-w-0 items-center gap-1.5",
              !canSwitchAgentProfile && "text-text-secondary opacity-75",
            )}
          >
            <AgentProfileMark
              name={currentProfile?.name ?? activeAgentName}
              agentKind={activeAgentKind}
              acpServer={activeAcpServer}
              markStyle={markStyle}
              size={13}
            />
            <span
              className={cn(
                "truncate",
                canSwitchAgentProfile ? "font-medium" : "font-normal",
              )}
            >
              {activeAgentName}
            </span>
            {!canSwitchAgentProfile && (
              <Lock
                className="size-3 shrink-0 opacity-65"
                aria-hidden
                data-testid="chat-input-agent-locked-icon"
              />
            )}
          </span>
          {displayModelLabel && (
            <>
              <span className="opacity-35" aria-hidden>
                {"·"}
              </span>
              <span
                className={cn(
                  "truncate",
                  !canSwitchAgentProfile
                    ? "font-medium text-contrast"
                    : "text-text-secondary",
                )}
              >
                {displayModelLabel}
              </span>
            </>
          )}
        </>
      ) : (
        <>
          <AgentProfileMark
            name={activeAgentName}
            agentKind={activeAgentKind}
            acpServer={activeAcpServer}
            markStyle={markStyle}
            size={13}
          />
          {displayModelLabel && (
            <span className="truncate font-medium">{displayModelLabel}</span>
          )}
        </>
      )}
      {pickerKind === "llm-profile" &&
        isModelUnlisted(llmProfileState.currentProfileModel) && (
          <ModelCatalogWarning compact />
        )}
    </>
  );

  if (isCompletelyLocked) {
    return (
      <span
        data-testid="chat-input-agent-model-locked"
        title={tooltipLabel || undefined}
        className={cn(chatInputPillLockedClassName, "max-w-72")}
      >
        {pillContent}
        {!hasAgentProfiles && <Lock className="size-3 shrink-0" aria-hidden />}
      </span>
    );
  }

  return (
    <div className="relative min-w-0">
      <button
        ref={triggerRef}
        type="button"
        className={cn(
          chatInputPillButtonClassName,
          "max-w-72",
          isOpen && chatInputPillOpenClassName,
        )}
        title={tooltipLabel || undefined}
        aria-label={
          tooltipLabel
            ? `${t(I18nKey.CHAT$AGENT_PROFILE_LABEL)}: ${tooltipLabel}`
            : t(I18nKey.CHAT$AGENT_PROFILE_LABEL)
        }
        data-testid="chat-input-agent-model-picker"
        aria-expanded={isOpen}
        aria-haspopup="dialog"
        disabled={isBusy}
        aria-busy={isBusy}
        onClick={(event) => {
          event.preventDefault();
          event.stopPropagation();
          setIsOpen((open) => !open);
        }}
      >
        {pillContent}
        <ComboboxCaretInline isOpen={isOpen} />
      </button>

      {isOpen && (
        <div
          ref={popoverRef}
          role="dialog"
          aria-label={t(I18nKey.CHAT$AGENT_PROFILE_LABEL)}
          data-testid="chat-input-agent-model-popover"
          className={cn(
            "absolute bottom-full left-0 z-60 mb-2 overflow-hidden rounded-xl border border-border bg-overlay text-foreground shadow-lg",
            hasAgentProfiles && hasLlmSurface
              ? "agent-model-popover-width"
              : "min-w-56 max-w-80",
          )}
        >
          <div
            className={cn(
              hasAgentProfiles && hasLlmSurface
                ? "grid grid-cols-1 sm:grid-cols-2"
                : "flex flex-col",
            )}
          >
            {hasAgentProfiles && (
              <div
                data-testid="agent-model-popover-profiles-column"
                className={cn(
                  "flex flex-col justify-between p-1.5",
                  hasLlmSurface &&
                    "border-b border-divider sm:border-r sm:border-b-0",
                )}
              >
                <div className="flex flex-col gap-0.5">
                  <div className="flex items-center justify-between gap-2 px-2 py-1">
                    <Typography.Text className="menu-caption-text font-semibold uppercase tracking-wide text-muted leading-4">
                      {t(I18nKey.CHAT$AGENT_PROFILE_LABEL)}
                    </Typography.Text>
                    {!canSwitchAgentProfile && (
                      <span
                        data-testid="agent-profile-locked-badge"
                        className="inline-flex items-center gap-1 text-2xs text-muted"
                      >
                        <Lock className="size-3 shrink-0" aria-hidden />
                        <span>{t(I18nKey.CHAT$AGENT_PROFILE_LOCKED)}</span>
                      </span>
                    )}
                  </div>
                  <ul className="flex flex-col gap-0.5">
                    {profileState.profiles.map((profile) => {
                      const isCurrent =
                        profile.id != null &&
                        profile.id === profileState.currentProfileId;
                      const isRowDisabled =
                        profileState.isSwitching ||
                        (!canSwitchAgentProfile && !isCurrent);

                      return (
                        <ContextMenuListItem
                          key={profile.id ?? profile.name}
                          testId={`chat-input-agent-profile-option-${profile.name}`}
                          isDisabled={isRowDisabled}
                          onClick={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            if (!canSwitchAgentProfile || isCurrent) {
                              if (isCurrent) setIsOpen(false);
                              return;
                            }
                            profileState.selectProfile(profile);
                            if (!hasLlmSurface) setIsOpen(false);
                          }}
                          className={cn(
                            "flex items-center gap-2 rounded-lg px-2 py-1.5",
                            isCurrent &&
                              "bg-interactive-selected text-contrast",
                            !canSwitchAgentProfile &&
                              !isCurrent &&
                              "opacity-40 cursor-not-allowed",
                          )}
                        >
                          <span className="flex w-5 shrink-0 items-center justify-center">
                            <AgentProfileMark
                              name={profile.name}
                              agentKind={profile.agent_kind}
                              acpServer={isCurrent ? activeAcpServer : null}
                              markStyle={markStyle}
                              size={12}
                            />
                          </span>
                          <span
                            className="flex-1 truncate text-xs font-medium leading-4"
                            title={profile.name}
                          >
                            {profile.name}
                          </span>
                          {profile.agent_kind === "acp" && (
                            <span className="shrink-0 font-mono text-3xs text-muted">
                              {t(I18nKey.CONVERSATION$ACP_AGENT_GENERIC)}
                            </span>
                          )}
                          {isCurrent && (
                            <CheckIcon
                              width={14}
                              height={14}
                              className="shrink-0"
                              aria-hidden
                            />
                          )}
                        </ContextMenuListItem>
                      );
                    })}
                  </ul>
                  {canSwitchAgentProfile && profileState.isInConversation && (
                    <div className="px-2 pt-1">
                      <Typography.Text className="menu-caption-text text-text-dim leading-4">
                        {t(I18nKey.CHAT$START_NEW_WITH_PROFILE_HINT)}
                      </Typography.Text>
                    </div>
                  )}
                </div>

                {showSettingsLink && (
                  <div className="mt-1.5 pt-1.5">
                    <Divider />
                    <NavigationLink
                      to="/settings/agents"
                      onClick={() => setIsOpen(false)}
                      className="mt-1 flex h-7 items-center gap-2 rounded-lg px-2 text-xs leading-5 text-muted transition-colors hover:bg-interactive-hover hover:text-contrast"
                    >
                      <SettingsGearIcon
                        width={14}
                        height={14}
                        className="shrink-0"
                        aria-hidden
                      />
                      <span className="truncate">
                        {t(I18nKey.CHAT$MANAGE_AGENT_PROFILES)}
                      </span>
                    </NavigationLink>
                  </div>
                )}
              </div>
            )}

            {hasLlmSurface && (
              <div
                data-testid="agent-model-popover-models-column"
                className="flex flex-col justify-between p-1.5"
              >
                <div className="flex flex-col gap-0.5">
                  <div className="flex items-center justify-between gap-2 px-2 py-1">
                    <Typography.Text className="menu-caption-text font-semibold uppercase tracking-wide text-muted leading-4">
                      {pickerKind === "model"
                        ? t(I18nKey.CHAT$ACP_MODEL_LABEL)
                        : t(I18nKey.CHAT$LLM_PROFILE_LABEL)}
                    </Typography.Text>
                    {canSwitchModel && (
                      <span className="text-2xs font-medium text-status-success">
                        {t(I18nKey.CHAT$MODEL_LIVE_BADGE)}
                      </span>
                    )}
                  </div>
                  <ul className="flex flex-col gap-0.5">
                    {pickerKind === "model" ? (
                      <ChatInputModelMenuContent
                        model={modelState}
                        onClose={() => setIsOpen(false)}
                      />
                    ) : (
                      <ChatInputLlmProfileMenuContent
                        onClose={() => setIsOpen(false)}
                        onAddProfileToConversation={onAddProfileToConversation}
                      />
                    )}
                  </ul>
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
