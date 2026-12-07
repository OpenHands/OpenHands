import React from "react";
import { Lock, Search, Sparkles, X } from "lucide-react";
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
import { labelForAcpEffort } from "#/constants/acp-providers";
import { useOptionalConversationId } from "#/hooks/use-conversation-id";
import { useActiveConversation } from "#/hooks/query/use-active-conversation";
import { useActiveAcpProfileDetail } from "#/hooks/query/use-active-acp-profile-detail";
import { useAgentProfileAvailability } from "#/hooks/use-agent-profile-availability";
import { useChatInputProfileState } from "#/hooks/use-chat-input-profile-state";
import { useChatInputLlmProfileState } from "#/hooks/use-chat-input-llm-profile-state";
import { useChatInputModelState } from "#/hooks/use-chat-input-model-state";
import { useSwitchAcpEffort } from "#/hooks/mutation/use-switch-acp-effort";
import {
  LLM_REASONING_EFFORT_OPTIONS,
  getReasoningEffortI18nKey,
  useLlmProfileReasoningEffort,
} from "#/hooks/use-llm-profile-reasoning-effort";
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
const PROFILE_SEARCH_THRESHOLD = 8;

function truncateLabel(label: string): string {
  return label.length <= MODEL_LABEL_MAX_CHARS
    ? label
    : `${label.slice(0, MODEL_LABEL_MAX_CHARS)}…`;
}

export interface ChatInputAgentModelPickerProps {
  hasStartedConversation?: boolean;
  markStyle?: AgentMarkStyle;
  /**
   * Whether to show the agent profile name next to the brand mark on the
   * trigger pill. Defaults to `false` (Brand Mark + Model + Effort) so the
   * reasoning effort stays visible without crowding the toolbar; the full
   * Agent Profile list remains in the left column of the popover.
   */
  showAgentName?: boolean;
  onAddProfileToConversation?: () => void;
}

/**
 * Combined Focus-Forward pill for Agent Profile + LLM / ACP Model + Reasoning
 * Effort selection.
 *
 * - Defaults to the compact Brand Mark trigger (`[Mark] Model · Effort ▾`)
 *   with ghost-until-hover styling (`h-7`) inside the composer toolbar.
 * - Opens a wide two-column popover (Agent Profile on the left, live LLM
 *   Profile / ACP Model with search filter + bounded scroll + pinned Reasoning
 *   Effort row on the right) when agent profiles are available, or a compact
 *   model-only popover otherwise.
 * - In active conversations, the Agent column shows a Locked badge while the
 *   Model and Reasoning Effort controls stay live-switchable.
 */
export function ChatInputAgentModelPicker({
  hasStartedConversation,
  markStyle = "brand-auto",
  showAgentName = false,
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
  const switchAcpEffort = useSwitchAcpEffort();
  const isModelUnlisted = useModelCatalogWarning();

  const [isOpen, setIsOpen] = React.useState(false);
  const [filterQuery, setFilterQuery] = React.useState("");

  const closePopover = React.useCallback(() => {
    setIsOpen(false);
    setFilterQuery("");
  }, []);

  const triggerRef = React.useRef<HTMLButtonElement>(null);
  const popoverRef = useClickOutsideElement<HTMLDivElement>(
    closePopover,
    triggerRef,
  );
  useCloseOnEscape(isOpen, closePopover, triggerRef);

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

  const llmEffort = useLlmProfileReasoningEffort({
    profileName:
      pickerKind === "llm-profile" ? llmProfileState.currentProfileName : null,
    canSwitchProfile: llmProfileState.canSwitchProfile,
    enabled: pickerKind === "llm-profile" && hasLlmSurface,
  });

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

  const acpEffortLabel =
    pickerKind === "model"
      ? labelForAcpEffort(modelState.selectedEffort, modelState.effortChoices)
      : null;

  const rawModelLabel = (() => {
    if (pickerKind === "model") {
      if (
        acpEffortLabel &&
        modelState.displayModel?.endsWith(` · ${acpEffortLabel}`)
      ) {
        return modelState.displayModel.slice(0, -(acpEffortLabel.length + 3));
      }
      return modelState.displayModel;
    }
    return (
      llmProfileState.currentProfileName ??
      (hasLlmSurface ? t(I18nKey.LLM$SELECT_MODEL_PLACEHOLDER) : null)
    );
  })();

  const displayModelLabel = rawModelLabel ? truncateLabel(rawModelLabel) : null;
  const activeEffortLabel =
    pickerKind === "model"
      ? acpEffortLabel
      : llmEffort.reasoningEffort
        ? t(getReasoningEffortI18nKey(llmEffort.reasoningEffort))
        : null;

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

  const tooltipLabel = [activeAgentName, rawModelLabel, activeEffortLabel]
    .filter(Boolean)
    .join(" · ");

  const modelItemCount =
    pickerKind === "model"
      ? modelState.availableAcpModels.length
      : llmProfileState.profiles.length;
  const showSearch =
    modelItemCount >= PROFILE_SEARCH_THRESHOLD && canSwitchModel;

  const explicitDefaultAcpChoice =
    modelState.effortChoices.find(
      (choice) => choice.value.trim().toLowerCase() === "default",
    ) ?? null;
  const acpDefaultEffortOption = modelState.agentDefaultEffortLabel
    ? {
        value: null as string | null,
        label: modelState.agentDefaultEffortLabel,
      }
    : explicitDefaultAcpChoice;
  const acpManualEffortOptions = explicitDefaultAcpChoice
    ? modelState.effortChoices.filter(
        (choice) => choice.value !== explicitDefaultAcpChoice.value,
      )
    : modelState.effortChoices;
  const showAcpEffortRow =
    pickerKind === "model" &&
    modelState.showAcpPicker &&
    modelState.effortChoices.length > 0;
  const showLlmEffortRow =
    pickerKind === "llm-profile" &&
    Boolean(llmProfileState.currentProfileName) &&
    canSwitchModel;

  const showModelColumnFooter =
    pickerKind === "llm-profile"
      ? Boolean(onAddProfileToConversation) || showSettingsLink
      : showSettingsLink;

  const pillContent = (
    <>
      {showAgentName && hasAgentProfiles && activeAgentName ? (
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
            name={currentProfile?.name ?? activeAgentName}
            agentKind={activeAgentKind}
            acpServer={activeAcpServer}
            markStyle={markStyle}
            size={13}
          />
          {displayModelLabel ? (
            <span className="truncate font-medium">{displayModelLabel}</span>
          ) : activeAgentName ? (
            <span className="truncate font-medium">{activeAgentName}</span>
          ) : null}
        </>
      )}
      {activeEffortLabel && (
        <>
          <span className="opacity-45" aria-hidden>
            {"·"}
          </span>
          <span
            data-testid="chat-input-effort-label"
            className="truncate text-muted"
          >
            {activeEffortLabel}
          </span>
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
        {(!hasAgentProfiles || !showAgentName) && (
          <Lock className="size-3 shrink-0" aria-hidden />
        )}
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
          if (isOpen) {
            closePopover();
          } else {
            setIsOpen(true);
          }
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
              : "min-w-72 max-w-96",
          )}
        >
          <div
            className={cn(
              hasAgentProfiles && hasLlmSurface
                ? "grid grid-cols-1 sm:agent-model-popover-grid"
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
                  <ul className="custom-scrollbar-always flex max-h-60 flex-col gap-0.5 overflow-y-auto pr-0.5">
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
                              if (isCurrent) closePopover();
                              return;
                            }
                            profileState.selectProfile(profile);
                            if (!hasLlmSurface) closePopover();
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
                      onClick={closePopover}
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
                className="flex min-w-0 flex-col justify-between gap-1.5 p-1.5"
              >
                <div className="flex min-w-0 flex-col gap-1">
                  <div className="flex items-center justify-between gap-2 px-2 py-1">
                    <span className="inline-flex items-center gap-1.5">
                      <Typography.Text className="menu-caption-text font-semibold uppercase tracking-wide text-muted leading-4">
                        {pickerKind === "model"
                          ? t(I18nKey.CHAT$ACP_MODEL_LABEL)
                          : t(I18nKey.CHAT$LLM_PROFILE_LABEL)}
                      </Typography.Text>
                      {modelItemCount > 0 && (
                        <span
                          data-testid="chat-input-model-count"
                          className="rounded bg-surface px-1 font-mono text-3xs text-text-secondary"
                        >
                          {modelItemCount}
                        </span>
                      )}
                    </span>
                    {canSwitchModel && (
                      <span className="text-2xs font-medium text-status-success">
                        {t(I18nKey.CHAT$MODEL_LIVE_BADGE)}
                      </span>
                    )}
                  </div>

                  {showSearch && (
                    <div className="px-1">
                      <div className="flex h-7 items-center gap-1.5 rounded-lg border border-border-subtle bg-base-secondary px-2 focus-within:border-focus/50">
                        <Search
                          className="size-3.5 shrink-0 text-muted"
                          aria-hidden
                        />
                        <input
                          type="text"
                          value={filterQuery}
                          onChange={(event) =>
                            setFilterQuery(event.target.value)
                          }
                          placeholder={t(I18nKey.CHAT$FILTER_LLM_PROFILES)}
                          aria-label={t(I18nKey.CHAT$FILTER_LLM_PROFILES)}
                          data-testid="chat-input-llm-filter"
                          className="w-full min-w-0 bg-transparent text-xs text-contrast outline-none placeholder:text-muted"
                        />
                        {filterQuery && (
                          <button
                            type="button"
                            onClick={(event) => {
                              event.preventDefault();
                              event.stopPropagation();
                              setFilterQuery("");
                            }}
                            aria-label={t(
                              I18nKey.COMMAND_MENU$CLEAR_SEARCH_LABEL,
                            )}
                            className="shrink-0 cursor-pointer text-muted hover:text-contrast"
                          >
                            <X className="size-3" aria-hidden />
                          </button>
                        )}
                      </div>
                    </div>
                  )}

                  <ul className="custom-scrollbar-always flex max-h-60 flex-col gap-0.5 overflow-y-auto pr-0.5">
                    {pickerKind === "model" ? (
                      <ChatInputModelMenuContent
                        model={modelState}
                        onClose={closePopover}
                        filterQuery={filterQuery}
                        hideSectionLabel
                        hideEffortSection
                        hideFooter
                      />
                    ) : (
                      <ChatInputLlmProfileMenuContent
                        onClose={closePopover}
                        onAddProfileToConversation={onAddProfileToConversation}
                        filterQuery={filterQuery}
                        hideSectionLabel
                        hideFooter
                      />
                    )}
                  </ul>
                </div>

                <div className="flex flex-col gap-1.5">
                  {showLlmEffortRow && (
                    <div
                      data-testid="chat-input-llm-effort-section"
                      className="flex flex-col gap-1 pt-1"
                    >
                      <Divider />
                      <div
                        role="group"
                        aria-label={t(
                          I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL,
                        )}
                        className={cn(
                          "px-1 pt-1",
                          (!llmEffort.canEditEffort || llmEffort.isUpdating) &&
                            "opacity-60",
                        )}
                      >
                        <div className="flex items-center justify-between gap-2">
                          <Typography.Text className="menu-caption-text shrink-0 font-semibold uppercase tracking-wide text-muted leading-4">
                            {t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL)}
                          </Typography.Text>
                          <button
                            type="button"
                            title={t(I18nKey.SETTINGS$PROFILE_DEFAULT)}
                            data-testid="chat-input-llm-effort-option-default"
                            aria-pressed={llmEffort.reasoningEffort === null}
                            disabled={
                              !llmEffort.canEditEffort || llmEffort.isUpdating
                            }
                            onClick={(event) => {
                              event.preventDefault();
                              event.stopPropagation();
                              void llmEffort.setReasoningEffort(null);
                            }}
                            className={cn(
                              "max-w-44 truncate rounded-md px-2 py-0.5 text-2xs leading-4 transition-colors",
                              llmEffort.canEditEffort && !llmEffort.isUpdating
                                ? "cursor-pointer"
                                : "cursor-not-allowed",
                              llmEffort.reasoningEffort === null
                                ? "bg-contrast font-semibold text-contrast-foreground"
                                : "bg-surface text-muted hover:text-contrast",
                            )}
                          >
                            {t(I18nKey.SETTINGS$PROFILE_DEFAULT)}
                          </button>
                        </div>
                        <div
                          data-testid="chat-input-llm-effort-grid"
                          className="custom-scrollbar-always mt-1.5 grid max-h-24 grid-cols-3 gap-0.5 overflow-y-auto rounded-lg bg-surface p-0.5"
                        >
                          {LLM_REASONING_EFFORT_OPTIONS.map((level) => {
                            const isSelected =
                              llmEffort.reasoningEffort === level;
                            const label = t(getReasoningEffortI18nKey(level));
                            return (
                              <button
                                key={level}
                                type="button"
                                title={label}
                                data-testid={`chat-input-llm-effort-option-${level}`}
                                aria-pressed={isSelected}
                                disabled={
                                  !llmEffort.canEditEffort ||
                                  llmEffort.isUpdating
                                }
                                onClick={(event) => {
                                  event.preventDefault();
                                  event.stopPropagation();
                                  void llmEffort.setReasoningEffort(level);
                                }}
                                className={cn(
                                  "truncate rounded-md px-1.5 py-1 text-center text-xs leading-4 transition-colors",
                                  llmEffort.canEditEffort &&
                                    !llmEffort.isUpdating
                                    ? "cursor-pointer"
                                    : "cursor-not-allowed",
                                  isSelected
                                    ? "bg-contrast font-semibold text-contrast-foreground"
                                    : "text-muted hover:text-contrast",
                                )}
                              >
                                {label}
                              </button>
                            );
                          })}
                        </div>
                      </div>
                    </div>
                  )}

                  {showAcpEffortRow && (
                    <div
                      data-testid="chat-input-acp-effort-section"
                      className="flex flex-col gap-1 pt-1"
                    >
                      <Divider />
                      <div
                        role="group"
                        aria-label={t(
                          I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL,
                        )}
                        className="px-1 pt-1"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <Typography.Text className="menu-caption-text shrink-0 font-semibold uppercase tracking-wide text-muted leading-4">
                            {t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL)}
                          </Typography.Text>
                          {acpDefaultEffortOption && (
                            <button
                              type="button"
                              title={acpDefaultEffortOption.label}
                              data-testid={`chat-input-acp-effort-option-${acpDefaultEffortOption.value ?? "agent-default"}`}
                              aria-pressed={
                                acpDefaultEffortOption.value ===
                                modelState.selectedEffort
                              }
                              onClick={(event) => {
                                event.preventDefault();
                                event.stopPropagation();
                                if (
                                  acpDefaultEffortOption.value !==
                                  modelState.selectedEffort
                                ) {
                                  switchAcpEffort.mutate({
                                    conversationId:
                                      modelState.switchConversationId,
                                    effort: acpDefaultEffortOption.value,
                                  });
                                }
                              }}
                              className={cn(
                                "max-w-44 cursor-pointer truncate rounded-md px-2 py-0.5 text-2xs leading-4 transition-colors",
                                acpDefaultEffortOption.value ===
                                  modelState.selectedEffort
                                  ? "bg-contrast font-semibold text-contrast-foreground"
                                  : "bg-surface text-muted hover:text-contrast",
                              )}
                            >
                              {acpDefaultEffortOption.label}
                            </button>
                          )}
                        </div>
                        {acpManualEffortOptions.length > 0 && (
                          <div
                            data-testid="chat-input-acp-effort-grid"
                            className="custom-scrollbar-always mt-1.5 grid max-h-24 grid-cols-3 gap-0.5 overflow-y-auto rounded-lg bg-surface p-0.5"
                          >
                            {acpManualEffortOptions.map((option) => {
                              const isSelected =
                                option.value === modelState.selectedEffort;
                              return (
                                <button
                                  key={option.value}
                                  type="button"
                                  title={option.label}
                                  data-testid={`chat-input-acp-effort-option-${option.value}`}
                                  aria-pressed={isSelected}
                                  onClick={(event) => {
                                    event.preventDefault();
                                    event.stopPropagation();
                                    if (
                                      option.value !== modelState.selectedEffort
                                    ) {
                                      switchAcpEffort.mutate({
                                        conversationId:
                                          modelState.switchConversationId,
                                        effort: option.value,
                                      });
                                    }
                                  }}
                                  className={cn(
                                    "cursor-pointer truncate rounded-md px-1.5 py-1 text-center text-xs leading-4 transition-colors",
                                    isSelected
                                      ? "bg-contrast font-semibold text-contrast-foreground"
                                      : "text-muted hover:text-contrast",
                                  )}
                                >
                                  {option.label}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </div>
                    </div>
                  )}

                  {showModelColumnFooter && (
                    <div className="pt-0.5">
                      <Divider />
                      {pickerKind === "llm-profile" &&
                      onAddProfileToConversation ? (
                        <button
                          type="button"
                          data-testid="chat-input-add-llm-profile-to-conversation"
                          onClick={(event) => {
                            event.preventDefault();
                            event.stopPropagation();
                            closePopover();
                            onAddProfileToConversation();
                          }}
                          className="mt-1 flex h-7 w-full cursor-pointer items-center gap-2 rounded-lg px-2 text-left text-xs leading-5 text-muted transition-colors hover:bg-interactive-hover hover:text-contrast"
                        >
                          <Sparkles className="size-3.5 shrink-0" aria-hidden />
                          <span className="truncate">
                            {t(I18nKey.SETTINGS$ADD_LLM_PROFILE)}
                          </span>
                        </button>
                      ) : (
                        <NavigationLink
                          to={
                            pickerKind === "model"
                              ? modelState.destinationPath
                              : "/settings/llm"
                          }
                          onClick={closePopover}
                          className="mt-1 flex h-7 items-center gap-2 rounded-lg px-2 text-xs leading-5 text-muted transition-colors hover:bg-interactive-hover hover:text-contrast"
                        >
                          <SettingsGearIcon
                            width={14}
                            height={14}
                            className="shrink-0"
                            aria-hidden
                          />
                          <span className="truncate">
                            {pickerKind === "model"
                              ? modelState.destinationLabel
                              : t(I18nKey.SETTINGS$LLM_PROFILES)}
                          </span>
                        </NavigationLink>
                      )}
                    </div>
                  )}
                </div>
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}
