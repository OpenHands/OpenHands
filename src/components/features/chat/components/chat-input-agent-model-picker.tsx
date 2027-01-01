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
import { useLlmProfileReasoningEffort } from "#/hooks/use-llm-profile-reasoning-effort";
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
import {
  MissingSourceBadge,
  formatProfileSourceLabel,
} from "./llm-profile-source";
import { ChatInputModelMenuContent } from "./chat-input-model";
import {
  ChatInputEffortFlyout,
  ChatInputEffortOptions,
  type ChatInputEffortOptionsProps,
} from "./chat-input-effort-flyout";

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
type AgentModelSection = "agent" | "model" | "effort";

/** Popover widths in px: two columns (35rem) or one (24rem), plus the docked
 *  effort flyout (12rem) and its gap. Narrower than this, the popover switches
 *  to the compact one-section-open layout. */
const TWO_COLUMN_POPOVER_WIDTH_PX = 560;
const ONE_COLUMN_POPOVER_WIDTH_PX = 384;
const EFFORT_FLYOUT_WIDTH_WITH_GAP_PX = 198;
const VIEWPORT_GUTTER_PX = 16;
const MIN_POPOVER_HEIGHT_PX = 240;

/** The visible top and right edges for content inside `element`: the viewport,
 *  narrowed by every ancestor that clips its overflow. */
function getClippingBounds(element: HTMLElement): {
  top: number;
  left: number;
  right: number;
} {
  let top = 0;
  let left = 0;
  let right = window.innerWidth;
  for (
    let node = element.parentElement;
    node && node !== document.body;
    node = node.parentElement
  ) {
    const style = window.getComputedStyle(node);
    if (style.overflowX !== "visible" || style.overflowY !== "visible") {
      const nodeRect = node.getBoundingClientRect();
      if (nodeRect.width > 0 && nodeRect.height > 0) {
        top = Math.max(top, nodeRect.top);
        left = Math.max(left, nodeRect.left);
        right = Math.min(right, nodeRect.right);
      }
    }
  }
  return { top, left, right };
}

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
  const [openSection, setOpenSection] =
    React.useState<AgentModelSection>("model");
  const [isCompactLayout, setIsCompactLayout] = React.useState(false);
  const [compactBounds, setCompactBounds] = React.useState({
    width: 0,
    offset: 0,
  });
  const [popoverMaxHeight, setPopoverMaxHeight] = React.useState(480);

  const closePopover = React.useCallback(() => {
    setIsOpen(false);
    setFilterQuery("");
    setOpenSection("model");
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

  const llmProfileSources = llmProfileState.profileSources ?? {};
  const currentLlmProfileSource =
    pickerKind === "llm-profile" && llmProfileState.currentProfileName
      ? llmProfileSources[llmProfileState.currentProfileName]
      : undefined;
  const currentLlmSourceLabel = formatProfileSourceLabel(
    currentLlmProfileSource,
    t,
  );
  const hasMissingLlmProfile = Boolean(currentLlmProfileSource?.missing);
  const listedLlmProfileCount = llmProfileState.profiles.filter(
    (profile) => !llmProfileSources[profile.name]?.missing,
  ).length;

  const hasLlmSurface =
    pickerKind === "model"
      ? Boolean(modelState.displayModel)
      : !llmProfileState.isLoading &&
        (llmProfileState.profiles.length > 0 ||
          hasMissingLlmProfile ||
          Boolean(onAddProfileToConversation));

  const llmEffort = useLlmProfileReasoningEffort({
    profileName:
      pickerKind === "llm-profile" ? llmProfileState.currentProfileName : null,
    canSwitchProfile: llmProfileState.canSwitchProfile,
    enabled: pickerKind === "llm-profile" && hasLlmSurface,
  });

  // Pick the layout from the room the popover actually has: from the trigger
  // to the right and top edges of the nearest clipping container (the chat
  // pane, so an open sidebar or header counts). The height above the trigger
  // also caps the compact layout.
  const wideLayoutMinWidth =
    (hasAgentProfiles && hasLlmSurface
      ? TWO_COLUMN_POPOVER_WIDTH_PX
      : ONE_COLUMN_POPOVER_WIDTH_PX) + EFFORT_FLYOUT_WIDTH_WITH_GAP_PX;
  React.useLayoutEffect(() => {
    if (!isOpen) return undefined;
    const measureAvailableSpace = () => {
      const trigger = triggerRef.current;
      if (!trigger) return;
      const rect = trigger.getBoundingClientRect();
      const bounds = getClippingBounds(trigger);
      const width = Math.max(
        0,
        bounds.right - bounds.left - 2 * VIEWPORT_GUTTER_PX,
      );
      const panelWidth = Math.min(
        width,
        parseFloat(
          getComputedStyle(document.documentElement).fontSize || "16",
        ) * 22,
      );
      const panelLeft = Math.max(
        bounds.left + VIEWPORT_GUTTER_PX,
        Math.min(rect.left, bounds.right - VIEWPORT_GUTTER_PX - panelWidth),
      );
      setCompactBounds({ width: panelWidth, offset: panelLeft - rect.left });
      setIsCompactLayout(
        bounds.right - rect.left - VIEWPORT_GUTTER_PX < wideLayoutMinWidth,
      );
      setPopoverMaxHeight(
        Math.max(
          MIN_POPOVER_HEIGHT_PX,
          rect.top - bounds.top - VIEWPORT_GUTTER_PX,
        ),
      );
    };
    measureAvailableSpace();
    window.addEventListener("resize", measureAvailableSpace);
    window.addEventListener("scroll", measureAvailableSpace, true);
    return () => {
      window.removeEventListener("resize", measureAvailableSpace);
      window.removeEventListener("scroll", measureAvailableSpace, true);
    };
  }, [isOpen, wideLayoutMinWidth]);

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
    pickerKind === "model" ? acpEffortLabel : llmEffort.reasoningEffortLabel;

  const canSwitchModel =
    pickerKind === "model"
      ? modelState.showAcpPicker
      : llmProfileState.canSwitchProfile && listedLlmProfileCount > 0;

  const showSettingsLink =
    agentProfilesAvailable && getLockedCloudHost() === null;
  const isBusy = profileState.isSwitching || llmProfileState.isSwitching;

  const tooltipLabel = [
    activeAgentName,
    rawModelLabel,
    currentLlmSourceLabel,
    activeEffortLabel,
  ]
    .filter(Boolean)
    .join(" · ");

  const modelItemCount =
    pickerKind === "model"
      ? modelState.availableAcpModels.length
      : listedLlmProfileCount;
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
    llmEffort.effortChoices.length > 0 &&
    (conversationId ? !isTaskRoute : canSwitchModel);
  const isCompletelyLocked =
    !canSwitchAgentProfile &&
    !canSwitchModel &&
    !showLlmEffortRow &&
    !showAcpEffortRow &&
    !showSettingsLink &&
    !onAddProfileToConversation;

  const showModelColumnFooter =
    pickerKind === "llm-profile"
      ? Boolean(onAddProfileToConversation) || showSettingsLink
      : showSettingsLink;

  // Focus-Forward "3rd flyout": reasoning effort for the active model docks
  // beside the popover. On Home, LLM effort is stored as a launch-only
  // override (`selected_reasoning_effort`); in an active conversation it reads
  // the server-reported levels and switches conversation-scoped via
  // `/switch_reasoning_effort` (leaving the saved LLM profile untouched).
  let effortProps: ChatInputEffortOptionsProps | null = null;
  let effortBadgeLabel: string | null = null;
  if (showLlmEffortRow) {
    effortBadgeLabel =
      activeEffortLabel ?? llmEffort.defaultOption?.label ?? null;
    effortProps = {
      testId: "chat-input-llm-effort-section",
      defaultOption: llmEffort.defaultOption
        ? {
            value: null,
            label: llmEffort.defaultOption.label,
            testId: "chat-input-llm-effort-option-default",
          }
        : null,
      options: llmEffort.effortChoices.map((choice) => ({
        value: choice.value,
        label: choice.label,
        testId: `chat-input-llm-effort-option-${choice.value}`,
      })),
      selectedValue: llmEffort.reasoningEffort,
      disabled: !llmEffort.canEditEffort || llmEffort.isUpdating,
      onSelect: (value) => {
        void llmEffort.setReasoningEffort(value);
      },
    };
  } else if (showAcpEffortRow) {
    effortBadgeLabel =
      activeEffortLabel ?? acpDefaultEffortOption?.label ?? null;
    effortProps = {
      testId: "chat-input-acp-effort-section",
      defaultOption: acpDefaultEffortOption
        ? {
            value: acpDefaultEffortOption.value,
            label: acpDefaultEffortOption.label,
            testId: `chat-input-acp-effort-option-${acpDefaultEffortOption.value ?? "agent-default"}`,
          }
        : null,
      options: acpManualEffortOptions.map((option) => ({
        value: option.value,
        label: option.label,
        testId: `chat-input-acp-effort-option-${option.value}`,
      })),
      selectedValue: modelState.selectedEffort,
      onSelect: (effort) => {
        switchAcpEffort.mutate({
          conversationId: modelState.switchConversationId,
          effort,
        });
      },
    };
  }
  const effortBadge = effortBadgeLabel ? (
    <span
      data-testid="chat-input-effort-badge"
      className="inline-flex max-w-24 shrink-0 items-center gap-0.5 rounded bg-contrast/8 px-1.5 py-0.5 font-mono text-3xs text-contrast"
    >
      <span className="truncate">{effortBadgeLabel}</span>
      <span aria-hidden>{"›"}</span>
    </span>
  ) : null;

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
      {pickerKind === "llm-profile" && hasMissingLlmProfile && (
        <MissingSourceBadge
          compact
          testId="chat-input-llm-profile-missing-source"
        />
      )}
      {pickerKind === "llm-profile" && currentLlmSourceLabel && (
        <span
          className="min-w-0 truncate text-xs text-muted"
          data-testid="chat-input-llm-profile-source"
        >
          {currentLlmSourceLabel}
        </span>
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

  const agentCaptionRow = (
    <div className="flex items-center justify-between gap-2 px-2 py-1">
      <Typography.Text
        size="menuCaption"
        weight="semibold"
        casing="uppercase"
        tracking="wide"
        leading="4"
        className="text-muted"
      >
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
  );
  const agentProfileList = (
    <>
      <ul
        className={cn(
          "custom-scrollbar-always flex flex-col gap-0.5 overflow-y-auto pr-0.5",
          isCompactLayout ? "min-h-0" : "max-h-60",
        )}
      >
        {profileState.profiles.map((profile) => {
          const isCurrent =
            profile.id != null && profile.id === profileState.currentProfileId;
          const isRowDisabled =
            profileState.isSwitching || (!canSwitchAgentProfile && !isCurrent);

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
                isCurrent && "bg-interactive-selected text-contrast",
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
          <Typography.Text
            size="menuCaption"
            leading="4"
            className="text-text-dim"
          >
            {t(I18nKey.CHAT$START_NEW_WITH_PROFILE_HINT)}
          </Typography.Text>
        </div>
      )}
    </>
  );
  const agentProfileFooter = showSettingsLink ? (
    <div className="mt-1.5 pt-1.5">
      <Divider />
      <NavigationLink
        to="/agents"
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
  ) : null;
  const modelCaptionRow = (
    <div className="flex items-center justify-between gap-2 px-2 py-1">
      <span className="inline-flex items-center gap-1.5">
        <Typography.Text
          size="menuCaption"
          weight="semibold"
          casing="uppercase"
          tracking="wide"
          leading="4"
          className="text-muted"
        >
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
  );
  const modelSearchField = showSearch ? (
    <div className="px-1">
      <div className="flex h-7 items-center gap-1.5 rounded-lg border border-border-subtle bg-base-secondary px-2 focus-within:border-focus/50">
        <Search className="size-3.5 shrink-0 text-muted" aria-hidden />
        <input
          type="text"
          value={filterQuery}
          onChange={(event) => setFilterQuery(event.target.value)}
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
            aria-label={t(I18nKey.COMMAND_MENU$CLEAR_SEARCH_LABEL)}
            className="shrink-0 cursor-pointer text-muted hover:text-contrast"
          >
            <X className="size-3" aria-hidden />
          </button>
        )}
      </div>
    </div>
  ) : null;
  const modelOptionList = (
    <ul
      className={cn(
        "custom-scrollbar-always flex flex-col gap-0.5 overflow-y-auto pr-0.5",
        isCompactLayout ? "min-h-0" : "max-h-60",
      )}
    >
      {pickerKind === "model" ? (
        <ChatInputModelMenuContent
          model={modelState}
          onClose={closePopover}
          filterQuery={filterQuery}
          hideSectionLabel
          hideEffortSection
          hideFooter
          currentRowAccessory={effortBadge}
        />
      ) : (
        <ChatInputLlmProfileMenuContent
          onClose={closePopover}
          onAddProfileToConversation={onAddProfileToConversation}
          filterQuery={filterQuery}
          hideSectionLabel
          hideFooter
          currentRowAccessory={effortBadge}
        />
      )}
    </ul>
  );
  const modelColumnFooter = showModelColumnFooter ? (
    <div className="pt-0.5">
      <Divider />
      {pickerKind === "llm-profile" && onAddProfileToConversation ? (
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
          to={pickerKind === "model" ? modelState.destinationPath : "/agents"}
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
  ) : null;

  const sectionSummaries: Record<AgentModelSection, string | null> = {
    agent: activeAgentName,
    model: rawModelLabel,
    effort: effortBadgeLabel,
  };
  const compactSections: AgentModelSection[] = [
    ...(hasAgentProfiles ? (["agent"] as const) : []),
    ...(hasLlmSurface ? (["model"] as const) : []),
    ...(effortProps ? (["effort"] as const) : []),
  ];
  const sectionLabels: Record<AgentModelSection, string> = {
    agent: t(I18nKey.CHAT$AGENT_PROFILE_LABEL),
    model:
      pickerKind === "model"
        ? t(I18nKey.CHAT$ACP_MODEL_LABEL)
        : t(I18nKey.CHAT$LLM_PROFILE_LABEL),
    effort: t(I18nKey.SCHEMA$LLM$REASONING_EFFORT$LABEL),
  };
  const activeCompactSection = compactSections.includes(openSection)
    ? openSection
    : compactSections[0];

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
          style={
            {
              "--compact-picker-offset": isCompactLayout
                ? `${compactBounds.offset}px`
                : "0px",
              "--compact-picker-width": `${compactBounds.width}px`,
              "--agent-model-popover-max-height": `${popoverMaxHeight}px`,
            } as React.CSSProperties
          }
          className="absolute bottom-full left-(--compact-picker-offset) z-60 mb-2"
        >
          {isCompactLayout ? (
            <div
              role="dialog"
              aria-label={t(I18nKey.CHAT$AGENT_PROFILE_LABEL)}
              data-testid="chat-input-agent-model-popover"
              data-layout="compact"
              className="agent-model-popover-compact-width agent-model-popover-max-height flex flex-col overflow-hidden rounded-xl border border-border bg-overlay p-1.5 text-foreground shadow-lg"
            >
              {compactSections.map((section, index) => {
                const isSectionOpen = section === activeCompactSection;
                const isSectionLocked =
                  section === "agent" && !canSwitchAgentProfile;
                const summary = sectionSummaries[section];
                return (
                  <div
                    key={section}
                    className={cn(
                      "flex flex-col",
                      isSectionOpen && "min-h-0 flex-1",
                      index > 0 && "border-t border-divider",
                    )}
                  >
                    <button
                      type="button"
                      data-testid={`agent-model-section-toggle-${section}`}
                      aria-expanded={isSectionOpen}
                      aria-controls={`agent-model-section-${section}`}
                      disabled={isSectionLocked}
                      onClick={(event) => {
                        event.preventDefault();
                        event.stopPropagation();
                        setOpenSection(section);
                      }}
                      className={cn(
                        "flex h-9 w-full shrink-0 items-center gap-2 rounded-lg px-2 text-left text-xs transition-colors",
                        isSectionLocked
                          ? "cursor-default"
                          : "cursor-pointer hover:bg-interactive-hover-low",
                      )}
                    >
                      <span className="menu-caption-text shrink-0 font-semibold uppercase tracking-wide text-muted leading-4">
                        {sectionLabels[section]}
                      </span>
                      <span className="min-w-0 flex-1 truncate text-right text-contrast">
                        {summary}
                      </span>
                      {isSectionLocked ? (
                        <Lock
                          className="size-3 shrink-0 opacity-65"
                          aria-hidden
                          data-testid="agent-profile-locked-badge"
                        />
                      ) : (
                        <ComboboxCaretInline isOpen={isSectionOpen} />
                      )}
                    </button>
                    {isSectionOpen && (
                      <div
                        id={`agent-model-section-${section}`}
                        data-testid={
                          section === "agent"
                            ? "agent-model-popover-profiles-column"
                            : section === "model"
                              ? "agent-model-popover-models-column"
                              : undefined
                        }
                        className="flex min-h-0 flex-1 flex-col gap-1 pb-1"
                      >
                        {section === "agent" && (
                          <>
                            {agentProfileList}
                            {agentProfileFooter}
                          </>
                        )}
                        {section === "model" && (
                          <>
                            {modelSearchField}
                            {modelOptionList}
                            {modelColumnFooter}
                          </>
                        )}
                        {section === "effort" && effortProps && (
                          <div className="custom-scrollbar-always min-h-0 overflow-y-auto text-xs">
                            <ChatInputEffortOptions {...effortProps} />
                          </div>
                        )}
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ) : (
            <>
              <div
                role="dialog"
                aria-label={t(I18nKey.CHAT$AGENT_PROFILE_LABEL)}
                data-testid="chat-input-agent-model-popover"
                data-layout="wide"
                className={cn(
                  "overflow-hidden rounded-xl border border-border bg-overlay text-foreground shadow-lg",
                  hasAgentProfiles && hasLlmSurface
                    ? "agent-model-popover-width"
                    : "min-w-72 max-w-96",
                )}
              >
                <div
                  className={cn(
                    hasAgentProfiles && hasLlmSurface
                      ? "grid agent-model-popover-grid"
                      : "flex flex-col",
                  )}
                >
                  {hasAgentProfiles && (
                    <div
                      data-testid="agent-model-popover-profiles-column"
                      className={cn(
                        "flex flex-col justify-between p-1.5",
                        hasLlmSurface && "border-r border-divider",
                      )}
                    >
                      <div className="flex flex-col gap-0.5">
                        {agentCaptionRow}
                        {agentProfileList}
                      </div>
                      {agentProfileFooter}
                    </div>
                  )}

                  {hasLlmSurface && (
                    <div
                      data-testid="agent-model-popover-models-column"
                      className="flex min-w-0 flex-col justify-between gap-1.5 p-1.5"
                    >
                      <div className="flex min-w-0 flex-col gap-1">
                        {modelCaptionRow}
                        {modelSearchField}
                        {modelOptionList}
                      </div>
                      {modelColumnFooter}
                    </div>
                  )}
                </div>
              </div>
              {effortProps && (
                <ChatInputEffortFlyout
                  {...effortProps}
                  align={conversationId ? "bottom" : "top"}
                  modelLabel={rawModelLabel}
                />
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}
