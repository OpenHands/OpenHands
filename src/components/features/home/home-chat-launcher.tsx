import { useConversationLaunchStore } from "#/stores/conversation-launch-store";
import { useConversationWorkspace } from "#/hooks/query/use-conversation-workspace";
import { type DragEvent, useEffect, useRef, useState } from "react";
import toast from "react-hot-toast";
import { useTranslation } from "react-i18next";
import { Puzzle } from "lucide-react";
import { ConversationStartupProgress } from "#/components/features/chat/conversation-startup-progress";
import { CustomChatInput } from "#/components/features/chat/custom-chat-input";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import {
  useAddWorkspaces,
  useAddWorkspaceParents,
} from "#/hooks/mutation/use-local-workspaces-mutations";
import { useLocalWorkspaces } from "#/hooks/query/use-local-workspaces";
import { useResolvedWorkspaces } from "#/hooks/query/use-resolved-workspaces";
import { useLlmProfiles } from "#/hooks/query/use-llm-profiles";
import {
  isModelCommand,
  useModelInterceptor,
} from "#/hooks/chat/use-model-interceptor";
import { useLlmConfigured } from "#/hooks/use-llm-configured";
import { HOME_PROMPT_DRAFT_KEY } from "#/hooks/chat/use-draft-persistence";
import { useChatAttachmentUpload } from "#/hooks/chat/use-chat-attachment-upload";
import { useConversationStore } from "#/stores/conversation-store";
import { useHomeStore } from "#/stores/home-store";
import { useModelStore } from "#/stores/model-store";
import {
  clearPendingHomeModelPick,
  hasPendingHomeModelPick,
} from "#/hooks/use-chat-input-llm-profile-state";
import type { WorkspaceMode } from "#/api/conversation-metadata-store";
import { setPendingTaskAttachments } from "#/stores/pending-task-attachments-store";
import { enqueueHomeTaskPendingMessage } from "#/utils/enqueue-home-task-pending-message";
import { sendMessageWithAttachments } from "#/utils/send-message-with-attachments";
import { useNavigation } from "#/context/navigation-context";
import { useIsCreatingConversation } from "#/hooks/use-is-creating-conversation";
import { useRememberedRepositorySelection } from "#/hooks/use-remembered-repository-selection";
import { LocalWorkspace } from "#/types/workspace";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";
import {
  displayErrorToast,
  TOAST_OPTIONS,
} from "#/utils/custom-toast-handlers";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { getWorkspacesUnsupportedMessage } from "#/utils/workspaces-compatibility";
import {
  DEFAULT_WORKSPACE_MODE,
  getDefaultWorkspaceMode,
  getWorkspaceModeChoices,
  getWorkspaceModeOptions,
  readStoredEnvironmentChipDisplay,
  readStoredLocalWorkspaceMode,
  writeStoredEnvironmentChipDisplay,
  writeStoredLocalWorkspaceMode,
  type EnvironmentChipDisplay,
} from "#/utils/workspace-mode";
import { useSettings } from "#/hooks/query/use-settings";
import { WorkspaceModeSelector } from "#/components/features/chat/workspace-mode-selector";
import type {
  GitLabBrokerAccess,
  GitLabBrokerSelection,
  PluginSpec,
} from "#/api/conversation-service/agent-server-conversation-service.types";
import { markAutomationSetupHandoff } from "#/api/automation-setup-handoff-store";
import { getGitLabRelayRefusalCode } from "#/utils/gitlab-relay-error";
import {
  useGitLabRelayHandoffStore,
  type GitLabRelayLaunchIntent,
} from "#/stores/gitlab-relay-handoff-store";
import { useGitLabRelayAvailability } from "#/hooks/query/use-gitlab-relay-availability";
import { PluginPickerModal } from "#/components/features/plugins/plugin-picker-modal";
import { PluginPickerTrigger } from "#/components/features/plugins/plugin-picker-trigger";
import { RecommendedAutomationsLauncher } from "#/components/features/automations/recommended-automations-launcher";
import { useHomeRecommendedAutomationsDismissed } from "./use-home-recommended-automations-dismissed";
import { writeHomeRecommendedAutomationsDismissed } from "./home-recommended-automations-storage";
import { PinnedAutomationsDashboard } from "./featured-automations/pinned-automations-dashboard";
import { RunningAutomationsList } from "./featured-automations/running-automations-list";
import { HomeHeaderTitle } from "./home-header/home-header-title";
import { getActiveFlavor } from "#/flavors/registry";
import {
  FlavorHomeAttachButton,
  FlavorHomeDropZone,
  FlavorHomeFileRejected,
} from "#/components/features/flavors/flavor-home-attachment";
import { FlavorHomeStarters } from "#/components/features/flavors/flavor-home-starters";
import { FlavorRecommendedConnectors } from "#/components/features/flavors/flavor-recommended-connectors";
import { AuthorizeTestModal } from "#/components/features/cyber/authorize-test-modal";
import { CyberComposerActions } from "#/components/features/cyber/cyber-composer-actions";
import { CyberHomeSteps } from "#/components/features/cyber/cyber-home-steps";
import {
  CyberRunRefusedNextStep,
  cyberRunRefusalText,
} from "#/components/features/cyber/cyber-run-refused";
import { DomainVerifyModal } from "#/components/features/cyber/domain-verify-modal";
import { useCyberHome } from "#/components/features/cyber/use-cyber-home";
import { useConfirmCyberAuthorization } from "#/hooks/mutation/use-cyber-domain-mutations";
import { getCyberRunRefusal } from "#/utils/cyber-run-refusal";
import {
  HomeLauncherModeToggle,
  type HomeLauncherMode,
} from "./home-launcher-mode-toggle";
import { GitControlBarBranchButton } from "#/components/features/chat/git-control-bar-branch-button";
import { WorkspaceSelectorChip } from "./workspace-selector-chip";
import { FolderBrowserModal } from "./workspace-dropdown/folder-browser-modal";
import { OpenWorkspaceDialog } from "./open-workspace-dialog";
import { OpenRepositoryDialog } from "./open-repository-dialog";
import { GitLabRelayOptIn } from "./gitlab-relay-opt-in";

interface GitLabRelayChoice {
  /** Backend + org + repository selection the choice was made for. */
  scopeKey: string;
  access: GitLabBrokerAccess;
  /** `git_provider_id` the availability probe returned at opt-in time. */
  gitProviderId: number | null;
  /**
   * The relay was refused or no longer holds. Sending stops until the user
   * explicitly unchecks (direct) or re-checks (relay) — never a silent
   * downgrade to a direct launch.
   */
  blocked: boolean;
}

function choiceFromIntent(intent: GitLabRelayLaunchIntent): GitLabRelayChoice {
  return {
    scopeKey: intent.scopeKey,
    access: intent.access,
    gitProviderId: intent.gitProviderId,
    blocked: !!intent.rejected,
  };
}

// How long a create may run before the "Creating conversation…" toast appears.
const CREATING_TOAST_DELAY_MS = 600;
// Once shown, how long it stays up at least, so it never flashes.
const CREATING_TOAST_MIN_VISIBLE_MS = 700;

export function HomeChatLauncher() {
  const { t } = useTranslation("openhands");
  const { backend, orgId } = useActiveBackend();
  const { navigate, currentPath } = useNavigation();
  const ownerKey = JSON.stringify([backend.id, orgId, currentPath]);
  const currentOwner = useRef(ownerKey);
  currentOwner.current = ownerKey;
  const launchInFlight = useRef(false);
  const [pendingLaunchId, setPendingLaunchId] = useState<string | null>(null);
  const launch = useConversationLaunchStore((state) =>
    pendingLaunchId ? state.launches[pendingLaunchId] : null,
  );
  const activeLaunch =
    launch?.backendId === backend.id && launch.orgId === (orgId ?? null)
      ? launch
      : null;
  const isLocal = backend.kind === "local";

  const [isDialogOpen, setIsDialogOpen] = useState(false);
  const [isFolderBrowserOpen, setIsFolderBrowserOpen] = useState(false);
  const [pendingWorkspace, setPendingWorkspace] =
    useState<LocalWorkspace | null>(null);
  const { mutate: addWorkspaces } = useAddWorkspaces();
  const { mutate: addWorkspaceParents } = useAddWorkspaceParents();
  const {
    selection: repositorySelection,
    setSelection: setRepositorySelection,
    clearSelection: clearRepositorySelection,
  } = useRememberedRepositorySelection(backend.id, !isLocal);
  const { data: settings } = useSettings();
  const [lastUsedWorkspaceMode] = useState(readStoredLocalWorkspaceMode);
  const [pickedWorkspaceMode, setPickedWorkspaceMode] =
    useState<WorkspaceMode | null>(null);
  const [environmentChipDisplay, setEnvironmentChipDisplay] =
    useState<EnvironmentChipDisplay>(readStoredEnvironmentChipDisplay);
  const handleEnvironmentChipDisplayChange = (mode: EnvironmentChipDisplay) => {
    setEnvironmentChipDisplay(mode);
    writeStoredEnvironmentChipDisplay(mode);
  };
  // Picked here > Settings → Runtime default > last used in this browser.
  const workspaceMode =
    pickedWorkspaceMode ??
    getDefaultWorkspaceMode(
      isLocal ? settings?.conversation_settings?.default_runtime : null,
      lastUsedWorkspaceMode,
    );
  const isRecommendedAutomationsDismissed =
    useHomeRecommendedAutomationsDismissed();
  const [selectedPlugins, setSelectedPlugins] = useState<PluginSpec[]>([]);
  const [isPluginPickerOpen, setIsPluginPickerOpen] = useState(false);
  const [gitLabRelayChoice, setGitLabRelayChoice] =
    useState<GitLabRelayChoice | null>(null);
  const [launcherMode, setLauncherMode] = useState<HomeLauncherMode>("code");
  const displayedLauncherMode = launcherMode;
  const isAutomateMode = launcherMode === "automate";
  // A flavor has its own home: its own words, no Code or Automate choice, and
  // no automation suggestions. Cyber stays locked until a domain is verified.
  const flavorHome = getActiveFlavor()?.home;
  const flavorAttachment = flavorHome?.attachment;
  const [isFlavorFileRejected, setIsFlavorFileRejected] = useState(false);
  const [isDraggingFlavorFile, setIsDraggingFlavorFile] = useState(false);
  // Cyber's home is locked until the organization has a verified domain.
  const cyberHome = useCyberHome();
  const confirmCyberAuthorization = useConfirmCyberAuthorization();
  const [isAddingCyberDomain, setIsAddingCyberDomain] = useState(false);
  // The message that waits while the user confirms they may test the domain.
  const [cyberMessageToAuthorize, setCyberMessageToAuthorize] = useState<
    string | null
  >(null);
  const isFlavorLocked =
    cyberHome.isCyber && cyberHome.verifiedDomains.length === 0;
  const flavorPlaceholderKey = isFlavorLocked
    ? flavorHome?.lockedKey
    : flavorHome?.placeholderKey;
  const generalPlaceholder = isAutomateMode
    ? t(I18nKey.HOME$AUTOMATE_PROMPT_PLACEHOLDER)
    : t(I18nKey.SUGGESTIONS$WHAT_TO_BUILD);
  const handleLauncherModeChange = setLauncherMode;
  const isMountedRef = useRef(true);

  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
    };
  }, []);

  // The launcher reports a failed create itself (see handleSubmit), so the
  // global mutation error toast is turned off to keep it to one toast.
  const { mutateAsync: createConversation, isPending } = useCreateConversation({
    disableToast: true,
  });
  const isCreatingElsewhere = useIsCreatingConversation();
  const isCreating = isPending || isCreatingElsewhere;
  const { isConfigured: isLlmConfigured, isLoading: isLlmConfigLoading } =
    useLlmConfigured();
  // Block sending entirely when there's no usable LLM; the banner above the
  // launcher (rendered by the home route) explains it and offers setup.
  const llmBlocked = !isLlmConfigLoading && !isLlmConfigured;
  const {
    images,
    files,
    imagesMarkedUploadAsFile,
    clearAllFiles,
    restoreMessageToInputIfEmpty,
  } = useConversationStore();
  const { handleUpload } = useChatAttachmentUpload();
  // A flavor's home takes the one kind of file it asks for, and says so when
  // it is given another.
  const addFlavorFiles: typeof handleUpload = async (added, options) => {
    if (!flavorAttachment) return;
    const accepted = added.filter(flavorAttachment.accepts);
    setIsFlavorFileRejected(accepted.length < added.length);
    if (accepted.length > 0) await handleUpload(accepted, options);
  };
  const homeLlmProfile = useModelStore((s) => s.homeLlmProfile);
  const homeReasoningSelection = useModelStore((s) => s.homeReasoningSelection);
  const recentRepositories = useHomeStore((s) => s.recentRepositories);
  const addRecentRepository = useHomeStore((s) => s.addRecentRepository);
  const { data: llmProfiles } = useLlmProfiles();
  const { error: workspacesError } = useLocalWorkspaces({ enabled: isLocal });
  const { workspaces: recentWorkspaces } = useResolvedWorkspaces();
  const {
    isolated,
    dockerSelectable,
    serverInfoLoading,
    unsupportedMessage: runtimeWorkspaceMessage,
  } = useConversationWorkspace();
  const workspaceModes = getWorkspaceModeOptions(
    dockerSelectable,
    !isLocal || !!pendingWorkspace,
  );
  const workspaceModeChoices = getWorkspaceModeChoices({
    dockerSelectable,
    hasWorkspace: !!pendingWorkspace,
  });
  // A remembered mode the server no longer offers falls back, but only once
  // server_info has answered: a pending probe must not silently turn a Docker
  // choice into Local (a server that cannot run it rejects the start).
  const effectiveWorkspaceMode =
    serverInfoLoading || workspaceModes.includes(workspaceMode)
      ? workspaceMode
      : DEFAULT_WORKSPACE_MODE;
  const workspacesUnsupportedMessage =
    runtimeWorkspaceMessage ??
    (isLocal ? getWorkspacesUnsupportedMessage(workspacesError, t) : null);

  const setWorkspaceMode = (mode: WorkspaceMode) => {
    setPickedWorkspaceMode(mode);
    if (isLocal) writeStoredLocalWorkspaceMode(mode);
  };

  const handleSelectRecentRepository = (
    repository: (typeof recentRepositories)[number] | null,
  ) => {
    if (!repository) {
      clearRepositorySelection();
      return;
    }
    addRecentRepository(repository);
    setRepositorySelection({
      repository,
      branch: {
        name: repository.main_branch ?? "main",
        commit_sha: "",
        protected: false,
      },
      provider: repository.git_provider,
    });
    setPickedWorkspaceMode("local_repo");
  };

  // GitLab relay opt-in: cloud backend + a confirmed *private* GitLab repo.
  // Availability (eligible org + usable GitLab route) comes from the server.
  const relayRepository = !isLocal
    ? (repositorySelection?.repository ?? null)
    : null;
  const relayBranch = !isLocal ? (repositorySelection?.branch ?? null) : null;
  const isGitLabRelayCandidate =
    !!relayBranch &&
    relayRepository?.git_provider === "gitlab" &&
    relayRepository.is_public === false;
  const gitLabRelay = useGitLabRelayAvailability({
    enabled: isGitLabRelayCandidate,
  });
  // An explicit connection mismatch makes the offer unusable. Keep probe
  // availability out of the scope key so a stale opt-in still stops at submit.
  const selectedGitProviderId = relayRepository?.git_provider_id ?? null;
  const isGitLabRelayUsable =
    gitLabRelay.isAvailable &&
    (selectedGitProviderId === null ||
      gitLabRelay.gitProviderId === null ||
      selectedGitProviderId === gitLabRelay.gitProviderId);
  const gitLabRelayScopeKey =
    isGitLabRelayCandidate && relayRepository && relayBranch
      ? JSON.stringify([
          backend.id,
          orgId,
          repositorySelection?.provider ?? null,
          relayRepository.git_provider,
          relayRepository.id,
          relayRepository.full_name,
          relayBranch.name,
        ])
      : null;
  // Reset the opt-in whenever backend, org, or repository selection changes
  // (adjust-state-during-render, so a stale choice never renders or sends).
  const [gitLabRelaySeenScope, setGitLabRelaySeenScope] =
    useState(gitLabRelayScopeKey);
  if (gitLabRelaySeenScope !== gitLabRelayScopeKey) {
    setGitLabRelaySeenScope(gitLabRelayScopeKey);
    setGitLabRelayChoice(null);
  }
  // A failed launch's Edit hands its relay choice back (the launcher may
  // have unmounted meanwhile). It applies only to the same scope, and wins
  // over any older local choice; derived here so even a send before the
  // adopting effect below uses it.
  const gitLabRelayHandoff = useGitLabRelayHandoffStore((s) => s.intent);
  const handedOffGitLabRelayChoice =
    gitLabRelayHandoff &&
    gitLabRelayScopeKey &&
    gitLabRelayHandoff.scopeKey === gitLabRelayScopeKey
      ? choiceFromIntent(gitLabRelayHandoff)
      : null;
  const activeGitLabRelayChoice =
    handedOffGitLabRelayChoice ??
    (gitLabRelayChoice?.scopeKey === gitLabRelayScopeKey
      ? gitLabRelayChoice
      : null);
  useEffect(() => {
    if (
      !gitLabRelayHandoff ||
      !gitLabRelayScopeKey ||
      gitLabRelayHandoff.scopeKey !== gitLabRelayScopeKey
    ) {
      return;
    }
    setGitLabRelayChoice(choiceFromIntent(gitLabRelayHandoff));
    useGitLabRelayHandoffStore.getState().clear();
  }, [gitLabRelayHandoff, gitLabRelayScopeKey]);

  const updateGitLabRelayChoice = (next: GitLabRelayChoice | null) => {
    useGitLabRelayHandoffStore.getState().clear();
    setGitLabRelayChoice(next);
  };

  // The relay choice no longer holds: keep it (checked, flagged) so the next
  // send stops instead of going direct, re-probe, and say so.
  const invalidateGitLabRelaySelection = (choice: GitLabRelayChoice) => {
    updateGitLabRelayChoice({ ...choice, blocked: true });
    void gitLabRelay.refetch();
    displayErrorToast(t(I18nKey.HOME$GITLAB_RELAY_SELECTION_INVALID));
  };

  const handleSubmit = (
    message: string,
    options?: { cyberAuthorized?: boolean },
  ) => {
    const trimmed = message.trim();
    const hasAttachments = images.length > 0 || files.length > 0;
    if ((!trimmed && !hasAttachments) || isCreating || launchInFlight.current)
      return;

    // The composer cleared itself on submit. A guard below that stops the
    // send before anything is launched hands the typed prompt back (only into
    // an empty composer); attachments stay in the store untouched.
    const restoreDraft = () => {
      if (trimmed) restoreMessageToInputIfEmpty(message);
    };

    // Safety net: the input is disabled when there's no usable LLM, but never
    // create a conversation that can't run (it would fail with a cryptic
    // API-key error on the first turn).
    if (llmBlocked) {
      restoreDraft();
      return;
    }

    // A security test is for one verified domain, and the first test of a
    // domain waits for the user's confirmation that they may test it. The
    // server checks both again.
    const cyberDomain = cyberHome.isCyber ? cyberHome.selectedDomain : null;
    if (cyberHome.isCyber && !cyberDomain) {
      restoreDraft();
      return;
    }
    if (cyberDomain && !cyberDomain.authorized && !options?.cyberAuthorized) {
      setCyberMessageToAuthorize(message);
      return;
    }

    // Once the user chose the relay, the launch must go through it. If the
    // selection was refused or no longer holds (availability gone, route
    // changed), stop and say so instead of falling back to a direct launch.
    let gitlabBroker: GitLabBrokerSelection | undefined;
    const relayChoice = activeGitLabRelayChoice;
    if (relayChoice) {
      if (relayChoice.blocked) {
        restoreDraft();
        displayErrorToast(t(I18nKey.HOME$GITLAB_RELAY_SELECTION_INVALID));
        return;
      }
      if (gitLabRelay.isPending) {
        // The probe has not answered yet; neither send direct nor flag it.
        restoreDraft();
        return;
      }
      if (
        !relayRepository ||
        !isGitLabRelayUsable ||
        gitLabRelay.gitProviderId !== relayChoice.gitProviderId
      ) {
        restoreDraft();
        invalidateGitLabRelaySelection(relayChoice);
        return;
      }
      gitlabBroker = {
        project: relayRepository.full_name,
        access: relayChoice.access,
        gitProviderId: relayChoice.gitProviderId,
      };
    }
    const gitlabRelayIntent: GitLabRelayLaunchIntent | undefined =
      gitlabBroker && relayChoice
        ? {
            scopeKey: relayChoice.scopeKey,
            access: relayChoice.access,
            gitProviderId: relayChoice.gitProviderId,
          }
        : undefined;
    // The handed-off choice (if any) is consumed by this send; keep it as the
    // local choice so a refusal below can still flag it.
    if (handedOffGitLabRelayChoice) {
      setGitLabRelayChoice(handedOffGitLabRelayChoice);
    }
    useGitLabRelayHandoffStore.getState().clear();

    launchInFlight.current = true;
    const ownsLaunch = () =>
      isMountedRef.current && currentOwner.current === ownerKey;
    const clientLaunchId = !isLocal
      ? useConversationLaunchStore.getState().begin({
          backendId: backend.id,
          orgId: orgId ?? null,
          message,
          files: [...images, ...files],
          attachments: {
            content: message,
            images: [...images],
            files: [...files],
            imagesMarkedUploadAsFile: [...imagesMarkedUploadAsFile],
          },
          ...(gitlabRelayIntent ? { gitlabRelay: gitlabRelayIntent } : {}),
        })
      : null;
    if (clientLaunchId) {
      setPendingLaunchId(clientLaunchId);
      clearAllFiles();
    }

    const attachmentSnapshot = {
      images: [...images],
      files: [...files],
    };

    // Workspace/repo are optional — match the "Start from scratch" flow which
    // creates a conversation with no working dir and no repo. Build the
    // payload from whatever is selected.
    // When attachments are present the first user message is sent afterward
    // via sendMessageWithAttachments / flushPendingTaskAttachments. Passing
    // query here would create a duplicate text-only initial_message.
    const suppressRouterAtStart = hasPendingHomeModelPick(backend.id, orgId);
    let variables: Parameters<typeof createConversation>[0] = {
      query: hasAttachments ? undefined : trimmed || undefined,
      automationSetup: isAutomateMode,
      entryPoint: "home_chat_launcher",
      ...(suppressRouterAtStart ? { suppressRouterAtStart: true } : {}),
      ...(cyberDomain ? { cyberDomainId: cyberDomain.id } : {}),
    };
    // An isolated backend owns its workspace, so a host selection left over
    // from a non-isolated session must not be forwarded: the server rejects it
    // (`HOME$ISOLATED_WORKSPACE_NOTICE`) and the user sees an error toast for a
    // selection they may not have noticed. Creation proceeds isolated instead;
    // the launcher still offers an explicit "clear" affordance for the UI.
    if (isLocal && pendingWorkspace && !isolated) {
      variables = {
        ...variables,
        workingDir: pendingWorkspace.path,
        workspaceMode: effectiveWorkspaceMode,
      };
    } else if (isLocal && effectiveWorkspaceMode === "docker_container") {
      // No workspace: the container gets its own, so only the runtime is sent.
      variables = { ...variables, workspaceMode: effectiveWorkspaceMode };
    } else if (!isLocal && repositorySelection) {
      variables = {
        ...variables,
        repository: {
          name: repositorySelection.repository.full_name,
          gitProvider: repositorySelection.repository.git_provider,
          branch: repositorySelection.branch.name,
          ...(repositorySelection.repository.git_provider_id != null
            ? { gitProviderId: repositorySelection.repository.git_provider_id }
            : {}),
        },
      };
    }

    // Explicitly-attached plugins are additive on top of any ambient set and
    // are resolved from git at run time. Omitted entirely when none selected so
    // nothing attaches unless the user picked it.
    if (!isAutomateMode && selectedPlugins.length > 0) {
      variables = { ...variables, plugins: selectedPlugins };
    }

    // Opt-in only: no relay field reaches the payload unless chosen.
    if (gitlabBroker) {
      variables = { ...variables, gitlabBroker };
    }

    if (
      homeLlmProfile &&
      llmProfiles?.profiles.some((profile) => profile.name === homeLlmProfile)
    ) {
      variables = { ...variables, llmProfile: homeLlmProfile };
    }
    if (
      homeReasoningSelection?.effort &&
      llmProfiles?.profiles.some(
        (profile) => profile.name === homeReasoningSelection.profileName,
      ) &&
      (!homeLlmProfile || homeLlmProfile === homeReasoningSelection.profileName)
    ) {
      variables = {
        ...variables,
        selectedReasoningEffort: homeReasoningSelection.effort,
      };
    }

    const openAutomationSetupMode = (conversationId: string) => {
      if (!isAutomateMode) return;
      markAutomationSetupHandoff(conversationId);
    };

    // Most creates resolve quickly and navigate away, so an immediate loading
    // toast only flashes. Show it only once the request is noticeably slow,
    // and once shown keep it up long enough to read. The Toaster is global, so
    // it outlives the navigation without delaying it. A failure removes it at
    // once because the error toast takes its place.
    let toastId: string | undefined;
    let toastShownAt = 0;
    const toastTimer = isLocal
      ? setTimeout(() => {
          toastShownAt = Date.now();
          toastId = toast.loading(
            t(I18nKey.HOME$CREATING_CONVERSATION),
            TOAST_OPTIONS,
          );
        }, CREATING_TOAST_DELAY_MS)
      : undefined;
    const dismissCreatingToast = ({ immediately = false } = {}) => {
      clearTimeout(toastTimer);
      if (!toastId) return;
      const id = toastId;
      const remaining =
        CREATING_TOAST_MIN_VISIBLE_MS - (Date.now() - toastShownAt);
      if (immediately || remaining <= 0) toast.dismiss(id);
      else setTimeout(() => toast.dismiss(id), remaining);
    };

    if (clientLaunchId) navigate(`/conversations/${clientLaunchId}`);

    void (async () => {
      let isCreated = false;
      let createdTarget: string | null = null;
      try {
        const data = await createConversation(variables);
        isCreated = true;
        if (suppressRouterAtStart) {
          clearPendingHomeModelPick(backend.id, orgId);
        }
        useModelStore.getState().setHomeReasoningSelection(null);
        dismissCreatingToast();
        try {
          if (sessionStorage.getItem(HOME_PROMPT_DRAFT_KEY) === message)
            sessionStorage.removeItem(HOME_PROMPT_DRAFT_KEY);
        } catch {
          // sessionStorage not available
        }
        const targetConversationId = data.conversation_id;
        createdTarget = targetConversationId;
        const isTaskConversation = targetConversationId.startsWith("task-");

        if (hasAttachments) {
          // Cloud sandboxes provision asynchronously; uploads and the first
          // message must target the runtime URL, not the bundled local server.
          const shouldDeferAttachments = !isLocal || isTaskConversation;

          if (shouldDeferAttachments) {
            const taskId =
              data.task_id ??
              (isTaskConversation
                ? targetConversationId.slice("task-".length)
                : null);

            if (!taskId) {
              throw new Error(
                t(I18nKey.CONVERSATION$ERROR_STARTING_CONVERSATION),
              );
            }

            setPendingTaskAttachments(taskId, {
              backendId: backend.id,
              orgId: orgId ?? null,
              content: trimmed,
              images: attachmentSnapshot.images,
              files: attachmentSnapshot.files,
              imagesMarkedUploadAsFile: [...imagesMarkedUploadAsFile],
            });
            if (ownsLaunch()) clearAllFiles();
            await enqueueHomeTaskPendingMessage({
              conversationId: targetConversationId,
              text: trimmed,
              images: attachmentSnapshot.images,
              imagesMarkedUploadAsFile,
            });
            if (clientLaunchId) {
              openAutomationSetupMode(targetConversationId);
              useConversationLaunchStore
                .getState()
                .update(clientLaunchId, { targetId: targetConversationId });
              return;
            }
            if (!ownsLaunch()) return;
            openAutomationSetupMode(targetConversationId);
            navigate(`/conversations/${targetConversationId}`);
            return;
          } else {
            try {
              await sendMessageWithAttachments({
                conversationId: targetConversationId,
                content: trimmed,
                images: attachmentSnapshot.images,
                files: attachmentSnapshot.files,
                imagesMarkedUploadAsFile,
                t,
              });
              if (ownsLaunch()) clearAllFiles();
            } catch (error) {
              displayErrorToast(error instanceof Error ? error.message : null);
              return;
            }
          }
        }

        if (isTaskConversation && trimmed) {
          await enqueueHomeTaskPendingMessage({
            conversationId: targetConversationId,
            text: trimmed,
            images: [],
            imagesMarkedUploadAsFile: [],
          });
        }

        if (clientLaunchId) {
          openAutomationSetupMode(targetConversationId);
          useConversationLaunchStore
            .getState()
            .update(clientLaunchId, { targetId: targetConversationId });
          return;
        }
        if (!ownsLaunch()) return;
        openAutomationSetupMode(targetConversationId);
        navigate(`/conversations/${targetConversationId}`);
      } catch (error) {
        dismissCreatingToast({ immediately: true });
        // Enterprise refused the relay itself (a coded `gitlab_relay_*`
        // error, whatever the status, 503 included). Flag the choice so the
        // retry — here or after Edit hands it back — stops instead of going
        // direct. Any other failure (an ordinary 401/422/5xx) keeps the relay
        // choice as is for the retry. The server's own message is shown
        // unchanged below; the failed-launch view owns it, so no extra toast
        // from a launcher that has unmounted.
        if (
          gitlabRelayIntent &&
          !isCreated &&
          getGitLabRelayRefusalCode(error) !== null
        ) {
          if (clientLaunchId) {
            useConversationLaunchStore.getState().update(clientLaunchId, {
              gitlabRelay: { ...gitlabRelayIntent, rejected: true },
            });
          }
          if (isMountedRef.current) {
            setGitLabRelayChoice((prev) =>
              prev?.scopeKey === gitlabRelayIntent.scopeKey
                ? { ...prev, blocked: true }
                : prev,
            );
            void gitLabRelay.refetch();
          }
        }
        // Prefer the server's own message; without one, keep the launcher's
        // existing wording (the error's message).
        const fallback = error instanceof Error ? error.message : "";
        const cyberRefusal = getCyberRunRefusal(error);
        const errorMessage = cyberRefusal
          ? cyberRunRefusalText(t, cyberRefusal)
          : getApiErrorMessage(error, fallback) ||
            t(I18nKey.CONVERSATION$ERROR_STARTING_CONVERSATION);
        if (cyberRefusal && clientLaunchId) {
          useConversationLaunchStore
            .getState()
            .update(clientLaunchId, { cyberRefusal });
        }
        if (isCreated && clientLaunchId && createdTarget) {
          useConversationLaunchStore
            .getState()
            .update(clientLaunchId, { targetId: createdTarget });
          if (ownsLaunch()) displayErrorToast(errorMessage);
          return;
        }
        if (clientLaunchId)
          useConversationLaunchStore
            .getState()
            .update(clientLaunchId, { error: errorMessage });
        if (!ownsLaunch()) return;
        if (!isLocal) return;
        displayErrorToast(errorMessage);
        // The composer cleared itself on submit; hand the prompt back so the
        // user can retry without retyping it. Only when the create itself
        // failed and this composer is still on screen: the request is consumed
        // by whichever composer is mounted, so otherwise the prompt would
        // replay into a conversation.
        if (!isCreated && isMountedRef.current) {
          restoreMessageToInputIfEmpty(message);
        }
      } finally {
        launchInFlight.current = false;
      }
    })();
  };

  // Without this wrapper a `/model NAME` typed here would become the first
  // user message of the new conversation. The interceptor activates the
  // profile globally (null conversationId path) so the next conversation
  // launches with it.
  const handleModelGuardedSubmit = useModelInterceptor(null, handleSubmit);
  // A handled `/model` command starts no conversation, so the draft cleanup
  // after a successful launch never runs: clear the stored Home draft here,
  // or the command comes back after a reload or a return to Home.
  const handleSubmitWithModelGuard = (message: string) => {
    if (isModelCommand(message)) {
      try {
        sessionStorage.removeItem(HOME_PROMPT_DRAFT_KEY);
      } catch {
        // sessionStorage not available
      }
    }
    handleModelGuardedSubmit(message);
  };

  return (
    <div
      data-testid="home-chat-launcher"
      className={cn(
        "flex w-full flex-col items-center",
        activeLaunch && "h-full min-h-0 py-4",
        // A flavor's home has more under the message box, so it starts higher.
        !activeLaunch &&
          (flavorHome
            ? "flavor-home-top-space pb-10"
            : "home-launcher-top-space pb-10"),
      )}
      {...(flavorAttachment && !activeLaunch
        ? {
            onDragOver: (event: DragEvent<HTMLDivElement>) => {
              if (!event.dataTransfer.types.includes("Files")) return;
              event.preventDefault();
              setIsDraggingFlavorFile(true);
            },
            onDragLeave: (event: DragEvent<HTMLDivElement>) => {
              if (event.currentTarget.contains(event.relatedTarget as Node))
                return;
              setIsDraggingFlavorFile(false);
            },
            onDrop: (event: DragEvent<HTMLDivElement>) => {
              event.preventDefault();
              setIsDraggingFlavorFile(false);
              addFlavorFiles(Array.from(event.dataTransfer.files));
            },
          }
        : {})}
    >
      <div
        className={cn(
          "flex w-full max-w-200 flex-col gap-4 md:px-4",
          activeLaunch && "min-h-0 flex-1",
        )}
      >
        {activeLaunch && (
          <div className="custom-scrollbar-always flex min-h-0 flex-1 flex-col overflow-y-auto px-4">
            <div
              data-testid="startup-user-message"
              className="mt-6 w-fit max-w-full self-end whitespace-pre-wrap break-words rounded-xl bg-tertiary px-4 py-2.5 text-sm leading-6"
            >
              {activeLaunch.message}
              {activeLaunch.files.length > 0 && (
                <ul>
                  {activeLaunch.files.map((file, index) => (
                    <li key={`${index}-${file.name}`}>{file.name}</li>
                  ))}
                </ul>
              )}
            </div>
            <ConversationStartupProgress
              key={activeLaunch.id}
              error={activeLaunch.error}
              onEdit={() => {
                useConversationLaunchStore.getState().remove(activeLaunch.id);
                setPendingLaunchId(null);
                if (activeLaunch.gitlabRelay) {
                  useGitLabRelayHandoffStore
                    .getState()
                    .handOff(activeLaunch.gitlabRelay);
                }
                restoreMessageToInputIfEmpty(activeLaunch.message);
                if (activeLaunch.attachments) {
                  const composer = useConversationStore.getState();
                  composer.addImages(activeLaunch.attachments.images);
                  composer.addFiles(activeLaunch.attachments.files);
                  for (const name of activeLaunch.attachments
                    .imagesMarkedUploadAsFile) {
                    if (!composer.imagesMarkedUploadAsFile.includes(name))
                      composer.toggleImageUploadAsFile(name);
                  }
                }
              }}
            />
          </div>
        )}
        {activeLaunch?.cyberRefusal ? (
          <CyberRunRefusedNextStep
            onFinishVerifying={() => {
              useConversationLaunchStore.getState().remove(activeLaunch.id);
              navigate("/domains");
            }}
          />
        ) : null}
        <div
          className={cn("flex w-full justify-center", activeLaunch && "hidden")}
        >
          <HomeHeaderTitle
            {...(cyberHome.isCyber && !isFlavorLocked
              ? {
                  titleKey: I18nKey.FLAVOR$CYBER_READY_TITLE,
                  subtitleKey: I18nKey.FLAVOR$CYBER_READY_SUBTITLE,
                }
              : {})}
          />
        </div>
        {isFlavorLocked && !activeLaunch ? (
          <CyberHomeSteps onAddDomain={() => setIsAddingCyberDomain(true)} />
        ) : null}

        {flavorHome ? null : (
          <div
            className={cn(
              "flex w-full justify-center",
              activeLaunch && "hidden",
            )}
          >
            <HomeLauncherModeToggle
              mode={displayedLauncherMode}
              onChange={handleLauncherModeChange}
            />
          </div>
        )}

        {flavorAttachment && isFlavorFileRejected && !activeLaunch ? (
          <FlavorHomeFileRejected attachment={flavorAttachment} />
        ) : null}
        {flavorAttachment && isDraggingFlavorFile ? (
          <FlavorHomeDropZone attachment={flavorAttachment} />
        ) : null}
        <div className={cn("w-full", isDraggingFlavorFile && "hidden")}>
          <CustomChatInput
            onSubmit={handleSubmitWithModelGuard}
            onFilesPaste={flavorAttachment ? addFlavorFiles : handleUpload}
            actions={
              flavorAttachment ? (
                <FlavorHomeAttachButton
                  attachment={flavorAttachment}
                  disabled={isCreating || llmBlocked || !!activeLaunch}
                  onFiles={addFlavorFiles}
                />
              ) : cyberHome.isCyber ? (
                <CyberComposerActions
                  domains={cyberHome.verifiedDomains}
                  selectedId={cyberHome.selectedDomain?.id ?? null}
                  onSelect={cyberHome.selectDomain}
                  disabled={isCreating || !!activeLaunch}
                />
              ) : undefined
            }
            disabled={
              isCreating || llmBlocked || !!activeLaunch || isFlavorLocked
            }
            // Same gates as the former Plugins chip, so Plugins stays
            // reachable while a missing model config blocks sending.
            plusMenuActions={
              isAutomateMode || isCreating || activeLaunch
                ? []
                : [
                    {
                      testId: "open-plugin-picker-menu-item",
                      icon: <Puzzle className="size-4" aria-hidden />,
                      label: t(I18nKey.PLUGINS$PICKER_TRIGGER),
                      onClick: () => setIsPluginPickerOpen(true),
                    },
                  ]
            }
            showModelSelector={!flavorHome}
            placeholder={
              flavorPlaceholderKey
                ? t(flavorPlaceholderKey)
                : generalPlaceholder
            }
          />
        </div>
        {isFlavorLocked && !activeLaunch ? (
          <p className="text-center text-xs text-muted">
            {t(I18nKey.FLAVOR$CYBER_HOME_FOOTER)}
          </p>
        ) : null}

        {!activeLaunch && isolated && (
          <p role="status" className="text-xs text-text-secondary">
            {pendingWorkspace
              ? runtimeWorkspaceMessage
              : t(I18nKey.HOME$ISOLATED_WORKSPACE_NEW)}
            {pendingWorkspace && (
              <button
                type="button"
                className="ml-2 underline"
                onClick={() => setPendingWorkspace(null)}
              >
                {t(I18nKey.HOME$CLEAR_HOST_WORKSPACE)}
              </button>
            )}
          </p>
        )}
        <div
          data-testid="home-composer-actions"
          aria-disabled={isAutomateMode}
          className={cn(
            "-mt-2 flex flex-wrap items-center justify-start gap-1.5",
            (activeLaunch || flavorHome) && "hidden",
            isAutomateMode && "pointer-events-none opacity-40",
          )}
        >
          <WorkspaceSelectorChip
            kind={isLocal ? "local" : "cloud"}
            selectedWorkspace={pendingWorkspace}
            selectedRepository={repositorySelection?.repository ?? null}
            recentWorkspaces={recentWorkspaces}
            recentRepositories={recentRepositories}
            onSelectWorkspace={setPendingWorkspace}
            onSelectRepository={handleSelectRecentRepository}
            onBrowseModal={() => setIsDialogOpen(true)}
            onNewFolderModal={() => setIsFolderBrowserOpen(true)}
            disabled={
              isCreating ||
              isAutomateMode ||
              Boolean(workspacesUnsupportedMessage)
            }
            disabledTooltip={workspacesUnsupportedMessage}
          />
          {!isLocal && repositorySelection?.branch ? (
            <GitControlBarBranchButton
              selectedBranch={repositorySelection.branch.name}
              selectedRepository={repositorySelection.repository.full_name}
              gitProvider={repositorySelection.provider}
            />
          ) : null}
          {isLocal ? (
            <WorkspaceModeSelector
              value={effectiveWorkspaceMode}
              options={workspaceModes}
              choices={workspaceModeChoices}
              backendKind={backend.kind}
              onChange={setWorkspaceMode}
              displayMode={environmentChipDisplay}
              onDisplayModeChange={handleEnvironmentChipDisplayChange}
              disabled={isCreating || isAutomateMode}
            />
          ) : null}
          {/* Plugins are added from the composer's + menu; this chip only
              shows (and reopens) a non-empty selection. */}
          {selectedPlugins.length > 0 ? (
            <PluginPickerTrigger
              count={selectedPlugins.length}
              onClick={() => setIsPluginPickerOpen(true)}
              disabled={isCreating || isAutomateMode}
            />
          ) : null}
        </div>

        {/* Also shown for a refused/stale choice when the relay is no longer
            offered, so unchecking stays the explicit way to launch direct. */}
        {!activeLaunch &&
          gitLabRelayScopeKey &&
          (isGitLabRelayUsable || !!activeGitLabRelayChoice) && (
            <GitLabRelayOptIn
              useRelay={!!activeGitLabRelayChoice}
              allowPush={activeGitLabRelayChoice?.access === "read_write"}
              invalid={!!activeGitLabRelayChoice?.blocked}
              disabled={isCreating || isAutomateMode}
              onUseRelayChange={(checked) =>
                updateGitLabRelayChoice(
                  checked
                    ? {
                        scopeKey: gitLabRelayScopeKey,
                        access: "read",
                        gitProviderId: gitLabRelay.gitProviderId,
                        blocked: false,
                      }
                    : null,
                )
              }
              onAllowPushChange={(checked) =>
                updateGitLabRelayChoice(
                  activeGitLabRelayChoice
                    ? {
                        ...activeGitLabRelayChoice,
                        access: checked ? "read_write" : "read",
                      }
                    : null,
                )
              }
            />
          )}

        {flavorHome ? (
          <div
            className={cn(
              "mt-2 flex w-full flex-col gap-8",
              activeLaunch && "hidden",
            )}
          >
            {flavorHome.starters && !isFlavorLocked ? (
              <FlavorHomeStarters
                starters={flavorHome.starters}
                values={
                  cyberHome.selectedDomain
                    ? { domain: cyberHome.selectedDomain.hostname }
                    : undefined
                }
                disabled={isCreating}
              />
            ) : null}
            {isFlavorLocked ? null : <FlavorRecommendedConnectors />}
          </div>
        ) : (
          <div
            className={cn(
              "mt-8 flex w-full flex-col gap-8",
              activeLaunch && "hidden",
            )}
          >
            {/* @spec HL-002 — Only Home's rail is dismissible; dismissal unmounts it, inset included */}
            {!isRecommendedAutomationsDismissed && (
              <RecommendedAutomationsLauncher
                variant="rail"
                dismissible
                onDismiss={() => writeHomeRecommendedAutomationsDismissed(true)}
              />
            )}
            <PinnedAutomationsDashboard />
            <RunningAutomationsList />
          </div>
        )}
      </div>

      {isLocal ? (
        <>
          <OpenWorkspaceDialog
            isOpen={isDialogOpen}
            onClose={() => setIsDialogOpen(false)}
            onConfirm={setPendingWorkspace}
          />
          <FolderBrowserModal
            isOpen={isFolderBrowserOpen}
            onClose={() => setIsFolderBrowserOpen(false)}
            onAdd={(items) => {
              const lastAdded = items[items.length - 1];
              addWorkspaces(items, {
                onSuccess: () => {
                  if (lastAdded) setPendingWorkspace(lastAdded);
                },
              });
            }}
            onAddParent={(items) => addWorkspaceParents(items)}
          />
        </>
      ) : (
        <OpenRepositoryDialog
          isOpen={isDialogOpen}
          onClose={() => setIsDialogOpen(false)}
          onConfirm={({ repository, branch, provider }) => {
            // Any repository (re)selection starts with the relay off.
            updateGitLabRelayChoice(null);
            setRepositorySelection({
              repository,
              branch,
              provider: provider ?? repository.git_provider,
            });
            setPickedWorkspaceMode("local_repo");
          }}
        />
      )}

      {isPluginPickerOpen && (
        <PluginPickerModal
          selected={selectedPlugins}
          onChange={setSelectedPlugins}
          onClose={() => setIsPluginPickerOpen(false)}
        />
      )}

      {isAddingCyberDomain ? (
        <DomainVerifyModal
          onClose={() => setIsAddingCyberDomain(false)}
          onStartTest={(domain) => {
            cyberHome.selectDomain(domain.id);
            setIsAddingCyberDomain(false);
          }}
        />
      ) : null}
      {cyberMessageToAuthorize !== null && cyberHome.selectedDomain ? (
        <AuthorizeTestModal
          domain={cyberHome.selectedDomain}
          isConfirming={confirmCyberAuthorization.isPending}
          hasFailed={confirmCyberAuthorization.isError}
          onCancel={() => {
            restoreMessageToInputIfEmpty(cyberMessageToAuthorize);
            setCyberMessageToAuthorize(null);
            confirmCyberAuthorization.reset();
          }}
          onConfirm={() => {
            const domain = cyberHome.selectedDomain;
            if (!domain || !cyberHome.authorizationTextVersion) return;
            confirmCyberAuthorization.mutate(
              {
                domainId: domain.id,
                textVersion: cyberHome.authorizationTextVersion,
              },
              {
                onSuccess: () => {
                  const message = cyberMessageToAuthorize;
                  setCyberMessageToAuthorize(null);
                  handleSubmit(message, { cyberAuthorized: true });
                },
              },
            );
          }}
        />
      ) : null}
    </div>
  );
}
