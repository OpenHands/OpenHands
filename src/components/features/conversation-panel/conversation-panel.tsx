import { formatTimeDelta } from "#/utils/format-time-delta";
import { usePrefetchUserConversation } from "#/hooks/query/use-user-conversation";
import { useConversationDisplayTitleState } from "#/hooks/use-conversation-display-title";
import { usePendingTaskAttachmentsStore } from "#/stores/pending-task-attachments-store";
import { useConversationLaunchStore } from "#/stores/conversation-launch-store";
import { useSearchJumpStore } from "#/stores/search-jump-store";
import { useConversationContentSearch } from "#/hooks/use-conversation-content-search";
import { ConversationContentSearchBox } from "./conversation-content-search-box";
import { ConversationContentSearchResults } from "./conversation-content-search-results";
import React from "react";
import { Link2, Lock } from "lucide-react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import { useNavigation } from "#/context/navigation-context";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useAutomationPermissions } from "#/hooks/use-automation-permissions";
import { useSharedConversationDiscovery } from "#/hooks/query/use-shared-conversation-discovery";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { usePaginatedConversations } from "#/hooks/query/use-paginated-conversations";
import { useAgentProfiles } from "#/hooks/query/use-agent-profiles";
import { useResolvedWorkspaces } from "#/hooks/query/use-resolved-workspaces";
import { useStartTasks } from "#/hooks/query/use-start-tasks";
import { useDeleteConversation } from "#/hooks/mutation/use-delete-conversation";
import { useUnifiedPauseConversation } from "#/hooks/mutation/use-unified-stop-conversation";
import { ConfirmArchiveModal } from "./confirm-archive-modal";
import { ConfirmDeleteModal } from "./confirm-delete-modal";
import { ConfirmStopModal } from "./confirm-stop-modal";
import { NavigationLink } from "#/components/shared/navigation-link";
import { ExitConversationModal } from "./exit-conversation-modal";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import {
  SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH,
  useBreakpoint,
} from "#/hooks/use-breakpoint";
import { Provider } from "#/types/settings";
import type { LocalWorkspace } from "#/types/workspace";
import { useUpdateConversation } from "#/hooks/mutation/use-update-conversation";
import { useUpdateConversationTags } from "#/hooks/mutation/use-update-conversation-tags";
import { EditConversationTagsModal } from "./edit-conversation-tags-modal";
import {
  displayErrorToast,
  displaySuccessToast,
} from "#/utils/custom-toast-handlers";
import { isExecutionActive } from "#/utils/status";
import { useCreateConversation } from "#/hooks/mutation/use-create-conversation";
import { useIsCreatingConversation } from "#/hooks/use-is-creating-conversation";
import { ConversationCard } from "./conversation-card/conversation-card";
import { ExecutionStatus } from "#/types/agent-server/core/base/common";
import { ConversationPanelRow } from "./conversation-panel-row";
import { StartTaskCard } from "./start-task-card/start-task-card";
import { ConversationCardSkeleton } from "./conversation-card/conversation-card-skeleton";
import { CompactConversationRow } from "./compact-conversation-row";
import { BrokenConversationRow } from "./broken-conversation-row";
import { useConversationPanelPreferencesStore } from "#/stores/conversation-panel-preferences-store";
import { cn } from "#/utils/utils";
import { ConversationLayoutsMenu } from "./conversation-layouts-menu";
import { ConversationActiveTagFilters } from "./conversation-active-tag-filters";
import { ConversationPanelNewThreadPicker } from "./conversation-panel-new-thread-picker";
import { ConversationGroupFolderList } from "./conversation-group-folder-list";
import { ConversationPanelPinnedSection } from "./conversation-panel-pinned-section";
import { SharedConversationList } from "./shared-conversation-list";
import { SegmentedToggle } from "#/components/features/files-tab/segmented-toggle";
import { ConversationSubConversationGroup } from "./conversation-sub-conversation-group";
import {
  applyAutomationConversationFilter,
  applyGroupFolderOrder,
  applyTagConversationFilter,
  collectAutomationNameFacets,
  collectTagFacets,
  formatTagFacetLabel,
  DEFAULT_OLDER_CONVERSATION_CUTOFF,
  filterOutPinnedConversations,
  getGroupDiscoveryConversationIds,
  groupConversations,
  groupConversationsByTag,
  isOlderConversationCutoff,
  MAX_PAGES_PER_LOAD_MORE_CLICK,
  nestSubConversations,
  OLDER_CONVERSATION_CUTOFF_MS,
  partitionByCutoff,
  resolvePinnedConversations,
  sortConversationsByField,
  type ConversationGroupLaunch,
  type NestedConversationRow,
} from "./conversation-panel-list-helpers";
import { useArchivedConversationsStore } from "#/stores/archived-conversations-store";
import { usePinnedConversationsStore } from "#/stores/pinned-conversations-store";
import { useUpdateConversationTagFlags } from "#/hooks/mutation/use-update-conversation-tag-flags";
import {
  ARCHIVED_CONVERSATION_TAG_KEY,
  hasConversationTagFlag,
  PINNED_CONVERSATION_TAG_KEY,
} from "#/utils/conversation-tag-flags";
import { uniqueById } from "#/utils/unique-by-id";
import AgentServerConversationService from "#/api/conversation-service/agent-server-conversation-service.api";
import { isEffectivelyArchivedConversation } from "#/utils/conversation-archive-status";
import type { SandboxStatus } from "#/api/conversation-service/agent-server-conversation-service.types";

interface ConversationPanelProps {
  onClose?: () => void;
  /**
   * Render a minimal icon-only variant of each conversation row (used by the
   * collapsed sidebar). Each row is a single status dot with a hover preview
   * containing the full card content.
   */
  compact?: boolean;
}

const noop = () => {};

const EMPTY_PINNED_CONVERSATION_IDS: readonly string[] = [];

export function ConversationPanel({
  onClose,
  compact = false,
}: ConversationPanelProps) {
  const { t } = useTranslation("openhands");
  const { conversationId: currentConversationId, navigate } = useNavigation();
  const { backend: activeBackend, orgId } = useActiveBackend();
  const { userId } = useAutomationPermissions();
  const isSharedConversationDiscoveryEnabled = useSharedConversationDiscovery();
  // Members share conversations with a cloud team workspace only: a personal
  // one's org id is the user id, and it has no other members to list for.
  // An Org Admin can also hide the list from the org's members.
  const canShowSharedList =
    !compact &&
    activeBackend.kind === "cloud" &&
    !!orgId &&
    !!userId &&
    orgId !== userId &&
    isSharedConversationDiscoveryEnabled;
  const [listScope, setListScope] = React.useState<"private" | "shared">(
    "private",
  );
  const showSharedList = canShowSharedList && listScope === "shared";
  const backendScopedPath = useBackendScopedPath();
  const prefetchConversation = usePrefetchUserConversation();
  const contentSearch = useConversationContentSearch();
  // The hook probes /search/enabled: the box renders only when the local
  // backend actually runs the search service, so deployments with the
  // feature off see nothing (no box, no error line).
  const isContentSearchAvailable = contentSearch.isAvailable && !compact;
  // Click-outside is only relevant in the legacy drawer mode where an
  // onClose handler is provided. When the panel is rendered inline (e.g.
  // as the always-visible conversation list pane), clicking outside should
  // not dismiss the list, so we pass a no-op callback in that case.
  const ref = useClickOutsideElement<HTMLDivElement>(onClose ?? noop);

  const [confirmDeleteModalVisible, setConfirmDeleteModalVisible] =
    React.useState(false);
  const [confirmArchiveModalVisible, setConfirmArchiveModalVisible] =
    React.useState(false);
  const [editTagsModalVisible, setEditTagsModalVisible] = React.useState(false);
  const [confirmStopModalVisible, setConfirmStopModalVisible] =
    React.useState(false);
  const [
    confirmExitConversationModalVisible,
    setConfirmExitConversationModalVisible,
  ] = React.useState(false);
  const [confirmDeleteAllVisible, setConfirmDeleteAllVisible] =
    React.useState(false);
  const [deleteAllPreparation, setDeleteAllPreparation] = React.useState<
    "loading" | "ready" | "error"
  >("loading");
  const [isDeletingAll, setIsDeletingAll] = React.useState(false);
  const deleteAllRequest = React.useRef(0);

  // A confirmation belongs to the backend/org whose pages were enumerated.
  // External selection changes (including embedded hosts) cancel it rather
  // than carrying a destructive action into the newly selected scope.
  React.useEffect(() => {
    deleteAllRequest.current += 1;
    setConfirmDeleteAllVisible(false);
  }, [activeBackend.id, orgId]);
  const showOlderConversations = useConversationPanelPreferencesStore(
    (state) => state.showOlderConversations,
  );
  const olderConversationCutoff = useConversationPanelPreferencesStore(
    (state) => state.olderConversationCutoff,
  );
  const showArchivedConversations = useConversationPanelPreferencesStore(
    (state) => state.showArchivedConversations,
  );
  const showRepoBranchMetadata = useConversationPanelPreferencesStore(
    (state) => state.showRepoBranchMetadata,
  );
  const showLlmProfiles = useConversationPanelPreferencesStore(
    (state) => state.showLlmProfiles,
  );
  const showTagsMetadata = useConversationPanelPreferencesStore(
    (state) => state.showTagsMetadata,
  );
  const showHoverMetadata = useConversationPanelPreferencesStore(
    (state) => state.showHoverMetadata,
  );
  // Below the rail breakpoint the list only renders in the mobile drawer,
  // which spans nearly the whole viewport, so a preview beside a card has no
  // room and would run off screen. Open it below the card instead, where the
  // overlay positioning keeps it inside the viewport.
  const isInMobileDrawer = useBreakpoint(SIDEBAR_RAIL_COLLAPSE_MAX_WIDTH);
  const organizeMode = useConversationPanelPreferencesStore(
    (state) => state.organizeMode,
  );
  const groupBy = useConversationPanelPreferencesStore(
    (state) => state.groupBy,
  );
  const conversationSort = useConversationPanelPreferencesStore(
    (state) => state.conversationSort,
  );
  const threadScope = useConversationPanelPreferencesStore(
    (state) => state.threadScope,
  );
  const automationFilterMode = useConversationPanelPreferencesStore(
    (state) => state.automationFilterMode,
  );
  const selectedAutomationNames = useConversationPanelPreferencesStore(
    (state) => state.selectedAutomationNames,
  );
  const selectedTagFacets = useConversationPanelPreferencesStore(
    (state) => state.selectedTagFacets,
  );
  const toggleTagFacet = useConversationPanelPreferencesStore(
    (state) => state.toggleTagFacet,
  );
  const toggleAutomationName = useConversationPanelPreferencesStore(
    (state) => state.toggleAutomationName,
  );
  const clearFilterSelections = useConversationPanelPreferencesStore(
    (state) => state.clearFilterSelections,
  );
  const groupFolderOrder = useConversationPanelPreferencesStore(
    (state) => state.groupFolderOrder,
  );
  const setGroupFolderOrder = useConversationPanelPreferencesStore(
    (state) => state.setGroupFolderOrder,
  );
  const [filterMenuOpen, setFilterMenuOpen] = React.useState(false);
  const [isListScrolled, setIsListScrolled] = React.useState(false);
  const filterMenuRef = useClickOutsideElement<HTMLDivElement>(() => {
    setFilterMenuOpen(false);
  });
  const [collapsedGroupIds, setCollapsedGroupIds] = React.useState<
    ReadonlySet<string>
  >(() => new Set());
  const [expandedGroupPreviewIds, setExpandedGroupPreviewIds] = React.useState<
    ReadonlySet<string>
  >(() => new Set());
  // Parent IDs whose linked child conversations are expanded. Kept local to
  // the panel (like `collapsedGroupIds`) so a manual collapse is not persisted
  // across sessions.
  const [
    expandedSubConversationParentIds,
    setExpandedSubConversationParentIds,
  ] = React.useState<ReadonlySet<string>>(() => new Set());
  const [expandedPinnedPreview, setExpandedPinnedPreview] =
    React.useState(false);

  // Pin/archive state is server-side now: it rides the conversation tags
  // (`pinned` / `archived`; see `conversation-tag-flags.ts`), so the derived
  // ID sets below are computed from the loaded conversations further down,
  // once `allLoadedConversations` exists. The localStorage stores are kept
  // only as the migration source for entries written before tags existed;
  // the migration effect below replays them into tags and drains them.
  const legacyPinnedIds = usePinnedConversationsStore(
    (state) =>
      state.pinsByBackendId[activeBackend.id] ?? EMPTY_PINNED_CONVERSATION_IDS,
  );
  const unpinConversation = usePinnedConversationsStore(
    (state) => state.unpinConversation,
  );
  const pruneMissingPinnedConversations = usePinnedConversationsStore(
    (state) => state.pruneMissingConversations,
  );
  const legacyArchivedIds = useArchivedConversationsStore(
    (state) =>
      state.archivesByBackendId[activeBackend.id] ??
      EMPTY_PINNED_CONVERSATION_IDS,
  );
  const removeArchivedConversation = useArchivedConversationsStore(
    (state) => state.removeArchivedConversation,
  );
  const {
    mutate: updateConversationTagFlags,
    mutateAsync: migrateConversationTagFlags,
  } = useUpdateConversationTagFlags();

  // The one predicate every archived presentation reads: a row is effectively
  // archived when the user archived it, or when its runtime is missing and
  // non-resumable. List visibility, the "Archived" chip, the dimmed title, and
  // the status dot all derive from this so they cannot disagree.
  // (`sandbox_status: "ERROR"` is intentionally not archived.) Menu availability
  // is a separate concern and does not read this predicate alone.
  const isRowArchived = React.useCallback(
    (conversation: {
      id: string;
      sandbox_status?: SandboxStatus | null;
      tags?: Record<string, string> | null;
    }) =>
      isEffectivelyArchivedConversation(
        conversation.sandbox_status,
        hasConversationTagFlag(
          conversation.tags,
          ARCHIVED_CONVERSATION_TAG_KEY,
        ),
      ),
    [],
  );

  const toggleGroupCollapsed = React.useCallback((groupId: string) => {
    setCollapsedGroupIds((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  }, []);

  const toggleGroupPreviewExpanded = React.useCallback((groupId: string) => {
    setExpandedGroupPreviewIds((prev) => {
      const next = new Set(prev);
      if (next.has(groupId)) {
        next.delete(groupId);
      } else {
        next.add(groupId);
      }
      return next;
    });
  }, []);

  const toggleSubConversationParentExpanded = React.useCallback(
    (parentId: string) => {
      setExpandedSubConversationParentIds((prev) => {
        const next = new Set(prev);
        if (next.has(parentId)) {
          next.delete(parentId);
        } else {
          next.add(parentId);
        }
        return next;
      });
    },
    [],
  );

  React.useEffect(() => {
    if (organizeMode !== "grouped") {
      setCollapsedGroupIds(new Set());
      setExpandedGroupPreviewIds(new Set());
    }
  }, [organizeMode]);

  // Expansion state is scoped to the loaded catalog of one backend.
  React.useEffect(() => {
    setExpandedSubConversationParentIds(new Set());
  }, [activeBackend.id]);

  const scrollContainerRef = React.useRef<HTMLDivElement>(null);

  const [selectedConversationId, setSelectedConversationId] = React.useState<
    string | null
  >(null);
  const [selectedConversationTitle, setSelectedConversationTitle] =
    React.useState<string | null>(null);
  const [openContextMenuId, setOpenContextMenuId] = React.useState<
    string | null
  >(null);

  const {
    data,
    isLoading,
    isFetched,
    hasNextPage,
    isFetching,
    isFetchingNextPage,
    fetchNextPage,
  } = usePaginatedConversations();
  const { workspaces: knownWorkspaces } = useResolvedWorkspaces();

  const pendingLaunches = useConversationLaunchStore((state) => state.launches);
  const pendingAttachments = usePendingTaskAttachmentsStore(
    (state) => state.byTaskId,
  );
  // The hovercard names the launched agent profile: one cached list lookup
  // (shared with the chat input), never a fetch per hover.
  const { data: agentProfilesData } = useAgentProfiles();
  const agentProfileNames = React.useMemo(() => {
    const names = new Map<string, string>();
    for (const profile of agentProfilesData?.profiles ?? []) {
      if (profile.id) names.set(profile.id, profile.name);
    }
    return names;
  }, [agentProfilesData]);

  // Archive-unaware collection of the loaded pages. Delete all first loads
  // every remaining page so neither pagination nor hidden rows shrink its scope.
  const allLoadedConversations = React.useMemo(() => {
    const all = data?.pages.flatMap((page) => page.items) ?? [];
    // The 10s background refetch re-fetches every loaded page with the
    // `UPDATED_AT_DESC` cursor. If a conversation's `updated_at` shifts between
    // page fetches, a later page can overlap an earlier one and surface the
    // same conversation twice. Dedupe by id (keeping the first/freshest copy)
    // so the rendered count reflects real growth and React keys stay unique.
    return uniqueById(all);
  }, [data]);

  const listedConversationIds = React.useMemo(
    () => allLoadedConversations.map((conversation) => conversation.id),
    [allLoadedConversations],
  );
  // Fetch in-progress start tasks
  const {
    data: startTasks,
    unresolvedTaskIds = [],
    failedTaskIds = [],
  } = useStartTasks(10, listedConversationIds);
  const getTitle = useConversationDisplayTitleState();

  // Grouped pagination is folder-oriented. Record the first backend page for
  // every conversation so later pages can introduce new folders without
  // mutating the contents of folders that are already visible.
  //
  // Known limitation: the mapping is recomputed from `data.pages` on the 10s
  // background refetch, so a conversation whose `updated_at` shifts can move
  // to an earlier page and change its recorded discovery page. The blast
  // radius is only which rows a collapsed preview shows (expanding a folder
  // always reveals every loaded conversation); pinning discovery pages across
  // refetches is not worth the extra bookkeeping today.
  const conversationPageById = React.useMemo(() => {
    const pageById = new Map<string, number>();
    data?.pages.forEach((page, pageIndex) => {
      page.items.forEach((conversation) => {
        if (!pageById.has(conversation.id)) {
          pageById.set(conversation.id, pageIndex);
        }
      });
    });
    return pageById;
  }, [data]);

  // Display collection: same loaded pages, with effectively-archived rows
  // (explicitly archived or missing-runtime) filtered out unless the user has
  // opted into "Show archived".
  const conversations = React.useMemo(() => {
    if (showArchivedConversations) {
      return allLoadedConversations;
    }
    return allLoadedConversations.filter(
      (conversation) => !isRowArchived(conversation),
    );
  }, [allLoadedConversations, isRowArchived, showArchivedConversations]);

  // Grouped mode renders a folder's top-level rows through a preview limit.
  // If the active conversation is nested, the row the preview must keep
  // visible is its root ancestor, not the child id (the child has been removed
  // from the folder's top-level rows).
  const activeRootConversationId = React.useMemo(() => {
    if (!currentConversationId) {
      return null;
    }
    const conversationsById = new Map(
      conversations.map((conversation) => [conversation.id, conversation]),
    );
    let rootId = currentConversationId;
    const seen = new Set([rootId]);
    let parentId =
      conversationsById.get(rootId)?.parent_conversation_id ?? null;
    while (parentId && conversationsById.has(parentId) && !seen.has(parentId)) {
      seen.add(parentId);
      rootId = parentId;
      parentId =
        conversationsById.get(parentId)?.parent_conversation_id ?? null;
    }
    return rootId;
  }, [conversations, currentConversationId]);

  // Never hide the thread the user is currently reading: when the active
  // conversation is nested, auto-expand every loaded ancestor so the row is
  // actually reachable (a grandchild needs both its parent and grandparent
  // open). Only ever adds — a manual collapse of an inactive parent sticks.
  React.useEffect(() => {
    if (!currentConversationId) {
      return;
    }
    const conversationsById = new Map(
      conversations.map((conversation) => [conversation.id, conversation]),
    );
    const activeConversation = conversationsById.get(currentConversationId);
    const ancestorIds: string[] = [];
    const seen = new Set<string>();
    let parentId = activeConversation?.parent_conversation_id ?? null;
    while (parentId && conversationsById.has(parentId) && !seen.has(parentId)) {
      seen.add(parentId);
      ancestorIds.push(parentId);
      parentId =
        conversationsById.get(parentId)?.parent_conversation_id ?? null;
    }
    if (ancestorIds.length === 0) {
      return;
    }
    setExpandedSubConversationParentIds((prev) => {
      if (ancestorIds.every((id) => prev.has(id))) {
        return prev;
      }
      const next = new Set(prev);
      ancestorIds.forEach((id) => next.add(id));
      return next;
    });
  }, [conversations, currentConversationId]);

  // Pin/archive ID sets derive from the tags on the loaded conversations
  // (the unfiltered set, so archived-but-pinned rows still resolve and
  // pruning is unnecessary — a deleted conversation takes its tags with it).
  const pinnedIds = React.useMemo(
    () =>
      allLoadedConversations
        .filter((conversation) =>
          hasConversationTagFlag(
            conversation.tags,
            PINNED_CONVERSATION_TAG_KEY,
          ),
        )
        .map((conversation) => conversation.id),
    [allLoadedConversations],
  );
  const archivedIdSet = React.useMemo(
    () =>
      new Set(
        allLoadedConversations
          .filter((conversation) =>
            hasConversationTagFlag(
              conversation.tags,
              ARCHIVED_CONVERSATION_TAG_KEY,
            ),
          )
          .map((conversation) => conversation.id),
      ),
    [allLoadedConversations],
  );

  // Facets derive from the unfiltered list so the automation-name rows in the
  // advanced-options modal don't vanish while a narrowing selection is active.
  const automationNameFacets = React.useMemo(
    () => collectAutomationNameFacets(conversations),
    [conversations],
  );

  const allWorkspacesForGrouping = React.useMemo<
    readonly LocalWorkspace[]
  >(() => {
    if (
      compact ||
      organizeMode !== "grouped" ||
      activeBackend.kind !== "local"
    ) {
      return [];
    }
    const normalize = (p: string) => p.trim().replace(/\/+$/, "");
    const byPath = new Map<string, LocalWorkspace>();
    for (const ws of knownWorkspaces) {
      const key = normalize(ws.path);
      if (key) {
        byPath.set(key, ws);
      }
    }
    for (const c of conversations) {
      const normalized = c.selected_workspace
        ? normalize(c.selected_workspace)
        : "";
      if (normalized && !byPath.has(normalized)) {
        const label = normalized.split("/").filter(Boolean).pop() ?? normalized;
        byPath.set(normalized, {
          id: normalized,
          name: label,
          path: normalized,
        });
      }
    }
    return Array.from(byPath.values());
  }, [
    activeBackend.kind,
    compact,
    conversations,
    knownWorkspaces,
    organizeMode,
  ]);

  const automationFilteredConversations = React.useMemo(
    () =>
      applyAutomationConversationFilter(
        conversations,
        automationFilterMode,
        selectedAutomationNames,
        automationNameFacets,
      ),
    [
      automationFilterMode,
      automationNameFacets,
      conversations,
      selectedAutomationNames,
    ],
  );

  // Tag facets likewise derive from the unfiltered list so the tag rows in
  // the layouts menu don't vanish while a narrowing selection is active.
  const tagFacets = React.useMemo(
    () => collectTagFacets(conversations),
    [conversations],
  );

  // The tag filter applies after the automation filter so a conversation
  // must pass both.
  const tagFilteredConversations = React.useMemo(
    () =>
      applyTagConversationFilter(
        automationFilteredConversations,
        selectedTagFacets,
        tagFacets,
      ),
    [automationFilteredConversations, selectedTagFacets, tagFacets],
  );

  const pinnedConversations = React.useMemo(
    () => resolvePinnedConversations(pinnedIds, conversations),
    [conversations, pinnedIds],
  );

  const attemptedLegacyMigrations = React.useRef(new Set<string>());

  React.useEffect(() => {
    if (!isFetched) {
      return;
    }
    const backendId = activeBackend.id;
    const loadedById = new Map(
      allLoadedConversations.map((conversation) => [
        conversation.id,
        conversation,
      ]),
    );
    for (const conversationId of new Set([
      ...legacyPinnedIds,
      ...legacyArchivedIds,
    ])) {
      const conversation = loadedById.get(conversationId);
      const migrationKey = JSON.stringify([backendId, conversationId]);
      if (
        !conversation ||
        attemptedLegacyMigrations.current.has(migrationKey)
      ) {
        continue;
      }
      // Optimistic tag updates rerun this effect before persistence succeeds.
      // Attempt once per mount; failed entries remain available for the next load.
      attemptedLegacyMigrations.current.add(migrationKey);
      const changes: Record<string, boolean> = {};
      if (legacyPinnedIds.includes(conversationId)) {
        changes[PINNED_CONVERSATION_TAG_KEY] = true;
      }
      if (legacyArchivedIds.includes(conversationId)) {
        changes[ARCHIVED_CONVERSATION_TAG_KEY] = true;
      }
      void migrateConversationTagFlags({
        conversationId,
        currentTags: conversation.tags,
        changes,
      })
        .then(() => {
          if (changes[PINNED_CONVERSATION_TAG_KEY]) {
            unpinConversation(backendId, conversationId);
          }
          if (changes[ARCHIVED_CONVERSATION_TAG_KEY]) {
            removeArchivedConversation(backendId, conversationId);
          }
        })
        .catch(() => {
          // Keep legacy entries intact when persistence fails.
        });
    }
    if (legacyPinnedIds.length > 0) {
      pruneMissingPinnedConversations(
        backendId,
        allLoadedConversations.map((conversation) => conversation.id),
      );
    }
  }, [
    activeBackend.id,
    allLoadedConversations,
    isFetched,
    legacyArchivedIds,
    legacyPinnedIds,
    migrateConversationTagFlags,
    pruneMissingPinnedConversations,
    removeArchivedConversation,
    unpinConversation,
  ]);

  React.useEffect(() => {
    if (pinnedIds.length === 0) {
      setExpandedPinnedPreview(false);
    }
  }, [pinnedIds.length]);

  const scopedConversations = React.useMemo(() => {
    // The pinned section intentionally bypasses the automation and tag
    // filters (same exemption the thread scope has): a pin is an explicit
    // user override.
    const scopeFiltered =
      threadScope === "relevant"
        ? tagFilteredConversations.filter((c) =>
            isExecutionActive(c.execution_status),
          )
        : tagFilteredConversations;

    // In the expanded panel, pinned conversations should only appear inside
    // the dedicated pinned section (not duplicated in grouped/flat lists).
    if (compact) {
      return scopeFiltered;
    }

    return filterOutPinnedConversations(scopeFiltered, pinnedIds);
  }, [tagFilteredConversations, compact, pinnedIds, threadScope]);

  const { recent: recentScoped, older: olderScoped } = React.useMemo(() => {
    const cutoff = isOlderConversationCutoff(olderConversationCutoff)
      ? olderConversationCutoff
      : DEFAULT_OLDER_CONVERSATION_CUTOFF;
    return partitionByCutoff(
      scopedConversations,
      OLDER_CONVERSATION_CUTOFF_MS[cutoff],
    );
  }, [olderConversationCutoff, scopedConversations]);

  // Sort the full visible set as one list. The recent/older partition is
  // still computed (it gates the "Show older" toggle and "Load more"
  // visibility), but the rendering must not use it as a visual boundary —
  // when sorting by `created`, a stale-but-recently-touched conversation
  // would otherwise land in `recent` and render above an actually-newer-
  // by-`created_at` conversation sitting in `older`.
  const sortedVisibleConversations = React.useMemo(() => {
    const visible = showOlderConversations
      ? [...recentScoped, ...olderScoped]
      : recentScoped;
    return sortConversationsByField(visible, conversationSort);
  }, [recentScoped, olderScoped, showOlderConversations, conversationSort]);

  // Chronological rows: children whose parent is loaded move under that
  // parent. Orphans stay flat (see `nestSubConversations`).
  const nestedVisibleConversations = React.useMemo(
    () => nestSubConversations(sortedVisibleConversations, conversationSort),
    [sortedVisibleConversations, conversationSort],
  );

  const groupLabels = React.useMemo(
    () => ({
      emptyWorkspace: t(I18nKey.CONVERSATION_PANEL$NO_WORKSPACE),
      emptyRepository: t(I18nKey.CONVERSATION_PANEL$NO_REPOSITORY),
      emptyTag: t(I18nKey.CONVERSATION_PANEL$NO_TAG),
      formatTag: (facet: string) => formatTagFacetLabel(facet, t),
    }),
    [t],
  );

  const groupedSourceConversations = React.useMemo(() => {
    if (compact || organizeMode !== "grouped") {
      return null;
    }
    // Use the unsorted partitions: groupConversations sorts each bucket
    // internally by `sortField`, so pre-sorting the merged input is wasted
    // work in grouped mode (the per-group sort overrides any global order).
    return [...recentScoped, ...(showOlderConversations ? olderScoped : [])];
  }, [
    compact,
    olderScoped,
    organizeMode,
    recentScoped,
    showOlderConversations,
  ]);

  const conversationGroups = React.useMemo(() => {
    if (!groupedSourceConversations) {
      return null;
    }
    // Keep every loaded conversation in the group model. Folder discovery only
    // freezes the collapsed preview — expanding a folder must reach later-page
    // rows for that same workspace/repo.
    if (groupBy === "tag") {
      return groupConversationsByTag(
        groupedSourceConversations,
        conversationSort,
        groupLabels,
      );
    }
    return groupConversations(
      groupedSourceConversations,
      activeBackend.kind,
      conversationSort,
      groupLabels,
      allWorkspacesForGrouping,
    );
  }, [
    activeBackend.kind,
    conversationSort,
    groupBy,
    groupLabels,
    groupedSourceConversations,
    allWorkspacesForGrouping,
  ]);

  const groupDiscoveryConversationIds = React.useMemo(() => {
    if (!groupedSourceConversations) {
      return null;
    }
    return getGroupDiscoveryConversationIds(
      groupedSourceConversations,
      conversationPageById,
      activeBackend.kind,
      { forceIncludeConversationId: activeRootConversationId, groupBy },
    );
  }, [
    activeBackend.kind,
    activeRootConversationId,
    conversationPageById,
    groupBy,
    groupedSourceConversations,
  ]);

  const orderedConversationGroups = React.useMemo(() => {
    if (!conversationGroups) {
      return null;
    }
    return applyGroupFolderOrder(conversationGroups, groupFolderOrder);
  }, [conversationGroups, groupFolderOrder]);

  // Grouped mode nests across folder boundaries: a child isolated in another
  // worktree/workspace still nests under its parent, and its flat slot is
  // removed from whichever folder it would otherwise appear in.
  const groupedSubConversationsByParentId = React.useMemo(() => {
    const byParentId = new Map<string, NestedConversationRow[]>();
    if (!groupedSourceConversations) {
      return byParentId;
    }
    for (const row of nestSubConversations(
      groupedSourceConversations,
      conversationSort,
    )) {
      if (row.children.length > 0) {
        byParentId.set(row.conversation.id, row.children);
      }
    }
    return byParentId;
  }, [groupedSourceConversations, conversationSort]);

  const groupedNestedChildIds = React.useMemo(() => {
    const collectDescendantIds = (
      rows: readonly NestedConversationRow[],
    ): string[] =>
      rows.flatMap((row) => [
        row.conversation.id,
        ...collectDescendantIds(row.children),
      ]);
    return new Set(
      Array.from(groupedSubConversationsByParentId.values()).flatMap(
        collectDescendantIds,
      ),
    );
  }, [groupedSubConversationsByParentId]);

  const groupsWithTopLevelRowsBeforeNesting = React.useMemo(
    () =>
      new Set(
        (orderedConversationGroups ?? [])
          .filter((group) => group.conversations.length > 0)
          .map((group) => group.id),
      ),
    [orderedConversationGroups],
  );

  const displayConversationGroups = React.useMemo(() => {
    if (!orderedConversationGroups) {
      return null;
    }
    if (groupedNestedChildIds.size === 0) {
      return orderedConversationGroups;
    }
    return orderedConversationGroups
      .map((group) => ({
        ...group,
        conversations: group.conversations.filter(
          (conversation) => !groupedNestedChildIds.has(conversation.id),
        ),
      }))
      .filter(
        (group) =>
          group.conversations.length > 0 ||
          !groupsWithTopLevelRowsBeforeNesting.has(group.id),
      );
  }, [
    groupedNestedChildIds,
    groupsWithTopLevelRowsBeforeNesting,
    orderedConversationGroups,
  ]);

  const conversationGroupIds = React.useMemo(
    () => displayConversationGroups?.map((group) => group.id) ?? [],
    [displayConversationGroups],
  );

  const compactVisibleConversations = React.useMemo(
    () =>
      sortConversationsByField(
        recentScoped.filter((conversation) =>
          isExecutionActive(conversation.execution_status),
        ),
        conversationSort,
      ),
    [conversationSort, recentScoped],
  );

  const visibleFlatCount = sortedVisibleConversations.length;

  const visibleGroupCount = displayConversationGroups?.length ?? 0;

  const listIsEffectivelyEmpty =
    organizeMode === "grouped" && !compact
      ? visibleGroupCount === 0
      : visibleFlatCount === 0;

  // Attribution is exact: the automation filter step itself produced zero
  // rows out of a non-empty loaded set (not merely threadScope/older-cutoff
  // effects). Used to pick the empty-state message.
  const emptyDueToAutomationFilter =
    listIsEffectivelyEmpty &&
    automationFilterMode !== "all" &&
    conversations.length > 0 &&
    automationFilteredConversations.length === 0;

  // Same attribution for the tag filter: it produced zero rows out of what
  // the automation filter left behind.
  const emptyDueToTagFilter =
    listIsEffectivelyEmpty &&
    selectedTagFacets.length > 0 &&
    automationFilteredConversations.length > 0 &&
    tagFilteredConversations.length === 0;

  // Grouped pagination prefers discovering another folder; chronological
  // pagination succeeds when another row appears. Pages that only deepen
  // already-visible folders are not success for the grouped control — the
  // driver walks past them (bounded by the per-click page cap) so a single
  // click can still reach a folder hiding behind deepen-only pages.
  const visibleCount =
    organizeMode === "grouped" && !compact
      ? visibleGroupCount
      : visibleFlatCount;
  const loadedPageCount = data?.pages.length ?? 0;

  // KNOWN ISSUE (unresolved as of 2026-05-29): users still report that the
  // sidebar "Load more" sometimes requires two clicks before new conversations
  // appear. The mitigation below (dedupe by id in `conversations`, plus the
  // floor-tracking driver that keeps fetching until the visible count grows)
  // reduced but did NOT fully eliminate the symptom in manual testing. Likely
  // remaining suspects to investigate next: the agent-server cursor pagination
  // returning an overlapping/short page under `UPDATED_AT_DESC` while the 10s
  // `refetchInterval` reorders pages (see `usePaginatedConversations`), or a
  // React Query state lag where `hasNextPage`/`isFetching` settle a render
  // after the click. If you pick this up, reproduce against a backend with
  // >40 conversations and watch the `/api/conversations/search` cursors.
  //
  // Robust "Load more" driver. A single click can fail to surface new rows for
  // two reasons: (1) `fetchNextPage()` is silently dropped while the 10s
  // background refetch is in flight, and (2) a fetched page can yield zero
  // *visible* rows (filtered out by the active scope, or deduped as overlap),
  // so the list does not appear to grow. We capture floors at click time and
  // keep fetching — once idle — until the visible count grows, the grouped
  // per-click page cap is hit, or pages run out. `loadedPageCount` keeps the
  // driver advancing when a fetched page contains only folders that were
  // already discovered.
  const [loadMoreFloor, setLoadMoreFloor] = React.useState<number | null>(null);
  const [loadMorePageFloor, setLoadMorePageFloor] = React.useState<
    number | null
  >(null);
  const visibleCountRef = React.useRef(visibleCount);
  visibleCountRef.current = visibleCount;
  const loadedPageCountRef = React.useRef(loadedPageCount);
  loadedPageCountRef.current = loadedPageCount;

  const clearLoadMoreRequest = React.useCallback(() => {
    setLoadMoreFloor(null);
    setLoadMorePageFloor(null);
  }, []);

  const requestLoadMore = React.useCallback(() => {
    if (hasNextPage) {
      setLoadMoreFloor(visibleCountRef.current);
      setLoadMorePageFloor(loadedPageCountRef.current);
    }
  }, [hasNextPage]);

  React.useEffect(() => {
    if (loadMoreFloor === null) {
      return;
    }
    // Goal met: the visible list grew past where it was when the user clicked.
    if (visibleCount > loadMoreFloor) {
      clearLoadMoreRequest();
      return;
    }
    // Hard cap (grouped only): pages that merely deepen already-visible
    // folders are walked past — a new folder may sit right behind them — but
    // never unbounded many, so one click cannot drain the whole cursor.
    // Chronological mode keeps its pre-existing behavior: fetch until a
    // visible row appears or pages run out.
    if (
      organizeMode === "grouped" &&
      !compact &&
      loadMorePageFloor != null &&
      loadedPageCount >= loadMorePageFloor + MAX_PAGES_PER_LOAD_MORE_CLICK
    ) {
      clearLoadMoreRequest();
      return;
    }
    // Wait for any in-flight fetch (including the background refetch) to settle
    // before evaluating `hasNextPage`; React Query may transiently clear that
    // flag while replacing the last page.
    if (isFetching || isFetchingNextPage) {
      return;
    }
    // Nothing more to fetch — stop waiting even if the list did not grow.
    if (!hasNextPage) {
      clearLoadMoreRequest();
      return;
    }
    fetchNextPage();
  }, [
    clearLoadMoreRequest,
    compact,
    loadMoreFloor,
    loadMorePageFloor,
    visibleCount,
    loadedPageCount,
    organizeMode,
    hasNextPage,
    isFetching,
    isFetchingNextPage,
    fetchNextPage,
  ]);

  const isLoadingMore = loadMoreFloor !== null || isFetchingNextPage;

  const { mutate: deleteConversation, mutateAsync: deleteConversationAsync } =
    useDeleteConversation();
  const { mutate: pauseConversation } = useUnifiedPauseConversation();
  const { mutate: updateConversation } = useUpdateConversation();
  const { mutate: updateConversationTags } = useUpdateConversationTags();

  // The next page of conversations is loaded only via the explicit "Load
  // more" link rendered at the end of the list — there is no scroll-driven
  // pagination, which previously caused the panel to feel like it had stray
  // scrollable space at the bottom.
  const olderHidden = olderScoped.length > 0 && !showOlderConversations;
  // Compact mode also hides "Load more" — paginating into stale conversations
  // contradicts the "active only" intent of the icon rail.
  // Availability tracks backend exhaustion, never visible emptiness: a
  // client-side filter (archiving, the automation filter) can hide every row
  // of the loaded pages, and hiding the control there would strand the
  // remaining pages behind an empty-state message with no way forward.
  // `requestLoadMore`'s floor driver keeps paging until a visible row
  // appears, so a single click walks past pages that are entirely filtered.
  const showLoadMore = !!hasNextPage && !olderHidden && !compact;

  const { mutate: createConversation } = useCreateConversation();
  const isCreatingConversationFlow = useIsCreatingConversation();
  // Keep row actions stable while still checking the latest navigation/mutation state.
  const isCreatingConversationRef = React.useRef(isCreatingConversationFlow);
  React.useLayoutEffect(() => {
    isCreatingConversationRef.current = isCreatingConversationFlow;
  }, [isCreatingConversationFlow]);

  const launchFromGroup = React.useCallback(
    (launch: ConversationGroupLaunch) => {
      if (isCreatingConversationFlow) return;
      createConversation(
        {
          workingDir: launch.workingDir,
          repository: launch.repository,
          entryPoint: "sidebar_relaunch_project",
        },
        {
          onSuccess: (data) => {
            navigate(`/conversations/${data.conversation_id}`);
          },
        },
      );
    },
    [createConversation, isCreatingConversationFlow, navigate],
  );

  // Mirrors the `/new` command: the new conversation reuses the row's sandbox
  // and nothing else. No parent id, so it shows up in this list; no
  // repository, so the backend doesn't touch the shared working tree's branch.
  const handleNewConversationInSandbox = React.useCallback(
    (sandboxId: string) => {
      if (isCreatingConversationRef.current) return;
      createConversation(
        {
          sandboxId,
          entryPoint: "sidebar_new_conversation_in_sandbox",
        },
        {
          onSuccess: (data) => {
            navigate(`/conversations/${data.conversation_id}`);
          },
        },
      );
    },
    [createConversation, navigate],
  );

  const handleDeleteProject = React.useCallback(
    (conversationId: string, title: string) => {
      setConfirmDeleteModalVisible(true);
      setSelectedConversationId(conversationId);
      setSelectedConversationTitle(title);
    },
    [],
  );

  const handleArchiveProject = React.useCallback(
    (conversationId: string, title: string) => {
      setConfirmArchiveModalVisible(true);
      setSelectedConversationId(conversationId);
      setSelectedConversationTitle(title);
    },
    [],
  );

  // Editing tags is a local agent-server affordance: Cloud conversations
  // don't carry server-side tags (`tags` stays null), so the card leaves
  // `onEditTags` undefined on Cloud and the menu item never appears there.
  const handleEditTags = React.useCallback((conversationId: string) => {
    setEditTagsModalVisible(true);
    setSelectedConversationId(conversationId);
  }, []);

  const handleConfirmEditTags = React.useCallback(
    (mergedTags: Record<string, string>) => {
      if (!selectedConversationId) {
        return;
      }
      updateConversationTags(
        { conversationId: selectedConversationId, tags: mergedTags },
        {
          onSuccess: () => {
            displaySuccessToast(t(I18nKey.CONVERSATION$TAGS_UPDATED));
          },
        },
      );
    },
    [selectedConversationId, t, updateConversationTags],
  );

  // Unarchiving needs no confirmation: it restores a row the user can archive
  // again in one click, and nothing about the conversation itself changes.
  const handleUnarchiveProject = React.useCallback(
    (conversationId: string) => {
      const conversation = allLoadedConversations.find(
        (candidate) => candidate.id === conversationId,
      );
      updateConversationTagFlags({
        conversationId,
        currentTags: conversation?.tags,
        changes: { [ARCHIVED_CONVERSATION_TAG_KEY]: false },
      });
      // Drain any pre-migration localStorage entry for the same row so the
      // migration effect cannot resurrect the archive it just cleared.
      removeArchivedConversation(activeBackend.id, conversationId);
    },
    [
      activeBackend.id,
      allLoadedConversations,
      removeArchivedConversation,
      updateConversationTagFlags,
    ],
  );

  const handleTogglePin = React.useCallback(
    (conversation: (typeof allLoadedConversations)[number]) => {
      updateConversationTagFlags({
        conversationId: conversation.id,
        currentTags: conversation.tags,
        changes: {
          [PINNED_CONVERSATION_TAG_KEY]: !hasConversationTagFlag(
            conversation.tags,
            PINNED_CONVERSATION_TAG_KEY,
          ),
        },
      });
      // Same anti-resurrection drain as unarchive: a legacy pin awaiting
      // migration must not re-pin a row the user just unpinned.
      unpinConversation(activeBackend.id, conversation.id);
    },
    [activeBackend.id, unpinConversation, updateConversationTagFlags],
  );

  const handleStopConversation = React.useCallback((conversationId: string) => {
    setConfirmStopModalVisible(true);
    setSelectedConversationId(conversationId);
  }, []);

  const handleConversationTitleChange = React.useCallback(
    (conversationId: string, newTitle: string) => {
      updateConversation(
        { conversationId, newTitle },
        {
          onSuccess: () => {
            displaySuccessToast(t(I18nKey.CONVERSATION$TITLE_UPDATED));
          },
        },
      );
    },
    [t, updateConversation],
  );

  const handleConfirmDelete = () => {
    if (selectedConversationId) {
      const conversationId = selectedConversationId;
      const broken = allLoadedConversations.some(
        (conversation) =>
          conversation.id === conversationId && conversation.broken_reason,
      );
      deleteConversation(
        broken ? { conversationId, broken } : { conversationId },
        {
          onError: () => {
            if (broken) {
              displayErrorToast(
                t(I18nKey.CONVERSATION_PANEL$CORRUPTED_DELETE_FAILED),
              );
            }
          },
          onSuccess: () => {
            removeArchivedConversation(activeBackend.id, conversationId);
            if (conversationId === currentConversationId) {
              navigate("/conversations");
            }
          },
        },
      );
    }
  };

  const handleConfirmArchive = () => {
    if (!selectedConversationId) {
      return;
    }
    const conversation = allLoadedConversations.find(
      (candidate) => candidate.id === selectedConversationId,
    );
    // Archiving also clears the pin: an archived row leaves the pinned
    // section together with the main list.
    updateConversationTagFlags({
      conversationId: selectedConversationId,
      currentTags: conversation?.tags,
      changes: {
        [ARCHIVED_CONVERSATION_TAG_KEY]: true,
        [PINNED_CONVERSATION_TAG_KEY]: false,
      },
    });
    removeArchivedConversation(activeBackend.id, selectedConversationId);
    unpinConversation(activeBackend.id, selectedConversationId);
    if (selectedConversationId === currentConversationId) {
      navigate("/conversations");
    }
  };

  const handleConfirmStop = () => {
    if (selectedConversationId) {
      pauseConversation({
        conversationId: selectedConversationId,
      });
    }
  };

  const handleCancelDeleteAll = () => {
    if (isDeletingAll) return;
    deleteAllRequest.current += 1;
    setConfirmDeleteAllVisible(false);
  };

  const handleRequestDeleteAll = async () => {
    const request = ++deleteAllRequest.current;
    setDeleteAllPreparation("loading");
    setConfirmDeleteAllVisible(true);
    let page = data?.pages.at(-1);
    const visitedPages = new Set<string>();

    while (page?.next_page_id) {
      if (visitedPages.has(page.next_page_id)) {
        setDeleteAllPreparation("error");
        return;
      }
      visitedPages.add(page.next_page_id);
      const result = await fetchNextPage();
      if (request !== deleteAllRequest.current) return;
      if (result.isFetchNextPageError || !result.data) {
        setDeleteAllPreparation("error");
        return;
      }
      page = result.data.pages.at(-1);
    }
    setDeleteAllPreparation("ready");
  };

  const handleConfirmDeleteAll = async () => {
    if (deleteAllPreparation !== "ready" || isDeletingAll) return;
    // Every item, including its planning children, belongs to this confirmed
    // backend/org even if the host changes selection while requests await.
    const deletionScope =
      AgentServerConversationService.createConversationDeletionScope();
    setIsDeletingAll(true);
    // Enumeration completes before confirmation. Capture that complete,
    // deduplicated set before deletes start invalidating the paginated cache.
    const idsToDelete = allLoadedConversations.map((c) => c.id);
    const results = await Promise.allSettled(
      allLoadedConversations.map(
        ({ id: conversationId, broken_reason: reason }) =>
          deleteConversationAsync(
            reason
              ? { conversationId, deletionScope, broken: true }
              : { conversationId, deletionScope },
          ),
      ),
    );

    const deletedIds = results.flatMap((result, index) =>
      result.status === "fulfilled" ? [idsToDelete[index]] : [],
    );
    const failedCount = results.length - deletedIds.length;

    for (const conversationId of deletedIds) {
      removeArchivedConversation(activeBackend.id, conversationId);
    }

    if (
      currentConversationId !== null &&
      deletedIds.includes(currentConversationId)
    ) {
      navigate("/conversations");
    }

    if (failedCount > 0) {
      displayErrorToast(
        `${failedCount} conversation${failedCount === 1 ? "" : "s"} could not be deleted.`,
      );
    }
    setIsDeletingAll(false);
  };

  const renderConversationCard = React.useCallback(
    (
      conversation: (typeof conversations)[number],
      options?: { inPinnedSection?: boolean; folderId?: string },
    ) => {
      if (conversation.broken_reason) {
        return (
          <BrokenConversationRow
            key={conversation.id}
            conversation={conversation}
            onDelete={() =>
              handleDeleteProject(
                conversation.id,
                conversation.title ?? conversation.id,
              )
            }
          />
        );
      }
      const { title: displayTitle, pending: titlePending } = getTitle(
        conversation.id,
        conversation.title,
      );
      // A conversation can be listed in several folders at once (By tag).
      const contextMenuId = options?.folderId
        ? `${options.folderId}:${conversation.id}`
        : conversation.id;
      const isPinned = pinnedIds.includes(conversation.id);
      // Presentation: a row looks archived when the user archived it or its
      // runtime is missing and non-resumable. This single predicate drives list
      // visibility, the chip, the dot, and the dimmed title.
      const isArchived = isRowArchived(conversation);
      // Action availability is separate from presentation. "Unarchive" is only
      // meaningful when clearing the browser-local flag actually returns the row
      // to the unarchived state, so it is offered solely for an explicitly
      // archived row whose runtime is not missing. A missing, non-resumable
      // runtime cannot be restored from this menu, so such a row offers neither
      // "Archive" nor "Unarchive", even when a stored archive flag is set.
      const explicitlyArchived = archivedIdSet.has(conversation.id);
      // "New Conversation in Sandbox" needs a sandbox the backend can start a
      // conversation in: Cloud rows only (the local adapter carries no sandbox
      // id), and not one whose runtime is MISSING or ERROR, which the start
      // task rejects. A PAUSED sandbox is resumed by the backend.
      if (compact) {
        return (
          <CompactConversationRow
            key={conversation.id}
            conversationId={conversation.id}
            title={displayTitle}
            titlePending={titlePending}
            selectedRepository={{
              selected_repository: conversation.selected_repository,
              selected_branch: conversation.selected_branch,
              git_provider: conversation.git_provider as Provider,
            }}
            executionStatus={conversation.execution_status}
            sandboxStatus={conversation.sandbox_status}
            lastUpdatedAt={conversation.updated_at}
            createdAt={conversation.created_at}
            workspaceWorkingDir={
              conversation.selected_workspace ??
              conversation.workspace?.working_dir
            }
            isActive={conversation.id === currentConversationId}
            onClose={onClose}
            showRepositoryMetadata={showRepoBranchMetadata}
            llmModel={conversation.llm_model}
            showLlmProfiles={showLlmProfiles}
            agentKind={conversation.agent_kind}
            acpServer={conversation.acp_server}
            acpModels={conversation.acp_available_models}
            tags={conversation.tags}
            showTags={showTagsMetadata}
            isArchived={isArchived}
          />
        );
      }
      return (
        <ConversationPanelRow
          key={conversation.id}
          conversation={conversation}
          displayTitle={displayTitle}
          titlePending={titlePending}
          timestampLabel={formatTimeDelta(
            conversation.updated_at ?? conversation.created_at,
          )}
          href={backendScopedPath(`/conversations/${conversation.id}`)}
          isActive={conversation.id === currentConversationId}
          isPinned={isPinned}
          isArchived={isArchived}
          explicitlyArchived={explicitlyArchived}
          contextMenuOpen={openContextMenuId === contextMenuId}
          contextMenuId={contextMenuId}
          isInMobileDrawer={isInMobileDrawer}
          inPinnedSection={!!options?.inPinnedSection}
          allowEditTags={activeBackend.kind === "local"}
          showHoverMetadata={showHoverMetadata}
          showRepoBranchMetadata={showRepoBranchMetadata}
          showLlmProfiles={showLlmProfiles}
          showTagsMetadata={showTagsMetadata}
          agentProfileName={
            agentProfilesData
              ? (agentProfileNames.get(
                  conversation.launched_agent_profile?.agent_profile_id ?? "",
                ) ?? null)
              : undefined
          }
          onClose={onClose}
          prefetchConversation={prefetchConversation}
          handleDeleteProject={handleDeleteProject}
          handleArchiveProject={handleArchiveProject}
          handleUnarchiveProject={handleUnarchiveProject}
          handleStopConversation={handleStopConversation}
          handleNewConversationInSandbox={handleNewConversationInSandbox}
          handleEditTags={handleEditTags}
          handleConversationTitleChange={handleConversationTitleChange}
          handleTogglePin={handleTogglePin}
          setOpenContextMenuId={setOpenContextMenuId}
        />
      );
    },
    [
      prefetchConversation,
      getTitle,
      agentProfilesData,
      agentProfileNames,
      backendScopedPath,
      activeBackend.id,
      activeBackend.kind,
      archivedIdSet,
      compact,
      currentConversationId,
      handleArchiveProject,
      handleConversationTitleChange,
      handleDeleteProject,
      handleEditTags,
      handleNewConversationInSandbox,
      handleStopConversation,
      handleTogglePin,
      handleUnarchiveProject,
      isRowArchived,
      onClose,
      openContextMenuId,
      pinnedIds,
      showRepoBranchMetadata,
      showLlmProfiles,
      showTagsMetadata,
      showHoverMetadata,
      isInMobileDrawer,
    ],
  );

  // Standard layout: panel fills its slot in the sidebar; the inner scroll
  // child fills the panel and scrolls when its content overflows. Modals are
  // siblings of the scroll element and are `position: fixed`, so they don't
  // participate in the panel's scroll geometry.
  // Gate on `isLoading` / `!isFetched` (true only until the first fetch settles),
  // not `isFetching` — the latter flips back to true on every 10s background
  // refetch, causing the skeleton/empty-state to flicker when the list is empty.
  const showInitialSkeleton = isLoading || !isFetched;
  const showPinnedSection =
    !compact && !showInitialSkeleton && pinnedConversations.length > 0;
  const hasVisibleGroups =
    organizeMode === "grouped" &&
    !compact &&
    displayConversationGroups != null &&
    displayConversationGroups.length > 0;
  const showEmptyState =
    isFetched &&
    !isLoading &&
    !compact &&
    listIsEffectivelyEmpty &&
    !showPinnedSection &&
    !startTasks?.length &&
    !hasVisibleGroups;

  // The Conversations header doubles as a bulk control for the grouped view:
  // collapse every visible folder while any is expanded, expand them all once
  // none is. Folders outside the current view keep their own state.
  const allGroupsCollapsed =
    hasVisibleGroups &&
    (displayConversationGroups ?? []).every((group) =>
      collapsedGroupIds.has(group.id),
    );

  const toggleAllGroupsCollapsed = React.useCallback(() => {
    setCollapsedGroupIds((prev) => {
      const groupIds =
        displayConversationGroups?.map((group) => group.id) ?? [];
      if (groupIds.length === 0) {
        return prev;
      }
      const next = new Set(prev);
      if (groupIds.every((groupId) => prev.has(groupId))) {
        groupIds.forEach((groupId) => next.delete(groupId));
      } else {
        groupIds.forEach((groupId) => next.add(groupId));
      }
      return next;
    });
  }, [displayConversationGroups]);

  const showConversationHeader = !compact;

  return (
    <div
      ref={ref}
      data-testid="conversation-panel"
      className="flex h-full min-h-0 w-full flex-col"
    >
      {showConversationHeader && (
        <div
          className={cn(
            // Pull flush to the sidebar edges: `-ml-2.5` matches aside `pl-2.5`;
            // width extends by that inset on the right now that aside is `pr-0`.
            "-ml-2.5 w-[calc(100%+0.625rem)] max-w-none box-border border-b",
            isListScrolled ? "border-border" : "border-transparent",
          )}
        >
          <div
            data-testid="older-conversations-summary"
            className="flex min-w-0 flex-nowrap items-center gap-x-2 py-2 pl-4 pr-2.5 text-muted"
          >
            {hasVisibleGroups && !showSharedList ? (
              <button
                type="button"
                data-testid="conversations-header-toggle"
                aria-expanded={!allGroupsCollapsed}
                onClick={toggleAllGroupsCollapsed}
                className={cn(
                  "min-w-0 cursor-pointer truncate text-left text-sm font-medium",
                  "text-muted transition-colors hover:text-contrast",
                  "focus-visible:outline-none focus-visible:ring-1 focus-visible:ring-border",
                )}
              >
                {t(I18nKey.SIDEBAR$CONVERSATIONS)}
              </button>
            ) : (
              <span className="min-w-0 truncate text-sm font-medium text-muted">
                {t(I18nKey.SIDEBAR$CONVERSATIONS)}
              </span>
            )}
            <div className="ml-auto flex shrink-0 items-center gap-0.5">
              <ConversationPanelNewThreadPicker
                backendKind={activeBackend.kind}
              />
              {/* Its filters and "Delete all" act on the private list only. */}
              {!showSharedList && (
                <ConversationLayoutsMenu
                  menuOpen={filterMenuOpen}
                  setMenuOpen={setFilterMenuOpen}
                  menuRef={filterMenuRef}
                  backendKind={activeBackend.kind}
                  tagFacets={tagFacets}
                  automationNameFacets={automationNameFacets}
                  totalConversationsCount={allLoadedConversations.length}
                  onRequestDeleteAll={handleRequestDeleteAll}
                />
              )}
            </div>
          </div>
          {canShowSharedList && (
            <div className="pb-2 pl-4 pr-2.5">
              <SegmentedToggle
                value={listScope}
                options={[
                  {
                    value: "private",
                    label: t(I18nKey.CONVERSATION_PANEL$PRIVATE),
                    icon: <Lock className="size-3" aria-hidden />,
                  },
                  {
                    value: "shared",
                    label: t(I18nKey.CONVERSATION_PANEL$SHARED),
                    icon: <Link2 className="size-3" aria-hidden />,
                  },
                ]}
                onChange={setListScope}
                ariaLabel={t(I18nKey.SIDEBAR$CONVERSATIONS)}
                testId="conversation-list-scope"
                equalWidth
              />
            </div>
          )}
        </div>
      )}

      {/* Sits above the list, not inside the scroll container: a filter that
          scrolls out of view is a filter the user can't see. */}
      {!compact && !showSharedList && (
        <ConversationActiveTagFilters
          selectedFacets={selectedTagFacets}
          onToggleFacet={toggleTagFacet}
          selectedAutomationNames={selectedAutomationNames}
          onToggleAutomationName={toggleAutomationName}
          onClearAll={clearFilterSelections}
        />
      )}

      {/* Content search: local backends only. The endpoint does not exist on
          Cloud, so the box is hidden there entirely rather than erroring;
          the shared list replaces the private list, search included. */}
      {!showSharedList && isContentSearchAvailable && (
        <div className="px-2.5 pt-2">
          <ConversationContentSearchBox
            query={contentSearch.query}
            onQueryChange={contentSearch.setQuery}
          />
        </div>
      )}

      {showSharedList && <SharedConversationList onClose={onClose} />}

      {!showSharedList &&
        isContentSearchAvailable &&
        contentSearch.isSearching && (
          <div className="min-h-0 flex-1 overflow-y-auto px-1 pb-2">
            <ConversationContentSearchResults
              hits={contentSearch.hits}
              isPending={contentSearch.isPending}
              error={contentSearch.error}
              capped={contentSearch.capped}
              total={contentSearch.total}
              onSelect={(hit) => {
                contentSearch.reset();
                // Arm the jump before navigating so it survives the async
                // event load of the target conversation.
                if (hit.source !== "title") {
                  const terms = contentSearch.query
                    .split(/\s+/)
                    .map((t) => t.trim())
                    .filter((t) => t.length >= 3)
                    .slice(0, 8);
                  useSearchJumpStore
                    .getState()
                    .startJump(hit.event_id, terms, hit.conversation_id);
                }
                navigate(`/conversations/${hit.conversation_id}`);
              }}
            />
          </div>
        )}

      {/* Hidden, not unmounted, while the shared list shows, so the private
          list keeps its scroll position and loaded pages. */}
      {!contentSearch.isSearching && (
        <div
          ref={scrollContainerRef}
          data-testid="conversation-panel-list-scroll"
          onScroll={(event) => {
            setIsListScrolled(event.currentTarget.scrollTop > 0);
          }}
          className={cn(
            "flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden overscroll-contain custom-scrollbar-always",
            !compact && "conversation-panel-list-scroll",
            showSharedList && "hidden",
          )}
        >
          {showInitialSkeleton && (
            <ConversationCardSkeleton compact={compact} />
          )}

          {!compact && showEmptyState && (
            <div
              data-testid="conversation-panel-empty-state"
              className="flex min-h-0 flex-1 flex-col items-center justify-center px-4 py-8"
            >
              <p className="text-xs text-muted">
                {t(
                  emptyDueToAutomationFilter
                    ? I18nKey.CONVERSATION_PANEL$NO_AUTOMATION_MATCHES
                    : emptyDueToTagFilter
                      ? I18nKey.CONVERSATION_PANEL$NO_TAG_MATCHES
                      : I18nKey.CONVERSATION$NO_CONVERSATIONS,
                )}
              </p>
            </div>
          )}

          {showPinnedSection ? (
            <ConversationPanelPinnedSection
              pinnedConversations={pinnedConversations}
              isPreviewExpanded={expandedPinnedPreview}
              onTogglePreviewExpanded={() =>
                setExpandedPinnedPreview((current) => !current)
              }
              activeConversationId={currentConversationId}
              showDivider={!compact && organizeMode === "chronological"}
              renderConversationCard={(conversation) =>
                renderConversationCard(conversation, { inPinnedSection: true })
              }
            />
          ) : null}

          {!compact &&
            Object.values(pendingLaunches)
              .filter(
                (launch) =>
                  (!launch.targetId ||
                    (launch.targetId.startsWith("task-") &&
                      unresolvedTaskIds.includes(launch.targetId.slice(5)) &&
                      !pendingAttachments[launch.targetId.slice(5)]?.error &&
                      !pendingAttachments[launch.targetId.slice(5)]
                        ?.readError)) &&
                  launch.backendId === activeBackend.id &&
                  launch.orgId === orgId,
              )
              .map((launch) => (
                <NavigationLink
                  key={launch.id}
                  to={backendScopedPath(`/conversations/${launch.id}`)}
                  onClick={onClose}
                  className="block"
                >
                  <ConversationCard
                    title={getTitle(launch.id).title}
                    titlePending={getTitle(launch.id).pending}
                    isStarting
                    selectedRepository={null}
                    lastUpdatedAt=""
                    showRepositoryMetadata={false}
                    isActive={
                      currentConversationId === launch.id ||
                      currentConversationId === launch.targetId
                    }
                    executionStatus={
                      launch.error ||
                      (launch.targetId?.startsWith("task-") &&
                        failedTaskIds.includes(launch.targetId.slice(5)))
                        ? ExecutionStatus.ERROR
                        : null
                    }
                  />
                </NavigationLink>
              ))}

          {!compact &&
            Object.entries(pendingAttachments)
              .filter(
                ([, pending]) =>
                  (pending.error || pending.readError) &&
                  pending.backendId === activeBackend.id &&
                  pending.orgId === orgId,
              )
              .map(([taskId, pending]) => (
                <NavigationLink
                  key={taskId}
                  to={backendScopedPath(
                    `/conversations/${pending.error && pending.conversationId ? pending.conversationId : `task-${taskId}`}`,
                  )}
                  onClick={onClose}
                  className="block"
                >
                  <ConversationCard
                    title={pending.content || t(I18nKey.CONVERSATION$UNTITLED)}
                    selectedRepository={null}
                    lastUpdatedAt=""
                    showRepositoryMetadata={false}
                    isActive={
                      currentConversationId === `task-${taskId}` ||
                      currentConversationId === pending.conversationId
                    }
                    executionStatus={ExecutionStatus.ERROR}
                  />
                </NavigationLink>
              ))}

          {/* Keep pending conversations available while their sandboxes start. */}
          {!compact &&
            startTasks
              ?.filter(
                (task) =>
                  !pendingAttachments[task.id]?.error &&
                  !pendingAttachments[task.id]?.readError,
              )
              .map((task) => (
                <NavigationLink
                  key={task.id}
                  to={backendScopedPath(`/conversations/task-${task.id}`)}
                  onClick={onClose}
                  className="block"
                >
                  <StartTaskCard
                    task={task}
                    title={
                      getTitle(`task-${task.id}`, task.request.title).title
                    }
                    titlePending={
                      getTitle(`task-${task.id}`, task.request.title).pending
                    }
                    initialMessage={
                      pendingAttachments[task.id]?.content ||
                      Object.values(pendingLaunches).find(
                        (launch) => launch.targetId === `task-${task.id}`,
                      )?.message
                    }
                    isActive={
                      currentConversationId === task.app_conversation_id ||
                      currentConversationId === `task-${task.id}` ||
                      Object.values(pendingLaunches).some(
                        (launch) =>
                          launch.id === currentConversationId &&
                          launch.targetId === `task-${task.id}`,
                      )
                    }
                    showRepositoryMetadata={showRepoBranchMetadata}
                  />
                </NavigationLink>
              ))}

          {!showInitialSkeleton && compact
            ? compactVisibleConversations.map((conversation) =>
                renderConversationCard(conversation),
              )
            : null}

          {!showInitialSkeleton &&
          !compact &&
          organizeMode === "grouped" &&
          displayConversationGroups &&
          displayConversationGroups.length > 0 ? (
            <ConversationGroupFolderList
              groups={displayConversationGroups}
              groupIds={conversationGroupIds}
              groupFolderOrder={groupFolderOrder}
              setGroupFolderOrder={setGroupFolderOrder}
              collapsedGroupIds={collapsedGroupIds}
              expandedGroupPreviewIds={expandedGroupPreviewIds}
              discoveryConversationIds={groupDiscoveryConversationIds}
              onToggleGroupCollapsed={toggleGroupCollapsed}
              onToggleGroupPreviewExpanded={toggleGroupPreviewExpanded}
              isCreatingConversationFlow={isCreatingConversationFlow}
              activeConversationId={activeRootConversationId}
              onLaunchFromGroup={launchFromGroup}
              renderConversationCard={(conversation) => (
                <ConversationSubConversationGroup
                  key={conversation.id}
                  conversation={conversation}
                  subConversations={
                    groupedSubConversationsByParentId.get(conversation.id) ?? []
                  }
                  expandedIds={expandedSubConversationParentIds}
                  onToggle={toggleSubConversationParentExpanded}
                  renderParent={(parent) => renderConversationCard(parent)}
                  renderChild={(child) => (
                    <div
                      key={child.id}
                      data-testid="sub-conversation-row"
                      data-conversation-id={child.id}
                    >
                      {renderConversationCard(child)}
                    </div>
                  )}
                />
              )}
            />
          ) : null}

          {!showInitialSkeleton &&
          !compact &&
          organizeMode === "chronological" ? (
            <div className="space-y-0.5">
              {nestedVisibleConversations.map((row) => (
                <ConversationSubConversationGroup
                  key={row.conversation.id}
                  conversation={row.conversation}
                  subConversations={row.children}
                  expandedIds={expandedSubConversationParentIds}
                  onToggle={toggleSubConversationParentExpanded}
                  renderParent={(parent) => renderConversationCard(parent)}
                  renderChild={(child) => (
                    <div
                      key={child.id}
                      data-testid="sub-conversation-row"
                      data-conversation-id={child.id}
                    >
                      {renderConversationCard(child)}
                    </div>
                  )}
                />
              ))}
            </div>
          ) : null}

          {!compact &&
            Object.entries(pendingAttachments)
              .filter(
                ([, pending]) =>
                  (pending.error || pending.readError) &&
                  pending.backendId === activeBackend.id &&
                  pending.orgId === orgId,
              )
              .map(([taskId, pending]) => (
                <NavigationLink
                  key={taskId}
                  to={backendScopedPath(
                    `/conversations/${pending.error && pending.conversationId ? pending.conversationId : `task-${taskId}`}`,
                  )}
                  onClick={onClose}
                  className="block"
                >
                  <ConversationCard
                    title={pending.content || t(I18nKey.CONVERSATION$UNTITLED)}
                    selectedRepository={null}
                    lastUpdatedAt=""
                    showRepositoryMetadata={false}
                    isActive={
                      currentConversationId === `task-${taskId}` ||
                      currentConversationId === pending.conversationId
                    }
                    executionStatus={ExecutionStatus.ERROR}
                  />
                </NavigationLink>
              ))}

          {/* Keep pending conversations available while their sandboxes start. */}
          {!compact &&
            startTasks
              ?.filter(
                (task) =>
                  !pendingAttachments[task.id]?.error &&
                  !pendingAttachments[task.id]?.readError,
              )
              .map((task) => (
                <NavigationLink
                  key={task.id}
                  to={backendScopedPath(`/conversations/task-${task.id}`)}
                  onClick={onClose}
                  className="block"
                >
                  <StartTaskCard
                    task={task}
                    title={
                      getTitle(`task-${task.id}`, task.request.title).title
                    }
                    titlePending={
                      getTitle(`task-${task.id}`, task.request.title).pending
                    }
                    initialMessage={
                      pendingAttachments[task.id]?.content ||
                      Object.values(pendingLaunches).find(
                        (launch) => launch.targetId === `task-${task.id}`,
                      )?.message
                    }
                    isActive={
                      currentConversationId === task.app_conversation_id ||
                      currentConversationId === `task-${task.id}` ||
                      Object.values(pendingLaunches).some(
                        (launch) =>
                          launch.id === currentConversationId &&
                          launch.targetId === `task-${task.id}`,
                      )
                    }
                    showRepositoryMetadata={showRepoBranchMetadata}
                  />
                </NavigationLink>
              ))}

          {!showInitialSkeleton && compact
            ? compactVisibleConversations.map((conversation) =>
                renderConversationCard(conversation),
              )
            : null}

          {!showInitialSkeleton &&
          !compact &&
          organizeMode === "grouped" &&
          displayConversationGroups &&
          displayConversationGroups.length > 0 ? (
            <ConversationGroupFolderList
              groups={displayConversationGroups}
              groupIds={conversationGroupIds}
              groupFolderOrder={groupFolderOrder}
              setGroupFolderOrder={setGroupFolderOrder}
              collapsedGroupIds={collapsedGroupIds}
              expandedGroupPreviewIds={expandedGroupPreviewIds}
              discoveryConversationIds={groupDiscoveryConversationIds}
              onToggleGroupCollapsed={toggleGroupCollapsed}
              onToggleGroupPreviewExpanded={toggleGroupPreviewExpanded}
              isCreatingConversationFlow={isCreatingConversationFlow}
              activeConversationId={activeRootConversationId}
              onLaunchFromGroup={launchFromGroup}
              renderConversationCard={(conversation, folderId) => (
                <ConversationSubConversationGroup
                  key={conversation.id}
                  conversation={conversation}
                  subConversations={
                    groupedSubConversationsByParentId.get(conversation.id) ?? []
                  }
                  expandedIds={expandedSubConversationParentIds}
                  onToggle={toggleSubConversationParentExpanded}
                  renderParent={(parent) =>
                    renderConversationCard(parent, { folderId })
                  }
                  renderChild={(child) => (
                    <div
                      key={child.id}
                      data-testid="sub-conversation-row"
                      data-conversation-id={child.id}
                    >
                      {renderConversationCard(child, { folderId })}
                    </div>
                  )}
                />
              )}
            />
          ) : null}

          {!showInitialSkeleton &&
          !compact &&
          organizeMode === "chronological" ? (
            <div className="space-y-0.5">
              {nestedVisibleConversations.map((row) => (
                <ConversationSubConversationGroup
                  key={row.conversation.id}
                  conversation={row.conversation}
                  subConversations={row.children}
                  expandedIds={expandedSubConversationParentIds}
                  onToggle={toggleSubConversationParentExpanded}
                  renderParent={(parent) => renderConversationCard(parent)}
                  renderChild={(child) => (
                    <div
                      key={child.id}
                      data-testid="sub-conversation-row"
                      data-conversation-id={child.id}
                    >
                      {renderConversationCard(child)}
                    </div>
                  )}
                />
              ))}
            </div>
          ) : null}

          {/* Explicit "Load more" trigger. Only shown when more pages exist
            *and* the older list is currently visible (or there are no older
            conversations to begin with) — otherwise the next page would be
            populated mostly with conversations the user has chosen to hide. */}
          {showLoadMore &&
            (isLoadingMore ? (
              <div className="py-1">
                <ConversationCardSkeleton compact={compact} />
              </div>
            ) : (
              <div className="flex justify-center py-4">
                <button
                  type="button"
                  data-testid="load-more-conversations"
                  onClick={requestLoadMore}
                  className="text-xs text-muted hover:text-contrast"
                >
                  {t(I18nKey.CONVERSATION$LOAD_MORE)}
                </button>
              </div>
            ))}
        </div>
      )}

      {confirmDeleteModalVisible && (
        <ConfirmDeleteModal
          onConfirm={() => {
            handleConfirmDelete();
            setConfirmDeleteModalVisible(false);
            setSelectedConversationTitle(null);
          }}
          onCancel={() => {
            setConfirmDeleteModalVisible(false);
            setSelectedConversationTitle(null);
          }}
          conversationTitle={selectedConversationTitle ?? undefined}
        />
      )}

      {confirmArchiveModalVisible && (
        <ConfirmArchiveModal
          onConfirm={() => {
            handleConfirmArchive();
            setConfirmArchiveModalVisible(false);
            setSelectedConversationTitle(null);
          }}
          onCancel={() => {
            setConfirmArchiveModalVisible(false);
            setSelectedConversationTitle(null);
          }}
          conversationTitle={selectedConversationTitle ?? undefined}
        />
      )}

      {editTagsModalVisible && (
        <EditConversationTagsModal
          // Read the complete map (including reserved/internal keys) so the
          // modal can merge user edits without dropping them; look it up in
          // the unfiltered loaded set so archived rows still resolve.
          tags={
            allLoadedConversations.find(
              (conversation) => conversation.id === selectedConversationId,
            )?.tags
          }
          onConfirm={(mergedTags) => {
            handleConfirmEditTags(mergedTags);
            setEditTagsModalVisible(false);
          }}
          onCancel={() => setEditTagsModalVisible(false)}
        />
      )}

      {confirmDeleteAllVisible && (
        <ConfirmDeleteModal
          title={t(I18nKey.CONVERSATION$CONFIRM_DELETE_ALL_TITLE)}
          description={
            deleteAllPreparation === "ready"
              ? t(I18nKey.CONVERSATION$CONFIRM_DELETE_ALL_DESC, {
                  count: allLoadedConversations.length,
                })
              : t(
                  deleteAllPreparation === "error"
                    ? I18nKey.ERROR$GENERIC
                    : I18nKey.HOME$LOADING,
                )
          }
          isConfirmDisabled={deleteAllPreparation !== "ready"}
          isPending={isDeletingAll}
          onConfirm={async () => {
            await handleConfirmDeleteAll();
            setConfirmDeleteAllVisible(false);
          }}
          onCancel={handleCancelDeleteAll}
        />
      )}

      {confirmStopModalVisible && (
        <ConfirmStopModal
          onConfirm={() => {
            handleConfirmStop();
            setConfirmStopModalVisible(false);
          }}
          onCancel={() => setConfirmStopModalVisible(false)}
        />
      )}

      {confirmExitConversationModalVisible && (
        <ExitConversationModal
          onConfirm={() => {
            onClose?.();
          }}
          onClose={() => setConfirmExitConversationModalVisible(false)}
          onCancel={() => setConfirmExitConversationModalVisible(false)}
        />
      )}
    </div>
  );
}
