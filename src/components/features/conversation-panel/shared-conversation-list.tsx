import React from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import type { AppConversation } from "#/api/conversation-service/agent-server-conversation-service.types";
import { useNavigation } from "#/context/navigation-context";
import { useBackendScopedPath } from "#/hooks/use-backend-scoped-path";
import { useAutomationPermissions } from "#/hooks/use-automation-permissions";
import { useSharedConversations } from "#/hooks/query/use-shared-conversations";
import { useCloudOrgMembers } from "#/hooks/query/use-cloud-org-member";
import { useUpdateConversationPublicFlag } from "#/hooks/mutation/use-update-conversation-public-flag";
import { useConversationPanelPreferencesStore } from "#/stores/conversation-panel-preferences-store";
import { useProjectNames } from "#/hooks/query/use-project-names";
import { NavigationLink } from "#/components/shared/navigation-link";
import { ConversationCard } from "./conversation-card/conversation-card";
import { ConversationCardSkeleton } from "./conversation-card/conversation-card-skeleton";
import { ConversationGroupFolderList } from "./conversation-group-folder-list";
import {
  DEFAULT_OLDER_CONVERSATION_CUTOFF,
  OLDER_CONVERSATION_CUTOFF_MS,
  applyAutomationConversationFilter,
  applyGroupFolderOrder,
  applyTagConversationFilter,
  collectAutomationNameFacets,
  collectTagFacets,
  formatTagFacetLabel,
  groupConversations,
  groupConversationsByTag,
  isOlderConversationCutoff,
  partitionByCutoff,
  sortConversationsByField,
} from "./conversation-panel-list-helpers";

interface SharedConversationListProps {
  onClose?: () => void;
}

const toggled = (ids: ReadonlySet<string>, id: string) => {
  const next = new Set(ids);
  if (!next.delete(id)) next.add(id);
  return next;
};

/**
 * The conversations that members shared with the active org, each with its
 * creator's email. Each one opens through the conversation route, which shows
 * an owner their own conversation and sends anyone else to the read-only
 * view. Only the creator's own rows have a menu, which lets them stop sharing.
 *
 * The list follows the View menu like the private list does, except where a
 * viewer has no say or the listing has no data: pins and archives belong to
 * each conversation's owner, and there is no runtime status to scope by.
 */
export function SharedConversationList({
  onClose,
}: SharedConversationListProps) {
  const { t } = useTranslation("openhands");
  const { conversationId: currentConversationId } = useNavigation();
  const backendScopedPath = useBackendScopedPath();
  const { userId } = useAutomationPermissions();
  const { mutate: updatePublicFlag } = useUpdateConversationPublicFlag();
  const preferences = useConversationPanelPreferencesStore();
  const projects = useProjectNames();
  const [openContextMenuId, setOpenContextMenuId] = React.useState<
    string | null
  >(null);
  const [collapsedGroupIds, setCollapsedGroupIds] = React.useState<
    ReadonlySet<string>
  >(() => new Set());
  const [expandedGroupPreviewIds, setExpandedGroupPreviewIds] = React.useState<
    ReadonlySet<string>
  >(() => new Set());
  const {
    data: conversations = [],
    isLoading,
    hasNextPage,
    isFetchingNextPage,
    fetchNextPage,
  } = useSharedConversations();
  const creators = useCloudOrgMembers([
    ...new Set(
      conversations.flatMap(
        (conversation) => conversation.created_by_user_id ?? [],
      ),
    ),
  ]);

  const automationFiltered = applyAutomationConversationFilter(
    conversations,
    preferences.automationFilterMode,
    preferences.selectedAutomationNames,
    collectAutomationNameFacets(conversations),
  );
  const tagFiltered = applyTagConversationFilter(
    automationFiltered,
    preferences.selectedTagFacets,
    collectTagFacets(conversations, projects.enabled),
  );
  const { recent, older } = partitionByCutoff(
    tagFiltered,
    OLDER_CONVERSATION_CUTOFF_MS[
      isOlderConversationCutoff(preferences.olderConversationCutoff)
        ? preferences.olderConversationCutoff
        : DEFAULT_OLDER_CONVERSATION_CUTOFF
    ],
  );
  const olderHidden = older.length > 0 && !preferences.showOlderConversations;
  const visible = olderHidden ? recent : [...recent, ...older];

  // A folder's "+" starts a private conversation, which would not show here,
  // so the folders carry no launch target.
  const groups =
    preferences.organizeMode === "grouped"
      ? applyGroupFolderOrder(
          preferences.groupBy === "tag"
            ? groupConversationsByTag(
                visible,
                preferences.conversationSort,
                {
                  emptyTag: t(I18nKey.CONVERSATION_PANEL$NO_TAG),
                  formatTag: (facet) => formatTagFacetLabel(facet, t, projects),
                },
                projects.enabled,
              )
            : groupConversations(
                visible,
                "cloud",
                preferences.conversationSort,
                {
                  emptyWorkspace: t(I18nKey.CONVERSATION_PANEL$NO_WORKSPACE),
                  emptyRepository: t(I18nKey.CONVERSATION_PANEL$NO_REPOSITORY),
                },
              ),
          preferences.groupFolderOrder,
        ).map((group) => ({ ...group, launch: null }))
      : [];

  let emptyMessage = I18nKey.CONVERSATION$NO_CONVERSATIONS;
  if (conversations.length > 0 && automationFiltered.length === 0) {
    emptyMessage = I18nKey.CONVERSATION_PANEL$NO_AUTOMATION_MATCHES;
  } else if (automationFiltered.length > 0 && tagFiltered.length === 0) {
    emptyMessage = I18nKey.CONVERSATION_PANEL$NO_TAG_MATCHES;
  }

  const renderConversation = (
    conversation: AppConversation,
    folderId?: string,
  ) => {
    // By tag lists a conversation in the folder of every tag it carries.
    const contextMenuId = folderId
      ? `${folderId}:${conversation.id}`
      : conversation.id;
    const creatorId = conversation.created_by_user_id ?? undefined;
    const creator = creatorId ? creators.get(creatorId) : undefined;

    return (
      <NavigationLink
        key={conversation.id}
        to={backendScopedPath(`/conversations/${conversation.id}`)}
        onClick={onClose}
        className="block"
      >
        <ConversationCard
          title={conversation.title || t(I18nKey.CONVERSATION$UNTITLED)}
          // A member who left the org has no email, so the id stands in once
          // the lookup settles.
          createdBy={
            creator?.isLoading ? undefined : (creator?.email ?? creatorId)
          }
          selectedRepository={{
            selected_repository: conversation.selected_repository,
            selected_branch: conversation.selected_branch,
            git_provider: conversation.git_provider,
          }}
          lastUpdatedAt={conversation.updated_at}
          showRepositoryMetadata={preferences.showRepoBranchMetadata}
          tags={conversation.tags}
          showTags={preferences.showTagsMetadata}
          isActive={conversation.id === currentConversationId}
          contextMenuOpen={openContextMenuId === contextMenuId}
          onContextMenuToggle={(isOpen) =>
            setOpenContextMenuId(isOpen ? contextMenuId : null)
          }
          isShared
          onToggleShared={
            !!userId && conversation.created_by_user_id === userId
              ? (isShared) =>
                  updatePublicFlag({
                    conversationId: conversation.id,
                    isPublic: isShared,
                  })
              : undefined
          }
        />
      </NavigationLink>
    );
  };

  return (
    <div
      data-testid="shared-conversation-list"
      className="flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden overscroll-contain custom-scrollbar-always conversation-panel-list-scroll"
    >
      {isLoading && <ConversationCardSkeleton />}

      {!isLoading && visible.length === 0 && (
        <div
          data-testid="shared-conversation-list-empty-state"
          className="flex min-h-0 flex-1 flex-col items-center justify-center px-4 py-8"
        >
          <p className="text-xs text-muted">{t(emptyMessage)}</p>
        </div>
      )}

      {groups.length > 0 ? (
        <ConversationGroupFolderList
          groups={groups}
          groupIds={groups.map((group) => group.id)}
          groupFolderOrder={preferences.groupFolderOrder}
          setGroupFolderOrder={preferences.setGroupFolderOrder}
          collapsedGroupIds={collapsedGroupIds}
          expandedGroupPreviewIds={expandedGroupPreviewIds}
          discoveryConversationIds={null}
          onToggleGroupCollapsed={(groupId) =>
            setCollapsedGroupIds((ids) => toggled(ids, groupId))
          }
          onToggleGroupPreviewExpanded={(groupId) =>
            setExpandedGroupPreviewIds((ids) => toggled(ids, groupId))
          }
          isCreatingConversationFlow={false}
          activeConversationId={currentConversationId}
          onLaunchFromGroup={() => {}}
          renderConversationCard={renderConversation}
        />
      ) : (
        <div className="space-y-0.5">
          {sortConversationsByField(visible, preferences.conversationSort).map(
            (conversation) => renderConversation(conversation),
          )}
        </div>
      )}

      {/* Once older conversations are hidden, the next page holds only more
          of them. */}
      {hasNextPage &&
        !olderHidden &&
        (isFetchingNextPage ? (
          <div className="py-1">
            <ConversationCardSkeleton />
          </div>
        ) : (
          <div className="flex justify-center py-4">
            <button
              type="button"
              data-testid="load-more-shared-conversations"
              onClick={() => fetchNextPage()}
              className="text-xs text-muted hover:text-contrast"
            >
              {t(I18nKey.CONVERSATION$LOAD_MORE)}
            </button>
          </div>
        ))}
    </div>
  );
}
