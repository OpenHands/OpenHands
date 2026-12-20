import { useState, useMemo, useCallback, type ReactNode } from "react";
import { Pencil, RefreshCw, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { TFunction } from "i18next";
import { I18nKey } from "#/i18n/declaration";
import {
  displaySuccessToast,
  displaySuccessToastWithLink,
  displayErrorToast,
} from "#/utils/custom-toast-handlers";
import { getApiErrorMessage } from "#/utils/api-error-message";
import {
  useAutomationDrafts,
  useAutomations,
  useAutomationTags,
  useToggleAutomation,
  useDeleteAutomation,
  useDeleteAutomationDraft,
  useDispatchAutomation,
  useDispatchAutomationDraft,
  useImportAutomation,
} from "#/hooks/query/use-automations";
import { useAutomationHealth } from "#/hooks/query/use-automation-health";
import { useFactoriesSupported } from "#/hooks/query/use-factories";
import {
  PENDING_AUTOMATION_SETUP_ID,
  initializeAutomationFormSession,
} from "#/api/automation-form-session";
import type { AutomationSetupKind } from "#/api/automation-setup-types";
import AutomationService from "#/api/automation-service/automation-service.api";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { withFactoryContext } from "#/constants/factories";
import { SearchInput } from "#/components/features/automations/search-input";
import { AutomationGroup } from "#/components/features/automations/automation-group";
import { AutomationViewToggle } from "#/components/features/automations/automation-view-toggle";
import {
  automationActivityListClassName,
  automationActivityRowClassName,
  readStoredAutomationViewMode,
  writeStoredAutomationViewMode,
  type AutomationViewMode,
} from "#/components/features/automations/automation-view-mode";
import {
  AUTOMATION_GROUP_BY_VALUES,
  groupAutomationsByTag,
  readStoredAutomationGroupBy,
  writeStoredAutomationGroupBy,
  type AutomationGroupBy,
} from "#/components/features/automations/automation-group-by";
import { EnumFilterDropdown } from "#/components/shared/filters/enum-filter-dropdown";
import { AutomationCardSkeleton } from "#/components/features/automations/automation-card-skeleton";
import { EmptyState } from "#/components/features/automations/empty-state";
import { FactoryAutomationsEmptyState } from "#/components/features/factories/factory-automations-empty-state";
import { ShowFactoryAutomationsToggle } from "#/components/features/factories/show-factory-automations-toggle";
import { ErrorState } from "#/components/features/automations/error-state";
import { BackendNotConfigured } from "#/components/features/automations/backend-not-configured";
import { ChangeAutomationFactoryModal } from "#/components/features/automations/change-automation-factory-modal";
import { DeleteConfirmationModal } from "#/components/features/automations/delete-confirmation-modal";
import { useOpenAutomationEditor } from "#/hooks/use-open-automation-editor";
import { useStartAutomationSetup } from "#/hooks/use-start-automation-setup";
import { AddAutomationMenu } from "#/components/features/automations/add-automation-menu";
import { ImportAutomationModal } from "#/components/features/automations/import-automation-modal";
import { RecommendedAutomationsLauncher } from "#/components/features/automations/recommended-automations-launcher";
import { BrandButton } from "#/components/features/settings/brand-button";
import { StyledTooltip } from "#/components/shared/buttons/styled-tooltip";
import { useTracking } from "#/hooks/use-tracking";
import {
  useAutomationCreatorFilterUserId,
  useAutomationPermissions,
} from "#/hooks/use-automation-permissions";
import { useCloudIntegrationsConfig } from "#/hooks/query/use-cloud-integrations-config";
import type {
  Automation,
  AutomationExportFile,
  AutomationSpec,
} from "#/types/automation";
import {
  AutomationImportRunBudgetError,
  getAutomationExportFilename,
  parseAutomationFile,
  serializeAutomation,
  serializeScriptAutomation,
} from "#/utils/automation-export";
import {
  automationDetailPath,
  getDashboardSpec,
  getInterfaceCopy,
} from "#/manifests/automation-interface";
import {
  applyDashboardView,
  computeOverviewTile,
  matchesAutomationSearch,
} from "#/manifests/automation-insights";
import { interpolateValues } from "#/manifests/manifest-template";
import type {
  AutomationDraftApiResponse,
  AutomationDraftListResponse,
  DashboardCreatedByValue,
  DashboardSortValue,
  DashboardStatusValue,
  DashboardTriggerValue,
} from "#/manifests/types";
import { useAutomationRunSummaries } from "#/hooks/query/use-automation-run-summaries";
import { useOwnerSections } from "#/components/features/automations/dashboard/use-owner-sections";
import { useAutomationSubPageNav } from "#/components/features/automations/dashboard/use-automation-sub-page-nav";
import { AutomationsDashboardControls } from "#/components/features/automations/dashboard/automations-dashboard-controls";
import { AutomationsFilteredEmptyState } from "#/components/features/automations/dashboard/automations-filtered-empty-state";
import { MANIFEST_ICON_BY_SLUG } from "#/components/features/manifest/manifest-icons";
import { ManifestOverviewTiles } from "#/components/features/manifest/manifest-overview-tiles";
import { ManifestSubpageLayout } from "#/components/features/manifest/manifest-subpage-layout";
import { cn, downloadBlob } from "#/utils/utils";
import { uniqueById } from "#/utils/unique-by-id";
import { isDraftAutomation } from "#/utils/automation-state";
import { automationIconActionButtonClassName } from "#/components/features/automations/automation-action-button-classes";
import PlayIcon from "#/icons/play.svg?react";
import { StatusBadge } from "#/components/features/automations/status-badge";
import { setupDraftFromServerDraft } from "#/components/features/automations/setup/automation-setup-draft-service";

const PAGE_SIZE = 50;

// Saved drafts are not tied to a factory, so a factory's dashboard lists none.
const NO_SAVED_DRAFTS: AutomationDraftListResponse = { drafts: [], total: 0 };

const GROUP_BY_LABEL_KEYS: Record<AutomationGroupBy, I18nKey> = {
  status: I18nKey.AUTOMATIONS$GROUP_BY_STATUS,
  tag: I18nKey.AUTOMATIONS$GROUP_BY_TAG,
  owner: I18nKey.AUTOMATIONS$GROUP_BY_OWNER,
};

function withoutDraftAutomations(
  automations: readonly Automation[] | undefined,
): Automation[] {
  return (automations ?? []).filter((a) => !isDraftAutomation(a));
}

function getDraftKind(draft: AutomationDraftApiResponse): AutomationSetupKind {
  if (draft.endpoint === "/v1") return "custom";
  if (draft.endpoint === "/v1/preset/plugin") return "plugin";
  return "prompt";
}

function getDraftTriggerSummary(
  draft: AutomationDraftApiResponse,
  t: TFunction,
) {
  const trigger = draft.draft.trigger as Record<string, unknown> | undefined;
  if (!trigger || typeof trigger !== "object") return null;
  if (trigger.type === "event") {
    const source = typeof trigger.source === "string" ? trigger.source : null;
    const event = Array.isArray(trigger.on)
      ? trigger.on
          .filter((item): item is string => typeof item === "string")
          .join(", ")
      : typeof trigger.on === "string"
        ? trigger.on
        : null;
    return (
      [source, event].filter(Boolean).join(" · ") ||
      t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER_EVENT)
    );
  }
  const schedule =
    typeof trigger.schedule === "string" ? trigger.schedule : null;
  return schedule ?? t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER_SCHEDULE);
}

function isEventTriggeredDraft(draft: AutomationDraftApiResponse): boolean {
  const trigger = draft.draft.trigger as Record<string, unknown> | undefined;
  return Boolean(
    trigger && typeof trigger === "object" && trigger.type === "event",
  );
}

function matchesSavedDraftSearch(
  draft: AutomationDraftApiResponse,
  searchQuery: string,
): boolean {
  const normalized = searchQuery.trim().toLowerCase();
  if (!normalized) return true;
  return [
    draft.name ?? draft.id,
    String(draft.draft.prompt ?? ""),
    getDraftKind(draft),
    getDraftTriggerSummary(draft, ((key: string) => key) as TFunction) ?? "",
  ]
    .join("\n")
    .toLowerCase()
    .includes(normalized);
}

interface SavedDraftsGroupProps {
  drafts: AutomationDraftApiResponse[];
  onResume: (draft: AutomationDraftApiResponse) => void;
  onDelete: (draft: AutomationDraftApiResponse) => void;
  onTest: (draft: AutomationDraftApiResponse) => void;
  resumingDraftId: string | null;
  deletingDraftId: string | null;
  testingDraftId: string | null;
}

function SavedDraftsGroup({
  drafts,
  onResume,
  onDelete,
  onTest,
  resumingDraftId,
  deletingDraftId,
  testingDraftId,
}: SavedDraftsGroupProps) {
  const { t } = useTranslation("openhands");
  if (drafts.length === 0) return null;

  return (
    <section>
      <div className="flex items-center">
        <h2 className="text-base font-semibold text-foreground">
          {t(I18nKey.AUTOMATIONS$SAVED_DRAFTS)}
        </h2>
        <StatusBadge count={drafts.length} />
      </div>
      <ul className={cn(automationActivityListClassName, "mt-3")}>
        {drafts.map((draft) => {
          const title = draft.name ?? t(I18nKey.AUTOMATIONS$UNTITLED_DRAFT);
          const isResuming = resumingDraftId === draft.id;
          const isDeleting = deletingDraftId === draft.id;
          const isTesting = testingDraftId === draft.id;
          const canTestDirectly =
            draft.dispatchable && !isEventTriggeredDraft(draft);
          const isBusy = isResuming || isDeleting || isTesting;
          return (
            <li
              key={draft.id}
              data-testid={`automation-setup-draft-${draft.id}`}
              className={automationActivityRowClassName}
            >
              <button
                type="button"
                data-testid={`automation-setup-draft-resume-${draft.id}`}
                className="flex min-w-0 flex-1 items-center px-3 py-2.5 text-left focus:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
                disabled={isBusy}
                aria-label={
                  isResuming
                    ? t(I18nKey.AUTOMATION_SETUP$RESUMING_DRAFT)
                    : title
                }
                onClick={() => onResume(draft)}
              >
                <span
                  data-testid={`automation-setup-draft-open-${draft.id}`}
                  className="block min-w-0 truncate text-sm font-medium leading-5 text-foreground"
                >
                  {title}
                </span>
              </button>
              <div className="flex shrink-0 items-center gap-1.5 pr-1.5">
                <button
                  type="button"
                  data-testid={`automation-setup-draft-edit-${draft.id}`}
                  aria-label={t(I18nKey.AUTOMATIONS$EDIT)}
                  disabled={isBusy}
                  onClick={() => onResume(draft)}
                  className={automationIconActionButtonClassName}
                >
                  <Pencil className="size-4" aria-hidden />
                </button>
                {canTestDirectly && !isBusy ? (
                  <StyledTooltip
                    content={t(I18nKey.AUTOMATION_SETUP$TEST_RUN)}
                    placement="top"
                  >
                    <button
                      type="button"
                      data-testid={`automation-setup-draft-test-${draft.id}`}
                      aria-label={t(I18nKey.AUTOMATION_SETUP$TEST_DRAFT)}
                      onClick={() => onTest(draft)}
                      className={automationIconActionButtonClassName}
                    >
                      <PlayIcon className="size-4 shrink-0" aria-hidden />
                    </button>
                  </StyledTooltip>
                ) : (
                  <button
                    type="button"
                    data-testid={`automation-setup-draft-test-${draft.id}`}
                    aria-label={
                      isTesting
                        ? t(I18nKey.AUTOMATION_SETUP$STARTING_TEST)
                        : t(I18nKey.AUTOMATION_SETUP$TEST_DRAFT)
                    }
                    disabled
                    onClick={() => onTest(draft)}
                    className={automationIconActionButtonClassName}
                  >
                    <PlayIcon className="size-4 shrink-0" aria-hidden />
                  </button>
                )}
                <button
                  type="button"
                  data-testid={`automation-setup-draft-delete-${draft.id}`}
                  aria-label={t(I18nKey.AUTOMATION_SETUP$DELETE_DRAFT)}
                  disabled={isDeleting || isResuming || isTesting}
                  onClick={() => onDelete(draft)}
                  className={automationIconActionButtonClassName}
                >
                  <Trash2 className="size-4" aria-hidden />
                </button>
              </div>
            </li>
          );
        })}
      </ul>
    </section>
  );
}

interface AutomationsDashboardProps {
  /** Scope the dashboard to one factory's automations. */
  factoryId?: string;
  /** Render without the sub-page shell, for a page that supplies its own. */
  embedded?: boolean;
  /** Offers adding existing automations to the factory from the Add menu. */
  onAddExisting?: () => void;
}

export function AutomationsDashboard({
  factoryId,
  embedded = false,
  onAddExisting,
}: AutomationsDashboardProps) {
  const { t } = useTranslation("openhands");
  const interfaceCopy = getInterfaceCopy();
  // Admission is stable for the session; memo just keeps one identity.
  const dashboardSpec = useMemo(() => getDashboardSpec(), []);
  const subPageNav = useAutomationSubPageNav();
  // The manifest's dashboard surface is all-or-nothing, so either both are
  // present (dashboard mode) or neither is (today's plain list). An embedding
  // page supplies its own navigation, so it needs only the spec.
  const dashboard =
    dashboardSpec && (embedded || subPageNav) ? { spec: dashboardSpec } : null;
  const [searchQuery, setSearchQuery] = useState("");
  const [statusFilter, setStatusFilter] = useState<DashboardStatusValue>("all");
  const [triggerFilter, setTriggerFilter] =
    useState<DashboardTriggerValue>("all");
  const [createdByFilter, setCreatedByFilter] =
    useState<DashboardCreatedByValue>("all");
  const [tagFilter, setTagFilter] = useState<string | null>(null);
  const [sortValue, setSortValue] = useState<DashboardSortValue>(
    dashboardSpec?.sort.default ?? "last-run",
  );
  const [viewMode, setViewMode] = useState<AutomationViewMode>(() =>
    readStoredAutomationViewMode(),
  );
  const [groupBy, setGroupBy] = useState<AutomationGroupBy>(() =>
    readStoredAutomationGroupBy(),
  );
  const [showFactoryAutomations, setShowFactoryAutomations] = useState(false);
  const [draftLimit, setDraftLimit] = useState(PAGE_SIZE);
  const [deleteTarget, setDeleteTarget] = useState<{
    id: string;
    name: string;
  } | null>(null);
  const [deleteDraftTarget, setDeleteDraftTarget] =
    useState<AutomationDraftApiResponse | null>(null);
  const [changeFactoryTarget, setChangeFactoryTarget] =
    useState<Automation | null>(null);
  const { openEditor } = useOpenAutomationEditor();
  const { startSetup } = useStartAutomationSetup({ factoryId });
  const [importSpec, setImportSpec] = useState<AutomationSpec | null>(null);
  const [isImportOpen, setIsImportOpen] = useState(false);

  const active = useActiveBackend();
  const { navigate } = useNavigation();
  // Git Sync is org-level config, so its entry point requires
  // manage_automations (admins/owners) on every backend kind.
  const { canManage } = useAutomationPermissions();
  // Moving an automation between factories needs manage_automations, even for
  // the automation's owner.
  const creatorFilterUserId = useAutomationCreatorFilterUserId();
  // The owner (run-as identity) the server filters by; undefined while the
  // filter is hidden or set to "all".
  const serverRunAs =
    creatorFilterUserId !== null && createdByFilter !== "all"
      ? createdByFilter
      : undefined;
  // The Service accounts option follows the instance's service accounts flag,
  // like the run-as UI; the config is read only where the filter is shown.
  const { data: cloudConfig } = useCloudIntegrationsConfig({
    enabled: creatorFilterUserId !== null,
  });
  const canFilterByServiceAccount =
    cloudConfig?.isServiceAccountsEnabled === true;

  const {
    data: healthData,
    isLoading: isHealthLoading,
    refetch: refetchHealth,
  } = useAutomationHealth();

  const isBackendHealthy = healthData?.status === "ok";

  // Each factory's page lists its own automations, so the org-wide list leaves
  // them out until asked. Waiting for the factories switch to answer keeps the
  // first request from listing them, only to hide them a moment later.
  const { isLoading: isFactoriesLoading, isSupported: isFactoriesSupported } =
    useFactoriesSupported();
  const canChangeFactory = isFactoriesSupported && canManage;
  const canHideFactoryAutomations =
    factoryId === undefined && isFactoriesSupported;
  const hideFactoryAutomations =
    canHideFactoryAutomations && !showFactoryAutomations;

  // Only fetch automations if the backend is healthy
  const {
    data,
    isLoading,
    isError,
    refetch,
    hasNextPage,
    fetchNextPage,
    isFetching,
    isPlaceholderData,
  } = useAutomations({
    enabled: isBackendHealthy && !isFactoriesLoading,
    // The server filters by owner so pages and `total` cover only matches;
    // the client predicate in applyDashboardView stays as the fallback for
    // an automation service that ignores the param.
    runAs: serverRunAs,
    // Same for the tag: the server filters, the client predicate backs it up.
    tag: tagFilter ?? undefined,
    factoryId,
    inFactory: hideFactoryAutomations ? false : undefined,
  });
  // The org list above the filters: it still holds the automations the factory
  // switch hides, because the empty states below need to tell "no automations"
  // from "all of them are in factories". Creator and tag filters do not apply.
  const { data: orgData } = useAutomations({
    enabled: isBackendHealthy,
    factoryId,
  });
  const { data: tagCounts } = useAutomationTags({
    enabled: isBackendHealthy && dashboardSpec !== null,
  });
  const tagOptions = useMemo(
    () => (tagCounts ?? []).map((entry) => entry.tag),
    [tagCounts],
  );
  // Grouping by tag is offered where the tag filter is: only when the org has
  // tags. Grouping by owner is offered where the creator filter is: a team
  // workspace. Without either, a stored choice falls back to the status sections.
  const canGroupByTag = tagOptions.length > 0;
  const canGroupByOwner = creatorFilterUserId !== null;
  const groupByOptions = AUTOMATION_GROUP_BY_VALUES.filter(
    (value) =>
      value === "status" ||
      (value === "tag" && canGroupByTag) ||
      (value === "owner" && canGroupByOwner),
  );
  const canChooseGroupBy = groupByOptions.length > 1;
  const activeGroupBy = groupByOptions.includes(groupBy) ? groupBy : "status";
  const isGroupedByTag = activeGroupBy === "tag";
  const isGroupedByOwner = activeGroupBy === "owner";
  const {
    data: orgDraftsData,
    isLoading: isDraftsLoading,
    isError: isDraftsError,
    refetch: refetchDrafts,
  } = useAutomationDrafts({
    limit: draftLimit,
    offset: 0,
    enabled: isBackendHealthy && factoryId === undefined,
  });
  const draftsData = factoryId === undefined ? orgDraftsData : NO_SAVED_DRAFTS;
  // Testing a saved draft materializes a hidden DRAFT automation. The page
  // lists saved drafts in their own group and never lists these test
  // artifacts, so the groups, tiles, run summaries, and empty state all
  // leave them out.
  // A service that predates the in-factory filter lists the factory automations
  // anyway, so the page drops them as well.
  const listedAutomations = useMemo(
    () =>
      withoutDraftAutomations(data?.automations).filter(
        (a) => !hideFactoryAutomations || !a.factory_id,
      ),
    [data?.automations, hideFactoryAutomations],
  );
  const orgAutomations = useMemo(
    () => withoutDraftAutomations(orgData?.automations),
    [orgData?.automations],
  );
  // The overview tiles follow the factory switch so they agree with the list.
  const tileAutomations = useMemo(
    () =>
      orgAutomations.filter((a) => !hideFactoryAutomations || !a.factory_id),
    [orgAutomations, hideFactoryAutomations],
  );
  const runSummaryAutomations = useMemo(
    () => uniqueById([...orgAutomations, ...listedAutomations]),
    [orgAutomations, listedAutomations],
  );
  // One runs query per automation in either list — dashboard mode only.
  const runSummaries = useAutomationRunSummaries(runSummaryAutomations, {
    enabled: isBackendHealthy && dashboard !== null,
  });
  const { trackPrebuiltAutomationEnabled, trackAutomationExported } =
    useTracking();
  const toggleMutation = useToggleAutomation();
  const deleteMutation = useDeleteAutomation();
  const deleteDraftMutation = useDeleteAutomationDraft();
  const dispatchMutation = useDispatchAutomation();
  const dispatchDraftMutation = useDispatchAutomationDraft();
  const importMutation = useImportAutomation({ factoryId });

  const visible = useMemo(() => {
    if (!dashboardSpec) {
      return listedAutomations.filter((a) =>
        matchesAutomationSearch(a, searchQuery),
      );
    }
    return applyDashboardView(
      listedAutomations,
      {
        search: searchQuery,
        status: statusFilter,
        trigger: triggerFilter,
        // A null id (local backend, personal workspace, or /me loading)
        // leaves the creator filter inert, so a selection made on a team
        // workspace has no effect while the filter is hidden.
        createdBy: createdByFilter,
        currentUserId: creatorFilterUserId,
        tag: tagFilter,
        sort: sortValue,
      },
      runSummaries,
    );
  }, [
    listedAutomations,
    dashboardSpec,
    searchQuery,
    statusFilter,
    triggerFilter,
    createdByFilter,
    creatorFilterUserId,
    tagFilter,
    sortValue,
    runSummaries,
  ]);

  const visibleSavedDrafts = useMemo(
    () =>
      (draftsData?.drafts ?? []).filter((draft) =>
        matchesSavedDraftSearch(draft, searchQuery),
      ),
    [draftsData?.drafts, searchQuery],
  );
  const activeAutomations = useMemo(
    () => visible.filter((a) => a.enabled),
    [visible],
  );
  const inactive = useMemo(() => visible.filter((a) => !a.enabled), [visible]);
  const ownerSections = useOwnerSections(visible, {
    enabled: isGroupedByOwner,
  });
  const sections = useMemo(() => {
    if (isGroupedByOwner) return ownerSections;
    if (!isGroupedByTag) {
      return [
        {
          key: "active",
          title: t(I18nKey.AUTOMATIONS$ACTIVE),
          automations: activeAutomations,
        },
        {
          key: "inactive",
          title: t(I18nKey.AUTOMATIONS$INACTIVE),
          automations: inactive,
        },
      ];
    }
    const { tagged, untagged } = groupAutomationsByTag(visible);
    return [
      ...tagged.map(({ tag, automations }) => ({
        key: `tag:${tag}`,
        title: tag,
        automations,
      })),
      {
        key: "untagged",
        title: t(I18nKey.AUTOMATIONS$NO_TAGS),
        automations: untagged,
      },
    ];
  }, [
    isGroupedByOwner,
    ownerSections,
    isGroupedByTag,
    visible,
    activeAutomations,
    inactive,
    t,
  ]);

  const handleToggle = (id: string, currentEnabled: boolean) => {
    const willEnable = !currentEnabled;
    toggleMutation.mutate({ id, enabled: willEnable });
    if (willEnable) {
      const automation = data?.automations.find((a) => a.id === id);
      trackPrebuiltAutomationEnabled({
        automationId: id,
        automationName: automation?.name ?? id,
      });
    }
  };

  const handleRunNow = (id: string) => {
    dispatchMutation.mutate(id, {
      onSuccess: () => {
        displaySuccessToast(t(I18nKey.AUTOMATIONS$RUN_NOW_SUCCESS));
      },
      onError: (error) => {
        displayErrorToast(
          getApiErrorMessage(error, t(I18nKey.AUTOMATIONS$RUN_NOW_ERROR)),
        );
      },
    });
  };

  const handleResumeDraft = (draft: AutomationDraftApiResponse) => {
    initializeAutomationFormSession(
      PENDING_AUTOMATION_SETUP_ID,
      setupDraftFromServerDraft(draft),
    );
    navigate?.(`/automations/setup?draftId=${encodeURIComponent(draft.id)}`);
  };

  const handleTestDraft = (draft: AutomationDraftApiResponse) => {
    dispatchDraftMutation.mutate(draft.id, {
      onSuccess: () => {
        displaySuccessToast(t(I18nKey.AUTOMATION_SETUP$TEST_DISPATCHED));
      },
      onError: (error) => {
        displayErrorToast(
          getApiErrorMessage(error, t(I18nKey.AUTOMATIONS$RUN_NOW_ERROR)),
        );
      },
    });
  };

  const handleDeleteDraftRequest = (draft: AutomationDraftApiResponse) => {
    setDeleteDraftTarget(draft);
  };

  const handleDeleteRequest = (id: string) => {
    const automation = data?.automations.find((a) => a.id === id);
    if (automation) {
      setDeleteTarget({ id, name: automation.name });
    }
  };

  const handleChangeFactoryRequest = (id: string) => {
    const automation = data?.automations.find((a) => a.id === id);
    if (automation) setChangeFactoryTarget(automation);
  };

  const handleEditRequest = (id: string) => {
    const automation = data?.automations.find((a) => a.id === id);
    if (automation) openEditor(automation);
  };

  const handleExport = async (automation: Automation) => {
    let file: AutomationExportFile;
    try {
      // A script automation's file has to carry its bundle.
      file = automation.prompt
        ? serializeAutomation(automation)
        : serializeScriptAutomation(
            automation,
            await AutomationService.fetchTarballBytes(automation.id),
          );
    } catch (error) {
      displayErrorToast(getApiErrorMessage(error, t(I18nKey.ERROR$GENERIC)));
      return;
    }
    const contents = `${JSON.stringify(file, null, 2)}\n`;
    downloadBlob(
      new Blob([contents], { type: "application/json" }),
      getAutomationExportFilename(automation),
    );
    trackAutomationExported({ backendKind: active.backend.kind });
  };

  const handleImportFile = async (file: File) => {
    try {
      let parsed: unknown;
      try {
        parsed = JSON.parse(await file.text()) as unknown;
      } catch {
        displayErrorToast(t(I18nKey.AUTOMATIONS$IMPORT_INVALID_JSON));
        return;
      }
      setImportSpec(parseAutomationFile(parsed));
    } catch (error) {
      displayErrorToast(
        error instanceof Error ? error.message : t(I18nKey.ERROR$GENERIC),
      );
    }
  };

  const handleImportConfirm = () => {
    if (!importSpec) return;

    importMutation.mutate(
      { ...importSpec, enabled: false },
      {
        onSuccess: (created) => {
          setIsImportOpen(false);
          setImportSpec(null);
          displaySuccessToastWithLink(
            t(I18nKey.AUTOMATIONS$IMPORT_SUCCESS, { name: created.name }),
            t(I18nKey.AUTOMATIONS$IMPORT_VIEW),
            withFactoryContext(automationDetailPath(created.id), factoryId),
          );
        },
        onError: (error) => {
          displayErrorToast(
            error instanceof AutomationImportRunBudgetError
              ? t(I18nKey.AUTOMATIONS$IMPORT_RUN_BUDGET_UNSUPPORTED)
              : getApiErrorMessage(error, t(I18nKey.ERROR$GENERIC)),
          );
        },
      },
    );
  };

  const handleDeleteConfirm = () => {
    if (deleteTarget) {
      deleteMutation.mutate(deleteTarget.id);
      setDeleteTarget(null);
    }
  };

  const handleDeleteDraftConfirm = () => {
    if (!deleteDraftTarget) return;
    deleteDraftMutation.mutate(deleteDraftTarget.id, {
      onSuccess: () => {
        displaySuccessToast(t(I18nKey.AUTOMATION_SETUP$DRAFT_DELETED));
      },
      onError: (error) => {
        displayErrorToast(getApiErrorMessage(error, t(I18nKey.ERROR$GENERIC)));
      },
      onSettled: () => setDeleteDraftTarget(null),
    });
  };

  const deleteDraftName =
    deleteDraftTarget?.name ?? t(I18nKey.AUTOMATIONS$UNTITLED_DRAFT);

  const handleViewModeChange = useCallback((view: AutomationViewMode) => {
    setViewMode(view);
    writeStoredAutomationViewMode(view);
  }, []);

  const handleGroupByChange = useCallback((value: AutomationGroupBy) => {
    setGroupBy(value);
    writeStoredAutomationGroupBy(value);
  }, []);

  // Resets what filters to nothing: search and the dropdowns, never the sort.
  const handleClearFilters = () => {
    setSearchQuery("");
    setStatusFilter("all");
    setTriggerFilter("all");
    setCreatedByFilter("all");
    setTagFilter(null);
  };

  const overviewTiles = useMemo(() => {
    if (!dashboardSpec) return [];
    return dashboardSpec.overview.tiles.map((tile) => {
      const value = computeOverviewTile(
        tile.metric,
        tileAutomations,
        runSummaries,
      );
      const template =
        value.isZero && tile.zeroDetail ? tile.zeroDetail : tile.detail;
      return {
        key: tile.metric,
        label: tile.label,
        value: value.display,
        detail: interpolateValues(template, value.placeholderValues),
        Icon: MANIFEST_ICON_BY_SLUG[tile.icon],
      };
    });
  }, [dashboardSpec, tileAutomations, runSummaries]);

  const groupInsights = dashboard
    ? { spec: dashboard.spec.insights, byId: runSummaries }
    : undefined;

  // Dashboard mode wraps the page in the manifest's sub-page shell; without a
  // manifest the wrapper — like everything else — is exactly today's.
  const renderShell = (content: ReactNode) =>
    embedded ? (
      content
    ) : dashboard && subPageNav ? (
      <ManifestSubpageLayout
        heading={subPageNav.heading}
        navTestIdBase="automations-navbar"
        items={subPageNav.items}
      >
        {content}
      </ManifestSubpageLayout>
    ) : (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">{content}</div>
      </div>
    );

  // An owner or tag filter can empty the server list on its own; that case
  // belongs to the filtered empty state, which offers Clear filters.
  const isEveryAutomationInAFactory =
    hideFactoryAutomations &&
    serverRunAs === undefined &&
    tagFilter === null &&
    listedAutomations.length === 0 &&
    orgAutomations.some((a) => a.factory_id);
  const hasMoreDrafts = draftsData
    ? draftsData.total > draftsData.drafts.length
    : false;
  const hasMore = Boolean(hasNextPage || hasMoreDrafts);
  // A failed refetch or Load more keeps the loaded rows; Load more retries.
  const isListError = (isError && !data) || (isDraftsError && !draftsData);
  // Whether the org has any automations comes from the unfiltered list, so an
  // empty filtered response shows the filtered empty state with Clear filters.
  // The server total includes hidden DRAFT test automations; subtract the ones
  // loaded. Saved drafts keep the page out of the empty state, since their
  // group lists them.
  const orgDraftAutomationCount =
    (orgData?.automations.length ?? 0) - orgAutomations.length;
  const hasNoAutomations =
    !isListError &&
    orgData !== undefined &&
    orgData.total - orgDraftAutomationCount === 0 &&
    (draftsData?.total ?? 0) === 0;
  // The previous filter's rows stand in while the next page loads; when none
  // of them match, show loading rather than a no-match that is not final. An
  // empty org keeps its empty state instead.
  const isListLoading =
    !hasNoAutomations &&
    (isLoading ||
      isDraftsLoading ||
      (isPlaceholderData &&
        visible.length === 0 &&
        visibleSavedDrafts.length === 0));

  // Show loading state while checking health
  if (isHealthLoading) {
    return renderShell(
      <div>
        <h1 className="text-xl font-medium text-content">
          {interfaceCopy.listTitle}
        </h1>
        <p className="mt-1 text-sm text-muted">{interfaceCopy.listSubtitle}</p>
        <div className="mt-6 flex flex-col gap-3">
          {Array.from({ length: 3 }).map((_, i) => (
            <AutomationCardSkeleton key={`skeleton-${String(i)}`} />
          ))}
        </div>
      </div>,
    );
  }

  // Show backend not configured state if health check failed
  if (!isBackendHealthy) {
    return renderShell(
      <div>
        <h1 className="text-xl font-medium text-content">
          {interfaceCopy.listTitle}
        </h1>
        <p className="mt-1 text-sm text-muted">{interfaceCopy.listSubtitle}</p>
        <BackendNotConfigured onRetry={refetchHealth} />
      </div>,
    );
  }

  return renderShell(
    <>
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 flex-1 basis-64">
          <h1 className="text-xl font-semibold text-content">
            {interfaceCopy.listTitle}
          </h1>
          <p className="mt-1 text-sm text-muted">
            {interfaceCopy.listSubtitle}
          </p>
        </div>
        <div className="flex shrink-0 flex-wrap justify-end gap-2">
          {/* Git sync is org-level config, so a factory's view omits it. It
              follows manage_automations (admins/owners) on every backend kind,
              not the local-only edit gate. */}
          {factoryId === undefined && canManage && (
            <BrandButton
              type="button"
              variant="secondary"
              testId="automations-git-sync"
              className="whitespace-nowrap"
              onClick={() => navigate?.("/automations/git-sync")}
              startContent={<RefreshCw className="size-4" aria-hidden />}
            >
              {t(I18nKey.AUTOMATIONS$GIT_SYNC$NAV_BUTTON)}
            </BrandButton>
          )}
          {/* Putting an automation in a factory needs manage_automations. */}
          {(factoryId === undefined || canManage) && (
            <AddAutomationMenu
              onAdd={startSetup}
              onImport={() => setIsImportOpen(true)}
              onAddExisting={onAddExisting}
            />
          )}
        </div>
      </div>

      {/* Overview tiles — dashboard mode only */}
      {dashboard && (
        <ManifestOverviewTiles
          label={dashboard.spec.overview.label}
          tiles={overviewTiles}
        />
      )}

      {/* Search */}
      <div
        className={cn(
          "flex flex-wrap items-stretch gap-2",
          !dashboard && "mt-6",
        )}
      >
        <SearchInput
          value={searchQuery}
          onChange={setSearchQuery}
          // Beside the group-by control the search keeps a basis, so a narrow
          // row wraps its controls instead of squeezing the search to its icon.
          className={canChooseGroupBy ? "basis-40" : undefined}
        />
        {dashboard && (
          <AutomationsDashboardControls
            spec={dashboard.spec}
            status={statusFilter}
            trigger={triggerFilter}
            createdBy={createdByFilter}
            canFilterByCreator={creatorFilterUserId !== null}
            canFilterByServiceAccount={canFilterByServiceAccount}
            tag={tagFilter}
            tagOptions={tagOptions}
            sort={sortValue}
            onStatusChange={setStatusFilter}
            onTriggerChange={setTriggerFilter}
            onCreatedByChange={setCreatedByFilter}
            onTagChange={setTagFilter}
            onSortChange={setSortValue}
            factoryAutomations={
              canHideFactoryAutomations
                ? {
                    checked: showFactoryAutomations,
                    onChange: setShowFactoryAutomations,
                  }
                : undefined
            }
          />
        )}
        {canChooseGroupBy && (
          <EnumFilterDropdown
            testId="automations-group-by"
            value={activeGroupBy}
            onChange={handleGroupByChange}
            options={groupByOptions}
            labelKeyByValue={GROUP_BY_LABEL_KEYS}
            ariaLabel={t(I18nKey.AUTOMATIONS$GROUP_BY)}
            triggerClassName="h-9 py-0"
          />
        )}
        {canHideFactoryAutomations && !dashboard && (
          <ShowFactoryAutomationsToggle
            checked={showFactoryAutomations}
            onChange={setShowFactoryAutomations}
          />
        )}
        <AutomationViewToggle
          view={viewMode}
          onChange={handleViewModeChange}
          disabled={hasNoAutomations}
        />
      </div>

      {/* Content */}
      <div className={cn("flex flex-col gap-6", !dashboard && "mt-6")}>
        {isListLoading && (
          <div className="flex flex-col gap-3">
            {Array.from({ length: 3 }).map((_, i) => (
              <AutomationCardSkeleton key={`skeleton-${String(i)}`} />
            ))}
          </div>
        )}

        {isListError && !(isLoading || isDraftsLoading) && (
          <ErrorState
            onRetry={() => {
              void refetch();
              void refetchDrafts();
            }}
          />
        )}

        {hasNoAutomations &&
          (factoryId === undefined ? (
            <EmptyState />
          ) : (
            <FactoryAutomationsEmptyState />
          ))}

        {!isListLoading &&
          !isListError &&
          data &&
          draftsData &&
          !hasNoAutomations &&
          (dashboard &&
          visible.length === 0 &&
          visibleSavedDrafts.length === 0 &&
          !isEveryAutomationInAFactory ? (
            <AutomationsFilteredEmptyState onClear={handleClearFilters} />
          ) : (
            <>
              {isEveryAutomationInAFactory && (
                <p
                  data-testid="automations-all-in-factories"
                  className="text-sm text-muted"
                >
                  {t(I18nKey.AUTOMATIONS$FACTORY_AUTOMATIONS_HIDDEN)}
                </p>
              )}
              <SavedDraftsGroup
                drafts={visibleSavedDrafts}
                onResume={handleResumeDraft}
                onDelete={handleDeleteDraftRequest}
                onTest={handleTestDraft}
                resumingDraftId={null}
                deletingDraftId={
                  deleteDraftMutation.isPending
                    ? (deleteDraftMutation.variables ?? null)
                    : null
                }
                testingDraftId={
                  dispatchDraftMutation.isPending
                    ? (dispatchDraftMutation.variables ?? null)
                    : null
                }
              />
              {sections.map((section) => (
                <AutomationGroup
                  key={section.key}
                  title={section.title}
                  count={section.automations.length}
                  automations={section.automations}
                  view={viewMode}
                  onToggle={handleToggle}
                  onRunNow={handleRunNow}
                  runPendingId={
                    dispatchMutation.isPending
                      ? (dispatchMutation.variables ?? null)
                      : null
                  }
                  onDelete={handleDeleteRequest}
                  onExport={handleExport}
                  onEdit={handleEditRequest}
                  onChangeFactory={
                    canChangeFactory ? handleChangeFactoryRequest : undefined
                  }
                  insights={groupInsights}
                />
              ))}
            </>
          ))}

        {!isListLoading &&
          !isListError &&
          data &&
          draftsData &&
          !hasNoAutomations &&
          hasMore && (
            <button
              type="button"
              onClick={() => {
                if (hasNextPage) void fetchNextPage();
                if (hasMoreDrafts) {
                  setDraftLimit((prev) => prev + PAGE_SIZE);
                }
              }}
              disabled={isFetching || isDraftsLoading}
              className="self-center rounded-lg border border-border px-6 py-2 text-sm text-contrast hover:bg-surface-raised disabled:cursor-not-allowed disabled:opacity-50"
            >
              {t(I18nKey.AUTOMATIONS$LOAD_MORE)}
            </button>
          )}
      </div>

      {/* The launcher lives on the templates sub-page in dashboard mode */}
      {!dashboard && (
        <div className="mt-6">
          <RecommendedAutomationsLauncher query={searchQuery} />
        </div>
      )}

      {/* Delete confirmation modal */}
      <DeleteConfirmationModal
        automationName={deleteTarget?.name ?? ""}
        isOpen={deleteTarget !== null}
        onConfirm={handleDeleteConfirm}
        onCancel={() => setDeleteTarget(null)}
      />

      {changeFactoryTarget ? (
        <ChangeAutomationFactoryModal
          automation={changeFactoryTarget}
          onClose={() => setChangeFactoryTarget(null)}
        />
      ) : null}

      <DeleteConfirmationModal
        automationName={deleteDraftName}
        isOpen={deleteDraftTarget !== null}
        onConfirm={handleDeleteDraftConfirm}
        onCancel={() => setDeleteDraftTarget(null)}
        title={t(I18nKey.AUTOMATION_SETUP$DELETE_DRAFT_TITLE)}
        message={t(I18nKey.AUTOMATION_SETUP$DELETE_DRAFT_MESSAGE, {
          name: deleteDraftName,
        })}
        confirmLabel={t(I18nKey.AUTOMATION_SETUP$DELETE_DRAFT)}
        confirmTestId="automation-setup-draft-delete-confirm"
        isConfirming={deleteDraftMutation.isPending}
      />

      <ImportAutomationModal
        isOpen={isImportOpen}
        spec={importSpec}
        isImporting={importMutation.isPending}
        onClose={() => {
          setIsImportOpen(false);
          setImportSpec(null);
        }}
        onImport={handleImportConfirm}
        onFile={handleImportFile}
      />
    </>,
  );
}
