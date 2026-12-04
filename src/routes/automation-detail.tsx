import { useRef, useState } from "react";
import { useParams, useSearchParams } from "react-router";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";
import {
  displaySuccessToast,
  displayErrorToast,
} from "#/utils/custom-toast-handlers";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { getErrorStatus } from "#/hooks/query/use-settings";
import { useAutomationDetail } from "#/hooks/query/use-automation-detail";
import {
  useToggleAutomation,
  useDeleteAutomation,
  useDispatchAutomation,
  useUpdateAutomationKeepAlive,
  useChangeRunAs,
  useResetAutomationSandbox,
} from "#/hooks/query/use-automations";
import {
  useServiceAccountRunAsEnabled,
  useServiceAccounts,
} from "#/hooks/query/use-service-accounts";
import { useAutomationHealth } from "#/hooks/query/use-automation-health";
import { useCloudOrgMember } from "#/hooks/query/use-cloud-org-member";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { useNavigation } from "#/context/navigation-context";
import { factoryPath, withFactoryContext } from "#/constants/factories";
import { useFactory, useFactoriesSupported } from "#/hooks/query/use-factories";
import { useFactoryContext } from "#/hooks/use-factory-context";
import {
  automationDetailPath,
  automationListPath,
  hasAutomationInterface,
} from "#/manifests/automation-interface";
import { DetailHeader } from "#/components/features/automations/detail/detail-header";
import { AutomationTagsEditor } from "#/components/features/automations/detail/automation-tags-editor";
import { DisabledReasonBanner } from "#/components/features/automations/detail/disabled-reason-banner";
import { DescriptionSection } from "#/components/features/automations/detail/description-section";
import { TriggerSection } from "#/components/features/automations/detail/trigger-section";
import { ActionSection } from "#/components/features/automations/detail/action-section";
import { SettingsSection } from "#/components/features/automations/detail/settings-section";
import { KvStoreModal } from "#/components/features/automations/detail/kv-store-modal";
import { SectionConnector } from "#/components/features/automations/detail/section-connector";
import { ActivityLogSection } from "#/components/features/automations/detail/activity-log-section";
import { DetailSkeleton } from "#/components/features/automations/detail/detail-skeleton";
import { NotFoundState } from "#/components/features/automations/detail/not-found-state";
import { ErrorState } from "#/components/features/automations/error-state";
import { BackendNotConfigured } from "#/components/features/automations/backend-not-configured";
import { DeleteConfirmationModal } from "#/components/features/automations/delete-confirmation-modal";
import { ChangeAutomationFactoryModal } from "#/components/features/automations/change-automation-factory-modal";
import { ChangeRunAsModal } from "#/components/features/automations/change-run-as-modal";
import { useOpenAutomationEditor } from "#/hooks/use-open-automation-editor";
import { useTracking } from "#/hooks/use-tracking";
import { useAutomationAccess } from "#/hooks/use-automation-access";
import {
  useAutomationPermissions,
  useIsAutomationOwner,
} from "#/hooks/use-automation-permissions";
import AutomationService from "#/api/automation-service/automation-service.api";
import type {
  Automation,
  AutomationExportFile,
  ChangeRunAsRequest,
} from "#/types/automation";
import { isDraftAutomation, isKeepAliveForced } from "#/utils/automation-state";
import { getAutomationTemplateOverview } from "#/utils/automation-catalog";
import { buildAutomationFlowDiagram } from "#/utils/automation-flow-diagram";
import {
  getAutomationExportFilename,
  serializeAutomation,
  serializeScriptAutomation,
} from "#/utils/automation-export";
import { downloadBlob } from "#/utils/utils";
import { AUTOMATION_KV_FEATURE } from "#/constants/automation-kv";
import { useDeploymentCapabilities } from "#/hooks/query/use-manifest-capabilities";

/**
 * Placeholder automation used to keep `useIsAutomationOwner` hooked before
 * the real automation has loaded (rules-of-hooks). Its `user_id` won't match
 * any real user, so the owner check safely returns `false` while loading.
 */
const nullAutomation: Automation = {
  id: "",
  name: "",
  prompt: null,
  trigger: { type: "cron" },
  enabled: false,
  created_at: "",
  updated_at: "",
};

/**
 * The page renders the interface manifest's copy, so without an admitted
 * manifest there is nothing to render: a 404, which the layout's error
 * boundary renders.
 */
export const clientLoader = () => {
  if (!hasAutomationInterface()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }
  return null;
};

export default function AutomationDetail() {
  const { t } = useTranslation("openhands");
  const { automationId } = useParams();
  const [searchParams] = useSearchParams();
  const highlightedRunId = searchParams.get("run");
  const { navigate } = useNavigation();
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [showChangeRunAsModal, setShowChangeRunAsModal] = useState(false);
  const [showResetSandboxModal, setShowResetSandboxModal] = useState(false);
  const [showChangeFactoryModal, setShowChangeFactoryModal] = useState(false);
  const [showKvModal, setShowKvModal] = useState(false);
  const { data: capabilities } = useDeploymentCapabilities();
  const hasKvStore = capabilities?.features.includes(AUTOMATION_KV_FEATURE);
  const { openEditor } = useOpenAutomationEditor();
  const factoryContext = useFactoryContext();
  const backPath = factoryContext
    ? factoryPath(factoryContext)
    : automationListPath();

  const {
    data: healthData,
    isLoading: isHealthLoading,
    refetch: refetchHealth,
  } = useAutomationHealth();

  const isBackendHealthy = healthData?.status === "ok";

  // The automationId in the URL belongs to whichever backend was active
  // when the page first mounted. If the user switches backends, the id
  // is meaningless under the new backend — disable the query so we
  // don't fire a request that the backend selector's redirect will
  // immediately navigate away from anyway.
  const active = useActiveBackend();
  const mountedBackendId = useRef(active.backend.id);
  const backendChanged = mountedBackendId.current !== active.backend.id;

  // Only fetch automation details if the backend is healthy and hasn't changed
  const {
    data: automation,
    isLoading,
    isError,
    error,
    refetch,
  } = useAutomationDetail({
    id: automationId ?? "",
    enabled: isBackendHealthy && !backendChanged,
  });

  const { trackPrebuiltAutomationEnabled, trackAutomationExported } =
    useTracking();
  const toggleMutation = useToggleAutomation();
  const deleteMutation = useDeleteAutomation();
  const dispatchMutation = useDispatchAutomation();
  const keepAliveMutation = useUpdateAutomationKeepAlive();
  const changeRunAsMutation = useChangeRunAs();
  const resetSandboxMutation = useResetAutomationSandbox();
  const { isSupported: isFactoriesSupported } = useFactoriesSupported();
  const factoryQuery = useFactory(automation?.factory_id ?? "", {
    enabled: isFactoriesSupported,
  });
  // Change Runs As and the service-account name need the service account list,
  // which only managers on a cloud team workspace with the capability can read.
  const serviceAccountRunAsEnabled = useServiceAccountRunAsEnabled();
  const serviceAccountsQuery = useServiceAccounts();
  // Permission hooks must run before any early return (rules-of-hooks). The
  // owner check is a no-op while the automation hasn't loaded yet.
  const { canManage, canEdit, canToggle } = useAutomationAccess(
    automation ?? nullAutomation,
  );
  const isOwner = useIsAutomationOwner(automation ?? nullAutomation);
  const { canManage: hasManagePermission } = useAutomationPermissions();
  // Member lookup for the person on the page: the run-as identity of an
  // automation that runs as a person, or the creator of one that runs as a
  // service account (not an org member, so it has no member lookup).
  // Disabled until the automation has loaded, and on non-cloud backends.
  const runsAsService = automation?.run_as_kind === "service";
  const personId = runsAsService
    ? automation?.created_by_user_id
    : automation?.user_id;
  const personQuery = useCloudOrgMember(personId);

  const is404 = isError && getErrorStatus(error) === 404;

  // Show loading state while checking health
  if (isHealthLoading) {
    return (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">
          <DetailSkeleton />
        </div>
      </div>
    );
  }

  // Show backend not configured state if health check failed
  if (!isBackendHealthy) {
    return (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">
          <BackendNotConfigured onRetry={refetchHealth} />
        </div>
      </div>
    );
  }

  if (isLoading) {
    return (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">
          <DetailSkeleton />
        </div>
      </div>
    );
  }

  if (is404) {
    return (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">
          <NotFoundState />
        </div>
      </div>
    );
  }

  if (isError || !automation) {
    return (
      <div className="min-h-full">
        <div className="p-6 max-w-4xl mx-auto">
          <ErrorState onRetry={() => refetch()} />
        </div>
      </div>
    );
  }

  const handleToggle = () => {
    const willEnable = !automation.enabled;
    toggleMutation.mutate({ id: automation.id, enabled: willEnable });
    if (willEnable) {
      trackPrebuiltAutomationEnabled({
        automationId: automation.id,
        automationName: automation.name,
      });
    }
  };

  const handleDelete = () => {
    deleteMutation.mutate(automation.id, {
      onSuccess: () => {
        navigate?.(backPath);
      },
    });
  };

  const handleRunNow = () => {
    dispatchMutation.mutate(automation.id, {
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

  const handleToggleKeepAlive = () => {
    const keepAlive = automation.keep_alive !== true;
    keepAliveMutation.mutate(
      { id: automation.id, keepAlive },
      {
        onSuccess: () => {
          displaySuccessToast(
            t(
              keepAlive
                ? I18nKey.AUTOMATIONS$KEEP_SANDBOX_ALIVE_ON_SUCCESS
                : I18nKey.AUTOMATIONS$KEEP_SANDBOX_ALIVE_OFF_SUCCESS,
            ),
          );
        },
      },
    );
  };

  // The page's factory context follows the automation.
  const handleFactoryChanged = (nextFactoryId: string | null) => {
    navigate?.(
      withFactoryContext(automationDetailPath(automation.id), nextFactoryId),
      { replace: true },
    );
  };

  const handleChangeRunAs = (body: ChangeRunAsRequest) => {
    changeRunAsMutation.mutate(
      { id: automation.id, body },
      {
        onSuccess: () => {
          setShowChangeRunAsModal(false);
          displaySuccessToast(t(I18nKey.AUTOMATIONS$CHANGE_RUN_AS_SUCCESS));
        },
        onError: (error) => {
          displayErrorToast(
            getApiErrorMessage(
              error,
              t(I18nKey.AUTOMATIONS$CHANGE_RUN_AS_ERROR),
            ),
          );
        },
      },
    );
  };

  const handleResetSandbox = () => {
    resetSandboxMutation.mutate(
      { id: automation.id },
      {
        onSuccess: () => {
          setShowResetSandboxModal(false);
          displaySuccessToast(t(I18nKey.AUTOMATIONS$RESET_SANDBOX_SUCCESS));
        },
        onError: (error) => {
          displayErrorToast(
            getApiErrorMessage(
              error,
              t(I18nKey.AUTOMATIONS$RESET_SANDBOX_ERROR),
            ),
          );
        },
      },
    );
  };

  const handleExport = async () => {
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

  // The service mints run credentials for `automation.user_id`. Cloud only:
  // show the person's email once resolved, fall back to the raw user id when
  // the lookup fails (they left the org, or an app-server without
  // GET /members/{user_id}), nothing while loading.
  let person: string | null = null;
  if (active.backend.kind === "cloud" && personId) {
    person = personQuery.data?.email ?? (personQuery.isError ? personId : null);
  }
  const isDraft = isDraftAutomation(automation);
  // Without its own description, an automation shows what the template it
  // was created from says about it.
  const templateOverview = automation.description
    ? null
    : getAutomationTemplateOverview(automation);
  // `keep_alive` only matters on cloud, where each run gets its own sandbox.
  // An automation service that does not return it would reject it in a PATCH.
  // Changing it is an edit, so it follows canEdit.
  // The service refuses it for an automation whose runs reuse a sandbox.
  const reusesSandbox = automation.sandbox_policy === "reuse";
  const canToggleKeepAlive =
    active.backend.kind === "cloud" &&
    canEdit &&
    !isDraft &&
    automation.keep_alive !== undefined &&
    !isKeepAliveForced(automation) &&
    !reusesSandbox;
  // Resetting discards what earlier runs left in the sandbox, so it follows
  // canEdit like the policy itself.
  const canResetSandbox =
    active.backend.kind === "cloud" && canEdit && !isDraft && reusesSandbox;
  // An automation that runs as a service account shows the account's name
  // from the enterprise service account list (managers only). A manager falls
  // back to the raw id when the list is unavailable. A member sees a generic
  // label, never the id.
  const serviceAccountName = runsAsService
    ? (serviceAccountsQuery.data?.find(
        (account) => account.id === automation.user_id,
      )?.name ??
      (hasManagePermission
        ? automation.user_id
        : t(I18nKey.AUTOMATIONS$SERVICE_ACCOUNT_LABEL)))
    : null;
  const runsAs = runsAsService ? serviceAccountName : person;
  const createdBy = runsAsService ? person : null;
  const canChangeRunAs = serviceAccountRunAsEnabled && !isDraft;
  // A factory change needs manage_automations, even for the owner.
  const canChangeFactory =
    isFactoriesSupported && hasManagePermission && !isDraft;
  const canEditTags = canEdit && !isDraft;

  return (
    <div className="flex h-full min-h-0 flex-col overflow-hidden bg-canvas-base">
      <DetailHeader
        automation={automation}
        onToggle={handleToggle}
        onToggleKeepAlive={
          canToggleKeepAlive ? handleToggleKeepAlive : undefined
        }
        isKeepAlivePending={keepAliveMutation.isPending}
        onResetSandbox={
          canResetSandbox ? () => setShowResetSandboxModal(true) : undefined
        }
        backTo={backPath}
        onEdit={() => openEditor(automation)}
        onDelete={() => setShowDeleteModal(true)}
        onChangeFactory={
          canChangeFactory ? () => setShowChangeFactoryModal(true) : undefined
        }
        onChangeRunAs={
          canChangeRunAs ? () => setShowChangeRunAsModal(true) : undefined
        }
        onViewKvStore={hasKvStore ? () => setShowKvModal(true) : undefined}
        onExport={handleExport}
        onDownloadTarball={() =>
          AutomationService.downloadTarball(automation.id, automation.name)
        }
        onRunNow={handleRunNow}
        isRunningNow={dispatchMutation.isPending}
        canManage={canManage}
        canEdit={canEdit}
        canToggle={canToggle}
      />
      <div className="automation-setup-scroll-gutter custom-scrollbar-always min-h-0 flex-1 overflow-y-auto px-5 py-5">
        <div className="automation-setup-content mx-auto flex flex-col gap-4">
          {canEditTags || automation.tags?.length ? (
            <AutomationTagsEditor
              automation={automation}
              canEdit={canEditTags}
            />
          ) : null}
          <DisabledReasonBanner automation={automation} />
          {/* Own description, else the template's, else a diagram built
              from the automation's settings, so every automation has one. */}
          {automation.description ? (
            <DescriptionSection description={automation.description} />
          ) : templateOverview ? (
            <DescriptionSection
              description={templateOverview.description}
              diagram={
                templateOverview.diagram ??
                buildAutomationFlowDiagram(automation, t)
              }
            />
          ) : (
            <DescriptionSection
              title={t(I18nKey.AUTOMATIONS$DETAIL$HOW_IT_RUNS)}
              diagram={buildAutomationFlowDiagram(automation, t)}
            />
          )}
          {/* Same order as the setup form: what starts it, what it does,
              how it runs, then what it has done. */}
          <div className="flex flex-col">
            <TriggerSection automation={automation} />
            <SectionConnector />
            <ActionSection automation={automation} />
          </div>
          <SettingsSection
            automation={automation}
            runsAs={runsAs}
            runsAsServiceAccount={runsAsService}
            createdBy={createdBy}
            factory={
              isFactoriesSupported
                ? {
                    id: automation.factory_id ?? null,
                    name: factoryQuery.data?.name,
                    isLoading: factoryQuery.isLoading,
                    onChange: canChangeFactory
                      ? () => setShowChangeFactoryModal(true)
                      : undefined,
                  }
                : undefined
            }
          />
          <ActivityLogSection
            automation={automation}
            highlightedRunId={highlightedRunId}
          />
          {showChangeFactoryModal ? (
            <ChangeAutomationFactoryModal
              automation={automation}
              onClose={() => setShowChangeFactoryModal(false)}
              onChanged={handleFactoryChanged}
            />
          ) : null}
          <ChangeRunAsModal
            automationName={automation.name}
            isOpen={showChangeRunAsModal}
            serviceAccounts={serviceAccountsQuery.data ?? []}
            currentRunAsId={automation.user_id}
            canChangeToSelf={!isOwner}
            isLoading={serviceAccountsQuery.isLoading}
            isError={serviceAccountsQuery.isError}
            isPending={changeRunAsMutation.isPending}
            onConfirm={handleChangeRunAs}
            onCancel={() => setShowChangeRunAsModal(false)}
          />
          {showKvModal ? (
            <KvStoreModal
              automationId={automation.id}
              canEdit={canManage}
              onClose={() => setShowKvModal(false)}
            />
          ) : null}
          <DeleteConfirmationModal
            automationName={automation.name}
            isOpen={showDeleteModal}
            onConfirm={handleDelete}
            onCancel={() => setShowDeleteModal(false)}
          />
          <DeleteConfirmationModal
            automationName={automation.name}
            isOpen={showResetSandboxModal}
            title={t(I18nKey.AUTOMATIONS$RESET_SANDBOX_CONFIRM_TITLE)}
            message={t(I18nKey.AUTOMATIONS$RESET_SANDBOX_CONFIRM_MESSAGE)}
            confirmLabel={t(I18nKey.AUTOMATIONS$RESET_SANDBOX)}
            confirmTestId="automation-reset-sandbox-confirm"
            isConfirming={resetSandboxMutation.isPending}
            onConfirm={handleResetSandbox}
            onCancel={() => setShowResetSandboxModal(false)}
          />
        </div>
      </div>
    </div>
  );
}
