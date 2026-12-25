import { useMemo, useState, type ReactNode } from "react";
import {
  FileText,
  LayoutDashboard,
  Pencil,
  ScrollText,
  Trash2,
} from "lucide-react";
import { useTranslation } from "react-i18next";
import { useParams } from "react-router";
import { useNavigation } from "#/context/navigation-context";
import AutomationsIcon from "#/icons/automations.svg?react";
import { I18nKey } from "#/i18n/declaration";
import { AutomationsDashboard } from "#/components/features/automations/dashboard/automations-dashboard";
import { AutomationCardSkeleton } from "#/components/features/automations/automation-card-skeleton";
import { DeleteConfirmationModal } from "#/components/features/automations/delete-confirmation-modal";
import { ErrorState } from "#/components/features/automations/error-state";
import {
  ManifestSubpageLayout,
  type SubPageNavItem,
} from "#/components/features/manifest/manifest-subpage-layout";
import { KebabMenu } from "#/components/features/automations/kebab-menu";
import { AddAutomationsModal } from "#/components/features/factories/add-automations-modal";
import { FactoryCardPicker } from "#/components/features/factories/factory-card-picker";
import { factoryCardsFor } from "#/components/features/factories/factory-cards";
import { FactoryNameModal } from "#/components/features/factories/factory-name-modal";
import { FactoryRunOverview } from "#/components/features/factories/factory-run-overview";
import { BrandButton } from "#/components/features/settings/brand-button";
import { BackNavButton } from "#/components/shared/buttons/back-nav-button";
import { MarkdownRenderer } from "#/components/features/markdown/markdown-renderer";
import { WorklogPanel } from "#/components/features/factories/worklog/worklog-panel";
import {
  FACTORIES_PATH,
  factoryDescriptionPath,
  factoryOverviewPath,
  factoryPath,
  factoryWorklogsPath,
} from "#/constants/factories";
import {
  useDeleteFactory,
  useFactory,
  useFactoriesSupported,
  useFactoryDashboardsSupported,
  useFactoryMetricCardReadsSupported,
  useFactoryPageCardOptionsSupported,
  useRenameFactory,
} from "#/hooks/query/use-factories";
import { useWorklogsSupported } from "#/hooks/query/use-worklogs";
import { useFactoryLayout } from "#/hooks/use-factory-layout";
import { useAutomationPermissions } from "#/hooks/use-automation-permissions";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { getErrorStatus } from "#/hooks/query/use-settings";
import { hasAutomationInterface } from "#/manifests/automation-interface";

/** Factories are served by the automation service, so they need its interface. */
export function requireAutomationInterface() {
  if (!hasAutomationInterface()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }
  return null;
}

export type FactorySection =
  "overview" | "automations" | "worklogs" | "description";

/**
 * A factory's page: the sub-page navigation around one section. The routes
 * render this rather than each other, because React Router wraps a route
 * module's default export and drops any props passed to it.
 */
export function FactoryPage({
  section = "automations",
}: {
  section?: FactorySection;
}) {
  const { t } = useTranslation("openhands");
  const { factoryId = "" } = useParams();
  const { canManage, isLoading: isPermissionsLoading } =
    useAutomationPermissions();
  const { navigate } = useNavigation();
  const renameFactory = useRenameFactory();
  const deleteFactory = useDeleteFactory();
  const [isAddAutomationsOpen, setIsAddAutomationsOpen] = useState(false);
  const [isRenameOpen, setIsRenameOpen] = useState(false);
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const { isLoading: isCapabilitiesLoading, isSupported } =
    useFactoriesSupported();
  const {
    data: factory,
    isLoading: isFactoryLoading,
    isError,
    error,
    refetch,
  } = useFactory(factoryId, { enabled: isSupported });

  const { isLoading: isWorklogsLoading, isSupported: isWorklogsSupported } =
    useWorklogsSupported();

  const { isLoading: isDashboardsLoading, isSupported: isDashboardsSupported } =
    useFactoryDashboardsSupported();
  const {
    isLoading: isMetricCardReadsLoading,
    isSupported: isMetricCardReadsSupported,
  } = useFactoryMetricCardReadsSupported();
  const { isSupported: savesCardOptions } =
    useFactoryPageCardOptionsSupported();
  const cardsCatalog = useMemo(
    () =>
      factoryCardsFor(factory, {
        includeInstalledMetricCards: isMetricCardReadsSupported,
        savesCardOptions,
      }),
    [factory, isMetricCardReadsSupported, savesCardOptions],
  );
  const layout = useFactoryLayout(factoryId, cardsCatalog, {
    enabled: isSupported && isDashboardsSupported && section === "overview",
  });

  const hasDescription = Boolean(factory?.description?.trim());

  const navItems = useMemo<SubPageNavItem[]>(
    () => [
      ...(isDashboardsSupported
        ? [
            {
              to: factoryOverviewPath(factoryId),
              label: t(I18nKey.CONVERSATION$OVERVIEW),
              Icon: LayoutDashboard,
              testId: "factory-navigation-overview",
            },
          ]
        : []),
      ...(hasDescription
        ? [
            {
              to: factoryDescriptionPath(factoryId),
              label: t(I18nKey.FACTORIES$DESCRIPTION_NAV),
              Icon: FileText,
              testId: "factory-navigation-description",
            },
          ]
        : []),
      {
        to: factoryPath(factoryId),
        label: t(I18nKey.FACTORIES$AUTOMATIONS_NAV),
        Icon: AutomationsIcon,
        testId: "factory-navigation-automations",
      },
      ...(isWorklogsSupported
        ? [
            {
              to: factoryWorklogsPath(factoryId),
              label: t(I18nKey.WORKLOGS$NAV_LABEL),
              Icon: ScrollText,
              testId: "factory-navigation-worklogs",
            },
          ]
        : []),
    ],
    [factoryId, hasDescription, isDashboardsSupported, isWorklogsSupported, t],
  );

  const backLink = (
    <BackNavButton to={FACTORIES_PATH} testId="factory-back-link">
      {t(I18nKey.FACTORIES$BACK)}
    </BackNavButton>
  );

  const renderPlain = (content: ReactNode) => (
    <div className="min-h-full">
      <div className="p-6 max-w-4xl mx-auto flex flex-col gap-6">
        {backLink}
        {content}
      </div>
    </div>
  );

  if (
    isCapabilitiesLoading ||
    (isSupported && isFactoryLoading) ||
    (section === "overview" &&
      (isDashboardsLoading ||
        isMetricCardReadsLoading ||
        (isDashboardsSupported && layout.isLoading))) ||
    (section === "worklogs" && isWorklogsLoading)
  ) {
    return renderPlain(<AutomationCardSkeleton />);
  }
  if (!isSupported) {
    return renderPlain(
      <p data-testid="factories-unsupported" className="text-sm text-muted">
        {t(I18nKey.FACTORIES$UNSUPPORTED)}
      </p>,
    );
  }
  if (isError && getErrorStatus(error) === 404) {
    return renderPlain(
      <p data-testid="factory-not-found" className="text-sm text-muted">
        {t(I18nKey.FACTORIES$NOT_FOUND)}
      </p>,
    );
  }
  if (isError || !factory) {
    return renderPlain(
      <ErrorState
        title={t(I18nKey.FACTORIES$LOAD_ERROR)}
        onRetry={() => void refetch()}
      />,
    );
  }

  const handleDelete = () =>
    deleteFactory.mutate(factory.id, {
      onSuccess: () => navigate?.(FACTORIES_PATH),
      onError: (error) => {
        setIsDeleteOpen(false);
        displayErrorToast(
          getApiErrorMessage(error, t(I18nKey.FACTORIES$DELETE_ERROR)),
        );
      },
    });

  const renderSection = () => {
    if (section === "overview") {
      if (!isDashboardsSupported) {
        return (
          <p data-testid="overview-unsupported" className="text-sm text-muted">
            {t(I18nKey.FACTORIES$OVERVIEW_UNSUPPORTED)}
          </p>
        );
      }
      return layout.isError ? (
        <ErrorState
          title={t(I18nKey.FACTORIES$LAYOUT_LOAD_ERROR)}
          onRetry={layout.retry}
        />
      ) : (
        <FactoryRunOverview
          cardsCatalog={cardsCatalog}
          factoryId={factory.id}
          layout={layout}
        />
      );
    }
    if (section === "description") {
      return hasDescription ? (
        <div
          data-testid="factory-description"
          className="min-w-0 text-sm text-contrast"
        >
          <MarkdownRenderer includeStandard includeHeadings inPageLinks>
            {factory.description ?? ""}
          </MarkdownRenderer>
        </div>
      ) : (
        <p data-testid="factory-no-description" className="text-sm text-muted">
          {t(I18nKey.FACTORIES$NO_DESCRIPTION)}
        </p>
      );
    }
    if (section === "worklogs") {
      return isWorklogsSupported ? (
        <WorklogPanel factoryId={factory.id} />
      ) : (
        <p data-testid="worklogs-unsupported" className="text-sm text-muted">
          {t(I18nKey.WORKLOGS$UNSUPPORTED)}
        </p>
      );
    }
    return (
      <AutomationsDashboard
        factoryId={factory.id}
        embedded
        onAddExisting={
          canManage ? () => setIsAddAutomationsOpen(true) : undefined
        }
      />
    );
  };

  return (
    <ManifestSubpageLayout
      heading={factory.name}
      navTestIdBase="factory-navbar"
      items={navItems}
      aside={
        layout.isEditing ? (
          <FactoryCardPicker cardsCatalog={cardsCatalog} layout={layout} />
        ) : undefined
      }
    >
      {layout.isEditing ? (
        <div className="flex flex-wrap items-start justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold text-contrast">
              {t(I18nKey.FACTORIES$EDIT_LAYOUT)}
            </h1>
            <p className="mt-1 text-sm text-muted">
              {t(
                layout.savesSamples
                  ? I18nKey.FACTORIES$EDIT_LAYOUT_HINT_CARD_OPTIONS_SAMPLES
                  : layout.savesCardOptions
                    ? I18nKey.FACTORIES$EDIT_LAYOUT_HINT_CARD_OPTIONS
                    : layout.savesDisplay
                      ? I18nKey.FACTORIES$EDIT_LAYOUT_HINT_WITH_DISPLAY
                      : I18nKey.FACTORIES$EDIT_LAYOUT_HINT,
              )}
            </p>
            {layout.hasConflict && (
              <p
                role="alert"
                data-testid="factory-layout-conflict"
                className="mt-2 flex flex-wrap items-center gap-2 text-sm text-status-error"
              >
                {t(I18nKey.FACTORIES$LAYOUT_CONFLICT)}
                <BrandButton
                  type="button"
                  variant="secondary"
                  onClick={layout.loadLatest}
                >
                  {t(I18nKey.FACTORIES$LAYOUT_LOAD_LATEST)}
                </BrandButton>
              </p>
            )}
          </div>
          <div className="flex items-center gap-2">
            <BrandButton
              type="button"
              variant="secondary"
              onClick={layout.reset}
              className="border-transparent bg-transparent text-muted dark:border-transparent"
            >
              {t(I18nKey.FACTORIES$RESET_LAYOUT)}
            </BrandButton>
            <BrandButton
              type="button"
              variant="secondary"
              onClick={layout.cancel}
            >
              {t(I18nKey.BUTTON$CANCEL)}
            </BrandButton>
            <BrandButton
              type="button"
              variant="primary"
              isDisabled={layout.isSaving}
              onClick={() =>
                layout.save((saveError) =>
                  displayErrorToast(
                    getApiErrorMessage(
                      saveError,
                      t(I18nKey.FACTORIES$LAYOUT_SAVE_ERROR),
                    ),
                  ),
                )
              }
            >
              {t(I18nKey.BUTTON$SAVE)}
            </BrandButton>
          </div>
        </div>
      ) : (
        <div className="flex flex-wrap items-center justify-between gap-2">
          {backLink}
          {canManage && !isPermissionsLoading && (
            <div
              data-testid="factory-actions"
              className="flex items-center gap-2"
            >
              {section === "overview" &&
                isDashboardsSupported &&
                layout.canEdit && (
                  <BrandButton
                    type="button"
                    variant="secondary"
                    onClick={layout.edit}
                    startContent={<Pencil className="size-4" aria-hidden />}
                  >
                    {t(I18nKey.FACTORIES$EDIT_LAYOUT)}
                  </BrandButton>
                )}
              <KebabMenu
                items={[
                  {
                    label: t(I18nKey.FACTORIES$RENAME),
                    icon: <Pencil className="size-4" aria-hidden />,
                    onClick: () => setIsRenameOpen(true),
                  },
                  {
                    label: t(I18nKey.AUTOMATIONS$DELETE),
                    icon: <Trash2 className="size-4" aria-hidden />,
                    onClick: () => setIsDeleteOpen(true),
                  },
                ]}
              />
            </div>
          )}
        </div>
      )}
      <AddAutomationsModal
        factory={factory}
        isOpen={isAddAutomationsOpen}
        onClose={() => setIsAddAutomationsOpen(false)}
      />
      <FactoryNameModal
        isOpen={isRenameOpen}
        title={t(I18nKey.FACTORIES$RENAME_TITLE)}
        submitLabel={t(I18nKey.FACTORIES$RENAME)}
        initialName={factory.name}
        isPending={renameFactory.isPending}
        onSubmit={(name) =>
          renameFactory.mutate(
            { id: factory.id, name },
            {
              onSuccess: () => setIsRenameOpen(false),
              onError: (error) =>
                displayErrorToast(
                  getApiErrorMessage(error, t(I18nKey.FACTORIES$RENAME_ERROR)),
                ),
            },
          )
        }
        onCancel={() => setIsRenameOpen(false)}
      />
      <DeleteConfirmationModal
        automationName={factory.name}
        isOpen={isDeleteOpen}
        title={t(I18nKey.FACTORIES$DELETE_TITLE)}
        message={t(
          isWorklogsSupported
            ? I18nKey.FACTORIES$DELETE_CONFIRM_WORKLOGS_MESSAGE
            : I18nKey.FACTORIES$DELETE_CONFIRM_MESSAGE,
          { name: factory.name },
        )}
        confirmTestId="factory-delete-confirm"
        isConfirming={deleteFactory.isPending}
        onConfirm={handleDelete}
        onCancel={() => setIsDeleteOpen(false)}
      />
      {renderSection()}
    </ManifestSubpageLayout>
  );
}
