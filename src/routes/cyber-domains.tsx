import React from "react";
import { useTranslation } from "react-i18next";
import { Globe, Info, MoreVertical, Play, Plus, RefreshCw } from "lucide-react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { ErrorState } from "#/components/features/automations/error-state";
import { ContextMenuListItem } from "#/components/features/context-menu/context-menu-list-item";
import {
  DomainStatusBadge,
  useDomainMetaText,
  useLastCheckedText,
} from "#/components/features/cyber/domain-status";
import { DomainVerifyModal } from "#/components/features/cyber/domain-verify-modal";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ConfirmationModal } from "#/components/shared/modals/confirmation-modal";
import { useNavigation } from "#/context/navigation-context";
import { getActiveFlavor } from "#/flavors/registry";
import { useRemoveCyberDomain } from "#/hooks/mutation/use-cyber-domain-mutations";
import { useCyberDomains } from "#/hooks/query/use-cyber-domains";
import { useClickOutsideElement } from "#/hooks/use-click-outside-element";
import { I18nKey } from "#/i18n/declaration";
import { ContextMenu } from "#/ui/context-menu";
import { statusToneBannerClassName } from "#/utils/status-tone-classes";
import { asideFreeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import { cn } from "#/utils/utils";
import NotFoundRoute from "./not-found";

/** Where a security test of a domain is started: the home, with it chosen. */
export const newTestPath = (domain: CyberDomain) =>
  `/conversations?domain=${domain.id}`;

interface VerifyDialog {
  domain?: CyberDomain;
  checkOnOpen?: boolean;
}

function DomainRowMenu({
  domain,
  onRemove,
}: {
  domain: CyberDomain;
  onRemove: () => void;
}) {
  const { t } = useTranslation("openhands");
  const [isOpen, setIsOpen] = React.useState(false);
  const triggerRef = React.useRef<HTMLButtonElement>(null);
  const menuRef = useClickOutsideElement<HTMLUListElement>(
    () => setIsOpen(false),
    triggerRef,
  );

  return (
    <div className="relative">
      <button
        ref={triggerRef}
        type="button"
        data-testid="cyber-domain-menu"
        aria-label={t(I18nKey.CYBER$DOMAIN_MENU, { hostname: domain.hostname })}
        aria-haspopup="menu"
        aria-expanded={isOpen}
        className="flex size-7 cursor-pointer items-center justify-center rounded-md text-muted hover:bg-interactive-hover-low hover:text-contrast focus:outline-none focus-visible:ring-2 focus-visible:ring-focus/60"
        onClick={() => setIsOpen((open) => !open)}
      >
        <MoreVertical className="size-4" aria-hidden />
      </button>
      {isOpen ? (
        <ContextMenu ref={menuRef} position="bottom" alignment="right">
          <ContextMenuListItem
            testId="cyber-domain-remove"
            onClick={() => {
              setIsOpen(false);
              onRemove();
            }}
          >
            {t(I18nKey.CYBER$REMOVE_DOMAIN)}
          </ContextMenuListItem>
        </ContextMenu>
      ) : null}
    </div>
  );
}

function CyberDomainsPage() {
  const { t } = useTranslation("openhands");
  const { navigate } = useNavigation();
  const { data, isLoading, isError, refetch } = useCyberDomains();
  const removeDomain = useRemoveCyberDomain();
  const lastCheckedText = useLastCheckedText();
  const metaText = useDomainMetaText();
  const [dialog, setDialog] = React.useState<VerifyDialog | null>(null);
  const [removing, setRemoving] = React.useState<CyberDomain | null>(null);

  const domains = data?.items ?? [];
  const addButton = (
    <BrandButton
      type="button"
      variant="primary"
      testId="cyber-add-domain"
      startContent={<Plus className="size-4" aria-hidden />}
      onClick={() => setDialog({})}
    >
      {t(I18nKey.FLAVOR$CYBER_ADD_DOMAIN)}
    </BrandButton>
  );

  const rowAction = (domain: CyberDomain) => {
    if (domain.status === "verified")
      return (
        <BrandButton
          type="button"
          variant="primary"
          testId="cyber-domain-start-test"
          startContent={<Play className="size-3.5" aria-hidden />}
          onClick={() => navigate(newTestPath(domain))}
        >
          {t(I18nKey.CYBER$START_TEST)}
        </BrandButton>
      );
    if (domain.status === "pending")
      return (
        <BrandButton
          type="button"
          variant="secondary"
          testId="cyber-domain-finish"
          onClick={() => setDialog({ domain })}
        >
          {t(I18nKey.CYBER$FINISH_VERIFYING)}
        </BrandButton>
      );
    return (
      <BrandButton
        type="button"
        variant="secondary"
        testId="cyber-domain-check-again"
        startContent={<RefreshCw className="size-3.5" aria-hidden />}
        onClick={() => setDialog({ domain, checkOnOpen: true })}
      >
        {t(I18nKey.CYBER$CHECK_AGAIN)}
      </BrandButton>
    );
  };

  let body: React.ReactNode;
  if (isLoading) {
    body = (
      <div
        data-testid="cyber-domains-loading"
        className="skeleton-stagger flex flex-col gap-3"
        aria-busy
      >
        {[0, 1, 2].map((row) => (
          <div key={row} className="skeleton h-14 rounded-xl" />
        ))}
      </div>
    );
  } else if (isError) {
    body = (
      <ErrorState
        title={`${t(I18nKey.CYBER$DOMAINS_LOAD_ERROR_TITLE)}. ${t(I18nKey.CYBER$LOAD_ERROR_BODY)}`}
        onRetry={() => refetch()}
      />
    );
  } else if (domains.length === 0) {
    body = (
      <div
        data-testid="cyber-domains-empty"
        className="flex flex-col items-center gap-3 rounded-xl border border-border px-6 py-16 text-center"
      >
        <span className="flex size-10 items-center justify-center rounded-lg bg-tertiary text-muted">
          <Globe className="size-5" aria-hidden />
        </span>
        <h2 className="text-base font-semibold text-foreground">
          {t(I18nKey.CYBER$DOMAINS_EMPTY_TITLE)}
        </h2>
        <p className="max-w-md text-sm text-muted">
          {t(I18nKey.CYBER$DOMAINS_EMPTY_BODY)}
        </p>
        {addButton}
      </div>
    );
  } else {
    body = (
      <>
        <div className="overflow-x-auto rounded-xl border border-border">
          <table className="w-full min-w-150 text-left text-sm">
            <thead className="text-xs text-muted">
              <tr>
                <th scope="col" className="px-4 py-3 font-normal">
                  {t(I18nKey.CYBER$COLUMN_HOSTNAME)}
                </th>
                <th scope="col" className="px-4 py-3 font-normal">
                  {t(I18nKey.CYBER$COLUMN_STATUS)}
                </th>
                <th scope="col" className="px-4 py-3 font-normal">
                  {t(I18nKey.CYBER$COLUMN_LAST_CHECKED)}
                </th>
                <td />
              </tr>
            </thead>
            <tbody>
              {domains.map((domain) => (
                <tr
                  key={domain.id}
                  data-testid="cyber-domain-row"
                  className="border-t border-border"
                >
                  <th scope="row" className="px-4 py-3 font-normal">
                    <span className="block font-semibold text-foreground">
                      {domain.hostname}
                    </span>
                    <span className="block text-xs text-muted">
                      {metaText(domain)}
                    </span>
                  </th>
                  <td className="px-4 py-3">
                    <DomainStatusBadge status={domain.status} />
                  </td>
                  <td className="px-4 py-3 whitespace-nowrap text-muted">
                    {lastCheckedText(domain)}
                  </td>
                  <td className="px-4 py-3">
                    <div className="flex items-center justify-end gap-2">
                      {rowAction(domain)}
                      <DomainRowMenu
                        domain={domain}
                        onRemove={() => setRemoving(domain)}
                      />
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p
          className={cn(
            "flex items-start gap-2 rounded-lg border px-3 py-2 text-sm",
            statusToneBannerClassName.info,
          )}
        >
          <Info className="mt-0.5 size-4 shrink-0" aria-hidden />
          {t(I18nKey.CYBER$DOMAINS_NOTE)}
        </p>
      </>
    );
  }

  return (
    <div data-testid="cyber-domains-page" className="flex h-full">
      <main className={asideFreeMainScrollClassName}>
        <div className="mx-auto flex w-full min-w-0 max-w-260 flex-col gap-6">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1 basis-64 space-y-1">
              <h1 className="text-xl font-semibold leading-6 text-foreground">
                {t(I18nKey.FLAVOR$CYBER_DOMAINS)}
              </h1>
              <p className="text-sm text-muted">
                {t(I18nKey.CYBER$DOMAINS_SUBTITLE)}
              </p>
            </div>
            {domains.length > 0 ? addButton : null}
          </div>
          {body}
        </div>
      </main>

      {dialog ? (
        <DomainVerifyModal
          domain={dialog.domain}
          checkOnOpen={dialog.checkOnOpen}
          onClose={() => setDialog(null)}
          onStartTest={(domain) => navigate(newTestPath(domain))}
        />
      ) : null}
      {removing ? (
        <ConfirmationModal
          text={t(I18nKey.CYBER$REMOVE_DOMAIN_TITLE, {
            hostname: removing.hostname,
          })}
          confirmText={t(I18nKey.CYBER$REMOVE_DOMAIN)}
          isDestructive
          isConfirming={removeDomain.isPending}
          onCancel={() => setRemoving(null)}
          onConfirm={() =>
            removeDomain.mutate(removing.id, {
              onSettled: () => setRemoving(null),
            })
          }
        >
          <p className="text-sm text-muted">
            {t(I18nKey.CYBER$REMOVE_DOMAIN_BODY)}
          </p>
        </ConfirmationModal>
      ) : null}
    </div>
  );
}

/** The Domains page exists in Cyber only; every other mount has no such page. */
export default function CyberDomainsRoute() {
  return getActiveFlavor()?.id === "cyber" ? (
    <CyberDomainsPage />
  ) : (
    <NotFoundRoute />
  );
}
