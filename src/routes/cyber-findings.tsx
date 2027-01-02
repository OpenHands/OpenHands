import { useTranslation } from "react-i18next";
import { List } from "lucide-react";
import { ErrorState } from "#/components/features/automations/error-state";
import { FindingsList } from "#/components/features/cyber/findings-list";
import { getActiveFlavor } from "#/flavors/registry";
import { useSetCyberFindingStatus } from "#/hooks/mutation/use-cyber-run-mutations";
import { useCyberFindings } from "#/hooks/query/use-cyber-run";
import { I18nKey } from "#/i18n/declaration";
import { asideFreeMainScrollClassName } from "#/utils/settings-like-page-layout-classes";
import NotFoundRoute from "./not-found";

/** Every finding of the organization's security tests, most serious first. */
function CyberFindingsPage() {
  const { t } = useTranslation("openhands");
  const { data, isLoading, isError, refetch } = useCyberFindings();
  const setStatus = useSetCyberFindingStatus();
  const findings = data?.items ?? [];

  let body;
  if (isLoading) {
    body = (
      <div
        data-testid="cyber-findings-loading"
        className="skeleton-stagger flex flex-col gap-3"
        aria-busy
      >
        {[0, 1, 2, 3].map((row) => (
          <div key={row} className="skeleton h-12 rounded-xl" />
        ))}
      </div>
    );
  } else if (isError) {
    body = (
      <ErrorState
        title={`${t(I18nKey.CYBER$FINDINGS_LOAD_ERROR_TITLE)}. ${t(I18nKey.CYBER$FINDINGS_LOAD_ERROR_BODY)}`}
        onRetry={() => refetch()}
      />
    );
  } else if (findings.length === 0) {
    body = (
      <div
        data-testid="cyber-findings-empty"
        className="flex flex-col items-center gap-3 rounded-xl border border-border px-6 py-16 text-center"
      >
        <span className="flex size-10 items-center justify-center rounded-lg bg-tertiary text-muted">
          <List className="size-5" aria-hidden />
        </span>
        <h2 className="text-base font-semibold text-foreground">
          {t(I18nKey.CYBER$FINDINGS_EMPTY_TITLE)}
        </h2>
        <p className="max-w-md text-sm text-muted">
          {t(I18nKey.CYBER$FINDINGS_EMPTY_BODY)}
        </p>
      </div>
    );
  } else {
    body = (
      <div className="rounded-xl border border-border">
        <FindingsList
          findings={findings}
          onSetStatus={(finding, status) =>
            setStatus.mutate({ finding, status })
          }
        />
      </div>
    );
  }

  return (
    <div data-testid="cyber-findings-page" className="flex h-full">
      <main className={asideFreeMainScrollClassName}>
        <div className="mx-auto flex w-full min-w-0 max-w-260 flex-col gap-6">
          <div className="space-y-1">
            <h1 className="text-xl font-semibold leading-6 text-foreground">
              {t(I18nKey.FLAVOR$CYBER_FINDINGS)}
            </h1>
            <p className="text-sm text-muted">
              {t(I18nKey.CYBER$FINDINGS_PAGE_SUBTITLE)}
            </p>
          </div>
          {body}
        </div>
      </main>
    </div>
  );
}

/** The Findings page exists in Cyber only; every other mount has no such page. */
export default function CyberFindingsRoute() {
  return getActiveFlavor()?.id === "cyber" ? (
    <CyberFindingsPage />
  ) : (
    <NotFoundRoute />
  );
}
