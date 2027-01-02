import React from "react";
import { useTranslation } from "react-i18next";
import {
  Check,
  Copy,
  Info,
  Play,
  RefreshCw,
  TriangleAlert,
} from "lucide-react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { OnboardingProgressBar } from "#/components/features/onboarding/onboarding-progress-bar";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsInput } from "#/components/features/settings/settings-input";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalBody } from "#/components/shared/modals/modal-body";
import {
  useAddCyberDomain,
  useCheckCyberDomain,
} from "#/hooks/mutation/use-cyber-domain-mutations";
import { getErrorStatus } from "#/hooks/query/use-settings";
import { I18nKey } from "#/i18n/declaration";
import { copyToClipboard } from "#/utils/copy-to-clipboard";
import {
  statusToneBannerClassName,
  type StatusTone,
} from "#/utils/status-tone-classes";
import { cn } from "#/utils/utils";

const STEPS = 2;
/** A reserved name, so the example can never be someone's real site. */
const HOSTNAME_EXAMPLE = "app.example.com";
/** How long "Copied" stays before the button reads "Copy" again. */
const COPIED_MS = 2000;

interface DomainVerifyModalProps {
  /** A domain that was added before; absent to add one first. */
  domain?: CyberDomain;
  /** Look the record up as soon as the dialog opens. */
  checkOnOpen?: boolean;
  onClose: () => void;
  onStartTest: (domain: CyberDomain) => void;
}

function Notice({
  tone,
  role,
  children,
}: {
  tone: StatusTone;
  role: "status" | "alert";
  children: React.ReactNode;
}) {
  const Icon = { success: Check, danger: TriangleAlert, info: Info }[
    tone === "warning" ? "info" : tone
  ];
  return (
    <p
      role={role}
      data-testid={`cyber-verify-notice-${tone}`}
      className={cn(
        "flex items-start gap-2 rounded-lg border px-3 py-2 text-sm",
        statusToneBannerClassName[tone],
      )}
    >
      <Icon className="mt-0.5 size-4 shrink-0" aria-hidden />
      <span className="min-w-0 break-words">{children}</span>
    </p>
  );
}

function RecordRow({ label, value }: { label: string; value: string }) {
  const { t } = useTranslation("openhands");
  const [copied, setCopied] = React.useState(false);

  React.useEffect(() => {
    if (!copied) return undefined;
    const timer = window.setTimeout(() => setCopied(false), COPIED_MS);
    return () => window.clearTimeout(timer);
  }, [copied]);

  return (
    <div className="flex items-center gap-3 px-4 py-3">
      <dt className="w-14 shrink-0 text-sm text-muted">{label}</dt>
      <dd className="min-w-0 flex-1 break-all font-mono text-xs text-foreground">
        {value}
      </dd>
      <BrandButton
        type="button"
        variant="secondary"
        className="shrink-0"
        startContent={<Copy className="size-3.5" aria-hidden />}
        onClick={async () => setCopied(await copyToClipboard(value))}
      >
        <span aria-live="polite">
          {t(copied ? I18nKey.CYBER$COPIED : I18nKey.CYBER$COPY)}
        </span>
      </BrandButton>
    </div>
  );
}

/**
 * Adds a domain and proves control of it, in two steps: the exact hostname,
 * then the DNS record to add and a button that looks it up. The user can
 * leave after either step and come back.
 */
export function DomainVerifyModal({
  domain: existing,
  checkOnOpen = false,
  onClose,
  onStartTest,
}: DomainVerifyModalProps) {
  const { t } = useTranslation("openhands");
  const addDomain = useAddCyberDomain();
  const checkDomain = useCheckCyberDomain();
  const [domain, setDomain] = React.useState(existing);
  const [hostname, setHostname] = React.useState("");
  const [addError, setAddError] = React.useState<I18nKey | null>(null);
  // What the last lookup in this dialog said; null before one was made.
  const [lookup, setLookup] = React.useState<
    "found" | "not_found" | "unavailable" | null
  >(existing?.status === "verified" ? "found" : null);

  const handleAdd = async () => {
    setAddError(null);
    try {
      setDomain(await addDomain.mutateAsync(hostname));
    } catch (error) {
      const status = getErrorStatus(error);
      if (status === 422) setAddError(I18nKey.CYBER$HOSTNAME_INVALID);
      else if (status === 409) setAddError(I18nKey.CYBER$HOSTNAME_EXISTS);
      else setAddError(I18nKey.CYBER$ACTION_FAILED);
    }
  };

  const { mutateAsync: check } = checkDomain;
  const handleCheck = React.useCallback(
    async (target: CyberDomain) => {
      try {
        const checked = await check(target.id);
        setDomain(checked);
        setLookup(checked.status === "verified" ? "found" : "not_found");
      } catch {
        setLookup("unavailable");
      }
    },
    [check],
  );

  const checkedOnOpen = React.useRef(false);
  React.useEffect(() => {
    if (!checkOnOpen || !existing || checkedOnOpen.current) return;
    checkedOnOpen.current = true;
    handleCheck(existing);
  }, [checkOnOpen, existing, handleCheck]);

  const step = domain ? 1 : 0;
  const isVerified = lookup === "found";

  return (
    <ModalBackdrop onClose={onClose}>
      <ModalBody
        width="lg"
        testID="cyber-domain-verify-modal"
        className="gap-4"
      >
        <div className="flex w-full items-center gap-3">
          <span className="shrink-0 text-xs text-muted">
            {t(I18nKey.CYBER$STEP_OF, { step: step + 1, total: STEPS })}
          </span>
          <OnboardingProgressBar currentStep={step} totalSteps={STEPS} />
        </div>

        {domain ? (
          <>
            <div className="flex w-full flex-col gap-1.5">
              <h2 className="text-lg font-semibold text-foreground">
                {t(I18nKey.CYBER$VERIFY_TITLE, { hostname: domain.hostname })}
              </h2>
              <p className="text-sm text-muted">
                {t(I18nKey.CYBER$VERIFY_BODY)}
              </p>
            </div>
            <dl className="w-full divide-y divide-border rounded-xl border border-border">
              <div className="flex items-center gap-3 px-4 py-3">
                <dt className="w-14 shrink-0 text-sm text-muted">
                  {t(I18nKey.CYBER$RECORD_TYPE)}
                </dt>
                <dd className="font-mono text-xs text-foreground">TXT</dd>
              </div>
              <RecordRow
                label={t(I18nKey.CYBER$RECORD_NAME)}
                value={domain.record_name}
              />
              <RecordRow
                label={t(I18nKey.CYBER$RECORD_VALUE)}
                value={domain.record_value}
              />
            </dl>

            <div className="w-full">
              {checkDomain.isPending ? (
                <Notice tone="info" role="status">
                  {t(I18nKey.CYBER$VERIFY_CHECKING)}
                </Notice>
              ) : null}
              {!checkDomain.isPending && lookup === null ? (
                <Notice tone="info" role="status">
                  {t(I18nKey.CYBER$VERIFY_WAIT_NOTE)}
                </Notice>
              ) : null}
              {!checkDomain.isPending && lookup === "not_found" ? (
                <Notice tone="danger" role="alert">
                  <strong className="font-semibold">
                    {t(I18nKey.CYBER$VERIFY_FAILED_TITLE)}
                  </strong>{" "}
                  {t(I18nKey.CYBER$VERIFY_FAILED_BODY, {
                    name: domain.record_name,
                  })}
                </Notice>
              ) : null}
              {!checkDomain.isPending && lookup === "unavailable" ? (
                <Notice tone="danger" role="alert">
                  {t(I18nKey.CYBER$VERIFY_UNAVAILABLE)}
                </Notice>
              ) : null}
              {!checkDomain.isPending && isVerified ? (
                <Notice tone="success" role="status">
                  <strong className="font-semibold">
                    {t(I18nKey.CYBER$VERIFY_DONE_TITLE, {
                      hostname: domain.hostname,
                    })}
                  </strong>{" "}
                  {t(I18nKey.CYBER$VERIFY_DONE_BODY)}
                </Notice>
              ) : null}
            </div>

            <div className="flex w-full flex-wrap justify-end gap-2">
              <BrandButton
                type="button"
                variant="secondary"
                testId="cyber-verify-close"
                onClick={onClose}
              >
                {t(isVerified ? I18nKey.HOME$DONE : I18nKey.CYBER$DO_LATER)}
              </BrandButton>
              {isVerified ? (
                <BrandButton
                  type="button"
                  variant="primary"
                  testId="cyber-verify-start-test"
                  startContent={<Play className="size-3.5" aria-hidden />}
                  onClick={() => onStartTest(domain)}
                >
                  {t(I18nKey.CYBER$START_SECURITY_TEST)}
                </BrandButton>
              ) : (
                <BrandButton
                  type="button"
                  variant="primary"
                  testId="cyber-verify-check"
                  isDisabled={checkDomain.isPending}
                  aria-busy={checkDomain.isPending}
                  startContent={
                    lookup === null ? undefined : (
                      <RefreshCw className="size-3.5" aria-hidden />
                    )
                  }
                  onClick={() => handleCheck(domain)}
                >
                  {checkDomain.isPending ? t(I18nKey.CYBER$CHECKING) : null}
                  {!checkDomain.isPending && lookup === null
                    ? t(I18nKey.CYBER$CHECK_RECORD)
                    : null}
                  {!checkDomain.isPending && lookup !== null
                    ? t(I18nKey.CYBER$CHECK_AGAIN)
                    : null}
                </BrandButton>
              )}
            </div>
          </>
        ) : (
          <form
            className="flex w-full flex-col gap-4"
            onSubmit={(event) => {
              event.preventDefault();
              handleAdd();
            }}
          >
            <div className="flex flex-col gap-1.5">
              <h2 className="text-lg font-semibold text-foreground">
                {t(I18nKey.FLAVOR$CYBER_ADD_DOMAIN)}
              </h2>
              <p className="text-sm text-muted">
                {t(I18nKey.CYBER$ADD_DOMAIN_BODY)}
              </p>
            </div>
            <SettingsInput
              testId="cyber-domain-hostname"
              type="text"
              label={t(I18nKey.CYBER$COLUMN_HOSTNAME)}
              placeholder={HOSTNAME_EXAMPLE}
              value={hostname}
              onChange={setHostname}
              hint={t(I18nKey.CYBER$HOSTNAME_HINT)}
              error={addError ? t(addError) : undefined}
            />
            <div className="flex w-full justify-end gap-2">
              <BrandButton type="button" variant="secondary" onClick={onClose}>
                {t(I18nKey.BUTTON$CANCEL)}
              </BrandButton>
              <BrandButton
                type="submit"
                variant="primary"
                testId="cyber-domain-continue"
                isDisabled={!hostname.trim() || addDomain.isPending}
              >
                {t(I18nKey.BUTTON$CONTINUE)}
              </BrandButton>
            </div>
          </form>
        )}
      </ModalBody>
    </ModalBackdrop>
  );
}
