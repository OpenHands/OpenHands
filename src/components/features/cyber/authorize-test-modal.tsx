import React from "react";
import { useTranslation } from "react-i18next";
import { Play, ShieldCheck } from "lucide-react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import { ModalBody } from "#/components/shared/modals/modal-body";
import { I18nKey } from "#/i18n/declaration";

interface AuthorizeTestModalProps {
  domain: CyberDomain;
  isConfirming: boolean;
  /** Set when recording the confirmation failed. */
  hasFailed: boolean;
  onConfirm: () => void;
  onCancel: () => void;
}

/**
 * Before the first security test of a domain: what the test does and does
 * not do, and the person's confirmation that they may test it. Both boxes
 * must be ticked. The server records who confirmed, when, and for which
 * hostname.
 */
export function AuthorizeTestModal({
  domain,
  isConfirming,
  hasFailed,
  onConfirm,
  onCancel,
}: AuthorizeTestModalProps) {
  const { t } = useTranslation("openhands");
  const [owns, setOwns] = React.useState(false);
  const [understands, setUnderstands] = React.useState(false);
  const { hostname } = domain;

  return (
    <ModalBackdrop
      onClose={isConfirming ? undefined : onCancel}
      closeOnEscape={!isConfirming}
    >
      <ModalBody width="lg" testID="cyber-authorize-modal" className="gap-4">
        <div className="flex w-full flex-col gap-1.5">
          <h2 className="text-lg font-semibold text-foreground">
            {t(I18nKey.CYBER$AUTHORIZE_TITLE, { hostname })}
          </h2>
          <p className="text-sm text-muted">
            {t(I18nKey.CYBER$AUTHORIZE_BODY)}
          </p>
        </div>

        <div className="flex w-full flex-col gap-2 rounded-xl border border-border p-4">
          <h3 className="flex items-center gap-2 text-sm font-semibold text-foreground">
            <ShieldCheck className="size-4 shrink-0" aria-hidden />
            {t(I18nKey.CYBER$AUTHORIZE_WHAT)}
          </h3>
          <ul className="list-disc space-y-1 pl-5 text-sm text-muted">
            <li>{t(I18nKey.CYBER$AUTHORIZE_POINT_SCOPE, { hostname })}</li>
            <li>{t(I18nKey.CYBER$AUTHORIZE_POINT_READ_ONLY)}</li>
            <li>{t(I18nKey.CYBER$AUTHORIZE_POINT_PACE)}</li>
          </ul>
        </div>

        <label className="flex w-full cursor-pointer items-start gap-2 text-sm text-foreground">
          <input
            type="checkbox"
            data-testid="cyber-authorize-own"
            className="mt-0.5 size-4 shrink-0 accent-primary"
            checked={owns}
            onChange={(event) => setOwns(event.target.checked)}
          />
          {t(I18nKey.CYBER$AUTHORIZE_OWN, { hostname })}
        </label>
        <label className="flex w-full cursor-pointer items-start gap-2 text-sm text-foreground">
          <input
            type="checkbox"
            data-testid="cyber-authorize-recorded"
            className="mt-0.5 size-4 shrink-0 accent-primary"
            checked={understands}
            onChange={(event) => setUnderstands(event.target.checked)}
          />
          {t(I18nKey.CYBER$AUTHORIZE_RECORDED)}
        </label>

        {hasFailed ? (
          <p role="alert" className="w-full text-sm text-danger">
            {t(I18nKey.CYBER$ACTION_FAILED)}
          </p>
        ) : null}

        <div className="flex w-full flex-wrap justify-end gap-2">
          <BrandButton
            type="button"
            variant="secondary"
            isDisabled={isConfirming}
            onClick={onCancel}
          >
            {t(I18nKey.BUTTON$CANCEL)}
          </BrandButton>
          <BrandButton
            type="button"
            variant="primary"
            testId="cyber-authorize-confirm"
            isDisabled={!owns || !understands || isConfirming}
            aria-busy={isConfirming}
            startContent={<Play className="size-3.5" aria-hidden />}
            onClick={onConfirm}
          >
            {t(I18nKey.CYBER$AUTHORIZE_CONFIRM)}
          </BrandButton>
        </div>
      </ModalBody>
    </ModalBackdrop>
  );
}
