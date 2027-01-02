import { useTranslation } from "react-i18next";
import { ChevronDown, Lock, ShieldCheck } from "lucide-react";
import type { CyberDomain } from "#/api/cloud/cyber-service.api";
import { I18nKey } from "#/i18n/declaration";
import {
  composerChipDisabledClassName,
  composerChipLockedClassName,
  composerChipSelectedClassName,
} from "#/utils/form-control-classes";
import { cn } from "#/utils/utils";

interface CyberComposerActionsProps {
  /** The verified domains a test can be started for. */
  domains: CyberDomain[];
  selectedId: string | null;
  onSelect: (domainId: string) => void;
  disabled: boolean;
}

/**
 * The controls in Cyber's message box: which verified domain the test is for,
 * and a reminder that its checks are read-only. Without a verified domain
 * there is nothing to choose, and the box says why it is locked.
 */
export function CyberComposerActions({
  domains,
  selectedId,
  onSelect,
  disabled,
}: CyberComposerActionsProps) {
  const { t } = useTranslation("openhands");

  if (domains.length === 0) {
    return (
      <span
        data-testid="flavor-home-locked-hint"
        className={cn(composerChipDisabledClassName, "h-7")}
      >
        <Lock className="size-3.5 shrink-0" aria-hidden />
        {t(I18nKey.FLAVOR$CYBER_NO_VERIFIED_DOMAIN)}
      </span>
    );
  }

  return (
    <>
      <span className={cn(composerChipSelectedClassName, "relative h-7 pr-7")}>
        <ShieldCheck className="size-3.5 shrink-0" aria-hidden />
        <select
          data-testid="cyber-home-domain"
          aria-label={t(I18nKey.FLAVOR$CYBER_TEST_TARGET)}
          disabled={disabled}
          value={selectedId ?? ""}
          onChange={(event) => onSelect(event.target.value)}
          className="min-w-0 cursor-pointer appearance-none bg-transparent outline-none"
        >
          {domains.map((domain) => (
            <option key={domain.id} value={domain.id}>
              {domain.hostname}
            </option>
          ))}
        </select>
        <ChevronDown
          className="pointer-events-none absolute right-2 size-3.5"
          aria-hidden
        />
      </span>
      <span className={cn(composerChipLockedClassName, "h-7")}>
        <Lock className="size-3.5 shrink-0" aria-hidden />
        {t(I18nKey.FLAVOR$CYBER_READ_ONLY_CHECKS)}
      </span>
    </>
  );
}
