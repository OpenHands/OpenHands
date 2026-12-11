import { useId } from "react";
import { useTranslation } from "react-i18next";
import { I18nKey } from "#/i18n/declaration";

interface GitLabRelayOptInProps {
  useRelay: boolean;
  allowPush: boolean;
  disabled?: boolean;
  /**
   * The relay choice was refused or no longer holds. Sending stops until the
   * user unchecks (launch direct) or re-checks (retry through the relay).
   */
  invalid?: boolean;
  onUseRelayChange: (value: boolean) => void;
  onAllowPushChange: (value: boolean) => void;
}

/**
 * Opt-in controls for launching a private GitLab repository through the
 * organization's GitLab relay. Off by default; when on, access is read-only
 * unless "Allow push" is also checked.
 */
export function GitLabRelayOptIn({
  useRelay,
  allowPush,
  disabled = false,
  invalid = false,
  onUseRelayChange,
  onAllowPushChange,
}: GitLabRelayOptInProps) {
  const { t } = useTranslation("openhands");
  const descriptionId = useId();

  return (
    <fieldset
      data-testid="gitlab-relay-opt-in"
      className="flex flex-col gap-2 text-sm text-white"
      disabled={disabled}
    >
      <label className="flex cursor-pointer items-center gap-2">
        <input
          type="checkbox"
          data-testid="gitlab-relay-use-checkbox"
          aria-describedby={descriptionId}
          checked={useRelay}
          onChange={(event) => onUseRelayChange(event.target.checked)}
        />
        {t(I18nKey.HOME$GITLAB_RELAY_USE)}
      </label>
      <p id={descriptionId} className="text-xs text-muted">
        {t(I18nKey.HOME$GITLAB_RELAY_DESCRIPTION)}
      </p>
      {useRelay && invalid && (
        <p
          role="alert"
          data-testid="gitlab-relay-invalid"
          className="text-xs text-danger"
        >
          {t(I18nKey.HOME$GITLAB_RELAY_SELECTION_INVALID)}
        </p>
      )}
      {useRelay && (
        <label className="flex cursor-pointer items-center gap-2 pl-6">
          <input
            type="checkbox"
            data-testid="gitlab-relay-allow-push-checkbox"
            checked={allowPush}
            onChange={(event) => onAllowPushChange(event.target.checked)}
          />
          {t(I18nKey.HOME$GITLAB_RELAY_ALLOW_PUSH)}
        </label>
      )}
    </fieldset>
  );
}
