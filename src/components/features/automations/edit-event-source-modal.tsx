import type { FormEvent } from "react";
import { useTranslation } from "react-i18next";
import type {
  CustomWebhook,
  CustomWebhookUpdateRequest,
} from "#/api/automation-service/automation-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { ModalBackdrop } from "#/components/shared/modals/modal-backdrop";
import {
  MODAL_MAX_WIDTH_VIEWPORT,
  modalWidthClassName,
} from "#/components/shared/modals/modal-body";
import { I18nKey } from "#/i18n/declaration";
import { cn } from "#/utils/utils";

const TEXT_FIELDS = [
  {
    name: "name",
    label: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME,
    maxLength: 255,
  },
  {
    name: "event_key_expr",
    label: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
    maxLength: 500,
  },
  {
    name: "signature_header",
    label: I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER,
    maxLength: 100,
  },
] as const;

export function EditEventSourceModal({
  source,
  error,
  isSaving,
  onCancel,
  onSave,
}: {
  source: CustomWebhook;
  error: string | null;
  isSaving: boolean;
  onCancel: () => void;
  onSave: (patch: CustomWebhookUpdateRequest) => void;
}) {
  const { t } = useTranslation("openhands");
  const title = t(I18nKey.AUTOMATIONS$EVENTS$EDIT_TITLE);

  function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const data = new FormData(event.currentTarget);
    const patch: CustomWebhookUpdateRequest = {};
    for (const { name } of TEXT_FIELDS) {
      const value = String(data.get(name) ?? "");
      if (value.trim() !== source[name].trim()) patch[name] = value.trim();
    }
    const enabled = data.has("enabled");
    if (enabled !== source.enabled) patch.enabled = enabled;
    onSave(patch);
  }

  return (
    <ModalBackdrop onClose={onCancel} aria-label={title}>
      <form
        onSubmit={submit}
        aria-busy={isSaving}
        className={cn(
          "max-h-dvh overflow-y-auto rounded-xl border border-border bg-surface p-6",
          modalWidthClassName("md"),
          MODAL_MAX_WIDTH_VIEWPORT,
        )}
      >
        <h2 className="text-lg font-semibold text-content">{title}</h2>
        <fieldset disabled={isSaving} className="mt-4 flex flex-col gap-4">
          {TEXT_FIELDS.map(({ name, label, maxLength }) => (
            <label key={name} className="flex flex-col gap-1 text-sm">
              {t(label)}
              <input
                name={name}
                defaultValue={source[name]}
                required
                pattern=".*\S.*"
                maxLength={maxLength}
                className="rounded border border-border p-2"
              />
            </label>
          ))}
          <dl className="min-w-0 space-y-1 text-sm">
            <dt className="text-muted">
              {t(I18nKey.AUTOMATIONS$EVENTS$SOURCE)}
            </dt>
            <dd>
              <code>{source.source}</code>
            </dd>
            <dt className="text-muted">
              {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_URL)}
            </dt>
            <dd className="break-all">
              <code>{source.webhook_url}</code>
            </dd>
          </dl>
          <label className="flex items-center gap-2 text-sm">
            <input
              type="checkbox"
              name="enabled"
              defaultChecked={source.enabled}
            />
            {t(I18nKey.AUTOMATIONS$EVENTS$ENABLED)}
          </label>
        </fieldset>
        {error && (
          <p role="alert" className="mt-4 text-sm text-status-error">
            {error}
          </p>
        )}
        <div className="mt-6 flex justify-end gap-3">
          <BrandButton
            type="button"
            variant="secondary"
            onClick={onCancel}
            isDisabled={isSaving}
          >
            {t(I18nKey.BUTTON$CANCEL)}
          </BrandButton>
          <BrandButton type="submit" variant="primary" isDisabled={isSaving}>
            {t(I18nKey.BUTTON$SAVE)}
          </BrandButton>
        </div>
      </form>
    </ModalBackdrop>
  );
}
