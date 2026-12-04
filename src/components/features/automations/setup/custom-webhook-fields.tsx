import { useTranslation } from "react-i18next";
import type { CustomWebhookCreateResponse } from "#/api/automation-service/automation-service.api";
import { I18nKey } from "#/i18n/declaration";
import { CUSTOM_WEBHOOK_REQUIREMENTS } from "#/utils/automation-event-sources";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import { Field } from "./setup-field";

export type CustomWebhookSignatureScheme =
  "hmac_sha256_hex" | "standard_webhooks" | "slack_v0";

/** How a custom webhook source is registered, apart from its source name. */
export interface CustomWebhookSettings {
  name: string;
  eventKeyExpr: string;
  signatureHeader: string;
  signatureScheme: CustomWebhookSignatureScheme;
  webhookSecret: string;
}

export const DEFAULT_CUSTOM_WEBHOOK_EVENT_KEY_EXPR = "type";
export const DEFAULT_CUSTOM_WEBHOOK_SIGNATURE_HEADER = "X-Signature-256";
export const DEFAULT_CUSTOM_WEBHOOK_SIGNATURE_SCHEME: CustomWebhookSignatureScheme =
  "hmac_sha256_hex";

/**
 * Registration settings to start from: what a provider's events need when it
 * has requirements, the generic defaults otherwise.
 */
export function customWebhookDefaults(
  provider: string | undefined,
): CustomWebhookSettings {
  const required = provider ? CUSTOM_WEBHOOK_REQUIREMENTS[provider] : undefined;
  return {
    name: "",
    eventKeyExpr:
      required?.eventKeyExpr ?? DEFAULT_CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
    signatureHeader:
      required?.signatureHeader ?? DEFAULT_CUSTOM_WEBHOOK_SIGNATURE_HEADER,
    signatureScheme:
      required?.signatureScheme ?? DEFAULT_CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
    webhookSecret: "",
  };
}

/**
 * The registration settings for a custom webhook source and, once registered,
 * the URL (and any generated secret) to give the sending service. Shared by
 * the automation editor and template setup so a source is registered the same
 * way from either.
 */
export function CustomWebhookFields({
  value,
  onChange,
  registration,
}: {
  value: CustomWebhookSettings;
  /** Every setting is text; the scheme is one of its select's values. */
  onChange: (field: keyof CustomWebhookSettings, value: string) => void;
  registration: CustomWebhookCreateResponse | null;
}) {
  const { t } = useTranslation("openhands");
  return (
    <div className="mt-3 grid gap-3 md:grid-cols-2">
      <Field label={t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME)}>
        <input
          data-testid="automation-setup-custom-webhook-name"
          value={value.name}
          onChange={(event) => onChange("name", event.target.value)}
          className={formControlFieldClassName}
          placeholder={t(
            I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME_PLACEHOLDER,
          )}
        />
      </Field>
      <Field label={t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR)}>
        <input
          data-testid="automation-setup-custom-webhook-event-key-expr"
          value={value.eventKeyExpr}
          onChange={(event) => onChange("eventKeyExpr", event.target.value)}
          className={formControlFieldClassName}
        />
      </Field>
      <Field
        label={t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER)}
      >
        <input
          data-testid="automation-setup-custom-webhook-signature-header"
          value={value.signatureHeader}
          onChange={(event) => onChange("signatureHeader", event.target.value)}
          className={formControlFieldClassName}
        />
      </Field>
      <Field
        label={t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME)}
      >
        <select
          data-testid="automation-setup-custom-webhook-signature-scheme"
          value={value.signatureScheme}
          onChange={(event) => onChange("signatureScheme", event.target.value)}
          className={formControlFieldClassName}
        >
          <CustomWebhookSchemeOptions />
        </select>
      </Field>
      <div className="md:col-span-2">
        <Field
          label={t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SECRET)}
          suffix={t(I18nKey.COMMON$OPTIONAL)}
        >
          <input
            data-testid="automation-setup-custom-webhook-secret"
            type="password"
            value={value.webhookSecret}
            onChange={(event) => onChange("webhookSecret", event.target.value)}
            className={formControlFieldClassName}
            placeholder={t(
              I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SECRET_PLACEHOLDER,
            )}
          />
        </Field>
        <p className="mt-2 text-xs leading-5 text-muted">
          {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SECRET_HELP)}
        </p>
      </div>
      {registration && (
        <div className="md:col-span-2">
          <CustomWebhookResult registration={registration} />
        </div>
      )}
    </div>
  );
}

/** What a registration returned: the URL to give the sender, and any secret it generated. */
export function CustomWebhookResult({
  registration,
}: {
  registration: CustomWebhookCreateResponse;
}) {
  const { t } = useTranslation("openhands");
  return (
    <div
      data-testid="automation-setup-custom-webhook-result"
      className="rounded-lg border border-semantic-success/40 bg-semantic-success/10 p-3 text-xs leading-5 text-white"
    >
      <p className="font-medium">
        {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_CREATED)}
      </p>
      <p className="break-all">
        {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_URL, {
          url: registration.webhook_url,
        })}
      </p>
      {registration.webhook_secret && (
        <p className="break-all">
          {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_GENERATED_SECRET, {
            secret: registration.webhook_secret,
          })}
        </p>
      )}
    </div>
  );
}

/** The signature schemes a custom webhook source can verify, as select options. */
export function CustomWebhookSchemeOptions() {
  const { t } = useTranslation("openhands");
  return (
    <>
      <option value="hmac_sha256_hex">
        {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_HMAC)}
      </option>
      <option value="standard_webhooks">
        {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_STANDARD)}
      </option>
      <option value="slack_v0">
        {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_SLACK)}
      </option>
    </>
  );
}
