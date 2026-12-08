import { useTranslation } from "react-i18next";
import type { CustomWebhookCreateResponse } from "#/api/automation-service/automation-service.api";
import {
  CustomWebhookResult,
  CustomWebhookSchemeOptions,
} from "#/components/features/automations/setup/custom-webhook-fields";
import { Field } from "#/components/features/automations/setup/setup-field";
import { I18nKey } from "#/i18n/declaration";
import type { CustomWebhookRequirements } from "#/utils/automation-event-sources";
import { formControlFieldClassName } from "#/utils/form-control-classes";
import type { TemplateSetupState } from "./use-template-setup";

function FieldNote({ children }: { children: string }) {
  return <p className="text-xs leading-5 text-muted">{children}</p>;
}

/**
 * Registering a custom webhook source for a provider the service has no
 * built-in source for, written around that provider: what to do in it, the
 * one value only the user has (its signing token), and why each prefilled
 * setting is what it is. Nothing here names the provider to the service; the
 * URL the provider is given and the token it signs with are what make the
 * source carry its events, so the panel says so.
 */
export function TemplateWebhookRegistration({
  setup,
  source,
  providerLabel,
  requirements,
  eventKey,
  eventsLabel,
  defaultName,
  registration,
}: {
  setup: TemplateSetupState;
  source: string;
  providerLabel: string;
  requirements: CustomWebhookRequirements;
  eventKey: string;
  eventsLabel: string;
  defaultName: string;
  registration: CustomWebhookCreateResponse | null;
}) {
  const { t } = useTranslation("openhands");
  const settings = setup.webhookSettings;
  const provider = { provider: providerLabel };
  const connectStep = t(I18nKey.TEMPLATE_SETUP$WEBHOOK_STEP_CONNECT, {
    ...provider,
    events: eventsLabel,
  });

  return (
    <section
      data-testid="template-webhook-registration"
      className="flex flex-col gap-3 border-t border-border pt-3"
    >
      <div className="flex flex-col gap-1">
        <h4 className="text-sm font-medium">
          {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_TITLE, provider)}
        </h4>
        <FieldNote>
          {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_SOURCE_NAME_HELP, {
            ...provider,
            source,
          })}
        </FieldNote>
      </div>
      {registration ? (
        <>
          <CustomWebhookResult registration={registration} />
          <p data-testid="template-webhook-next-step" className="text-sm">
            {connectStep}
          </p>
        </>
      ) : (
        <>
          <ol className="list-decimal flex flex-col gap-1 pl-5 text-sm">
            <li>
              {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_STEP_TOKEN, {
                ...provider,
                version: requirements.minimumVersion,
              })}
            </li>
            <li>
              {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_STEP_REGISTER, { source })}
            </li>
            <li>{connectStep}</li>
          </ol>
          <div className="grid gap-3 md:grid-cols-2">
            <div className="flex flex-col gap-1.5">
              <Field
                label={t(
                  I18nKey.TEMPLATE_SETUP$WEBHOOK_SIGNING_TOKEN,
                  provider,
                )}
              >
                <input
                  data-testid="automation-setup-custom-webhook-secret"
                  type="password"
                  autoComplete="off"
                  value={settings.webhookSecret}
                  onChange={(event) =>
                    setup.setWebhookSetting("webhookSecret", event.target.value)
                  }
                  className={formControlFieldClassName}
                />
              </Field>
              <FieldNote>
                {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_SIGNING_TOKEN_HELP, provider)}
              </FieldNote>
            </div>
            <div className="flex flex-col gap-1.5">
              <Field
                label={t(I18nKey.TEMPLATE_SETUP$WEBHOOK_DISPLAY_NAME)}
                suffix={t(I18nKey.COMMON$OPTIONAL)}
              >
                <input
                  data-testid="automation-setup-custom-webhook-name"
                  value={settings.name}
                  placeholder={defaultName}
                  onChange={(event) =>
                    setup.setWebhookSetting("name", event.target.value)
                  }
                  className={formControlFieldClassName}
                />
              </Field>
              <FieldNote>
                {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_DISPLAY_NAME_HELP)}
              </FieldNote>
            </div>
          </div>
          <details data-testid="template-webhook-advanced">
            <summary className="cursor-pointer text-sm">
              {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_ADVANCED)}
            </summary>
            <div className="mt-3 grid gap-3 md:grid-cols-3">
              <div className="flex flex-col gap-1.5">
                <Field
                  label={t(
                    I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR,
                  )}
                >
                  <input
                    data-testid="automation-setup-custom-webhook-event-key-expr"
                    value={settings.eventKeyExpr}
                    onChange={(event) =>
                      setup.setWebhookSetting(
                        "eventKeyExpr",
                        event.target.value,
                      )
                    }
                    className={formControlFieldClassName}
                  />
                </Field>
                <FieldNote>
                  {t(I18nKey.TEMPLATE_SETUP$WEBHOOK_EVENT_KEY_HELP, {
                    ...provider,
                    eventKey,
                  })}
                </FieldNote>
              </div>
              <div className="flex flex-col gap-1.5">
                <Field
                  label={t(
                    I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER,
                  )}
                >
                  <input
                    data-testid="automation-setup-custom-webhook-signature-header"
                    value={settings.signatureHeader}
                    onChange={(event) =>
                      setup.setWebhookSetting(
                        "signatureHeader",
                        event.target.value,
                      )
                    }
                    className={formControlFieldClassName}
                  />
                </Field>
                <FieldNote>
                  {t(
                    I18nKey.TEMPLATE_SETUP$WEBHOOK_SIGNATURE_HEADER_HELP,
                    provider,
                  )}
                </FieldNote>
              </div>
              <div className="flex flex-col gap-1.5">
                <Field
                  label={t(
                    I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME,
                  )}
                >
                  <select
                    data-testid="automation-setup-custom-webhook-signature-scheme"
                    value={settings.signatureScheme}
                    onChange={(event) =>
                      setup.setWebhookSetting(
                        "signatureScheme",
                        event.target.value,
                      )
                    }
                    className={formControlFieldClassName}
                  >
                    <CustomWebhookSchemeOptions />
                  </select>
                </Field>
                <FieldNote>
                  {t(
                    I18nKey.TEMPLATE_SETUP$WEBHOOK_SIGNATURE_SCHEME_HELP,
                    provider,
                  )}
                </FieldNote>
              </div>
            </div>
          </details>
        </>
      )}
    </section>
  );
}
