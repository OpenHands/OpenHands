import type { ReactNode } from "react";
import { CircleCheck, Info } from "lucide-react";
import { useTranslation } from "react-i18next";
import { parseAutomationEventKeys } from "#/api/automation-setup-events";
import {
  AutomationEventChips,
  AutomationEventPicker,
} from "#/components/features/automations/setup/automation-event-picker";
import { CustomWebhookFields } from "#/components/features/automations/setup/custom-webhook-fields";
import { TemplateWebhookRegistration } from "./template-webhook-registration";
import { EventSourceControl } from "#/components/features/automations/setup/event-source-control";
import { formatTriggerSourceLabel } from "#/components/features/home/featured-automations/automation-run-health";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";
import {
  fieldText,
  fieldValues,
  getFieldOptions,
} from "#/manifests/manifest-local-validation";
import type {
  SetupEntry,
  SetupFieldOption,
  SetupFormField,
  SetupFormFields,
} from "#/manifests/types";
import {
  CUSTOM_WEBHOOK_REQUIREMENTS,
  eventSourceStatus,
} from "#/utils/automation-event-sources";
import type { TemplateSetupState } from "./use-template-setup";

const SOURCE = "source";
const EVENTS = "on";
const EVENT_KEY_PLACEHOLDER = `{{form.${EVENTS}}}`;

/** A select whose one option is already the answer: the template decided. */
function isFixed(field: SetupFormField, options: SetupFieldOption[]) {
  return (
    field.type === "select" &&
    options.length === 1 &&
    field.default === options[0].value
  );
}

/**
 * Whether the entry reads the event key anywhere but the trigger. A prompt,
 * filter or bundle config written for one key cannot be handed a list.
 */
function readsEventKey(entry: SetupEntry) {
  const { form: _form, ...rest } = entry.setup;
  return JSON.stringify(rest).includes(EVENT_KEY_PLACEHOLDER);
}

function triggerFilter(setup: TemplateSetupState) {
  const trigger = setup.payload?.trigger;
  if (!trigger || typeof trigger !== "object" || Array.isArray(trigger)) {
    return "";
  }
  return typeof trigger.filter === "string" ? trigger.filter : "";
}

function FieldColumn({
  id,
  fieldName,
  label,
  isControl,
  error,
  notes,
  children,
}: {
  id: string;
  fieldName?: string;
  label: string;
  /** Whether `id` names a form control the label can point at. */
  isControl: boolean;
  error?: string;
  notes: (string | undefined)[];
  children: ReactNode;
}) {
  return (
    <div data-setup-field={fieldName} className="flex min-w-0 flex-col gap-2">
      {isControl ? (
        <label htmlFor={id} className="text-sm">
          {label}
        </label>
      ) : (
        <span className="text-sm">{label}</span>
      )}
      {children}
      {error ? (
        <p
          role="alert"
          id={`${id}-error`}
          data-testid={`${id}-error`}
          className="text-xs text-feedback-error"
        >
          {error}
        </p>
      ) : null}
      {notes.filter(Boolean).map((note) => (
        <p key={note} className="text-xs text-muted">
          {note}
        </p>
      ))}
    </div>
  );
}

function FixedChip({
  id,
  value,
  label,
}: {
  id: string;
  value: string;
  label: string;
}) {
  return (
    <div id={id} data-testid={id}>
      <AutomationEventChips selected={[value]} labelFor={() => label} />
    </div>
  );
}

function ScheduleButton({
  setup,
  disabled,
}: {
  setup: TemplateSetupState;
  disabled: boolean;
}) {
  const { t } = useTranslation("openhands");
  return (
    <div>
      <BrandButton
        testId="template-event-use-schedule"
        type="button"
        variant="secondary"
        isDisabled={disabled}
        onClick={() => setup.setTrigger("cron")}
      >
        {t(I18nKey.TEMPLATE_SETUP$USE_SCHEDULE_INSTEAD)}
      </BrandButton>
    </div>
  );
}

/**
 * Where the chosen source stands and what to configure for this template's
 * events: confirmation for a source registered the way the runner needs, the
 * difference for one registered otherwise, and for one not registered yet the
 * registration itself, prefilled with what the runner needs.
 */
function EventSourceGuidance({
  setup,
  disabled,
  eventKey,
  eventsLabel,
  canUseSchedule,
}: {
  setup: TemplateSetupState;
  disabled: boolean;
  eventKey: string;
  eventsLabel: string;
  canUseSchedule: boolean;
}) {
  const { t } = useTranslation("openhands");
  const source = fieldText(setup.values[SOURCE]).trim();
  const provider = setup.eventProvider;
  const required = provider ? CUSTOM_WEBHOOK_REQUIREMENTS[provider] : undefined;
  const status = eventSourceStatus(
    source,
    provider,
    setup.reportedEventSources,
    setup.webhookSources ?? undefined,
  );
  const registered =
    setup.webhookRegistration?.source === source
      ? setup.webhookRegistration
      : null;
  if (!status && !registered) return null;

  const providerLabel = provider ? formatTriggerSourceLabel(provider) : "";
  const requirement = required
    ? { keyExpr: required.eventKeyExpr, scheme: required.signatureScheme }
    : null;
  const anyReady = (setup.reportedEventSources ?? []).some(
    (name) =>
      eventSourceStatus(
        name,
        provider,
        setup.reportedEventSources,
        setup.webhookSources ?? undefined,
      )?.kind === "ready",
  );
  const lines: string[] = [];
  switch (status?.kind) {
    case "ready":
      lines.push(t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_READY, { source }));
      break;
    case "disabled":
      lines.push(t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_DISABLED, { source }));
      break;
    case "mismatch":
      lines.push(
        t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_MISMATCH, {
          source,
          keyExpr: status.webhook.event_key_expr,
          scheme: status.webhook.signature_scheme,
          requiredKeyExpr: requirement?.keyExpr,
          requiredScheme: requirement?.scheme,
        }),
      );
      break;
    case "builtIn":
      lines.push(
        t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_BUILT_IN, {
          source: formatTriggerSourceLabel(source),
          provider: providerLabel,
        }),
      );
      break;
    case "unchecked":
      if (requirement) {
        lines.push(
          t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_UNCHECKED, {
            source,
            ...requirement,
          }),
        );
      }
      break;
    case "unregistered":
      if (!anyReady)
        lines.push(t(I18nKey.TEMPLATE_SETUP$EVENT_NO_COMPATIBLE_SOURCE));
      lines.push(
        t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_UNREGISTERED, { source }),
      );
      break;
    default:
      break;
  }
  const showRegistration = status?.kind === "unregistered" || !!registered;
  // The provider signs with a token it generates, so a source registered
  // without one would verify nothing that provider sends.
  const needsSigningToken =
    !!required && !setup.webhookSettings.webhookSecret.trim();
  const defaultName = t(I18nKey.TEMPLATE_SETUP$WEBHOOK_DEFAULT_NAME, {
    provider: providerLabel,
    events: eventsLabel,
  });

  return (
    <div
      role="note"
      data-testid="template-event-source-guidance"
      data-status={status?.kind ?? "registered"}
      className="flex flex-col gap-2 rounded-xl border border-border p-3 text-sm"
    >
      {lines.length > 0 ? (
        <div className="flex items-start gap-2">
          {status?.kind === "ready" ? (
            <CircleCheck
              className="mt-0.5 size-4 shrink-0 text-semantic-success"
              aria-hidden
            />
          ) : (
            <Info className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
          )}
          <div className="flex flex-col gap-1">
            {lines.map((line) => (
              <p key={line}>{line}</p>
            ))}
          </div>
        </div>
      ) : null}
      {showRegistration ? (
        <>
          {required ? (
            <TemplateWebhookRegistration
              setup={setup}
              source={source}
              providerLabel={providerLabel}
              requirements={required}
              eventKey={eventKey}
              eventsLabel={eventsLabel}
              defaultName={defaultName}
              registration={registered}
            />
          ) : (
            <CustomWebhookFields
              value={setup.webhookSettings}
              onChange={setup.setWebhookSetting}
              registration={registered}
            />
          )}
          {setup.webhookRegistrationError ? (
            <p role="alert" className="text-xs text-feedback-error">
              {setup.webhookRegistrationError}
            </p>
          ) : null}
        </>
      ) : null}
      <div className="flex flex-wrap gap-2 empty:hidden">
        {showRegistration && !registered ? (
          <BrandButton
            testId="template-event-register-source"
            type="button"
            variant="secondary"
            isDisabled={
              disabled || setup.isRegisteringWebhook || needsSigningToken
            }
            onClick={() => void setup.registerEventSource(defaultName)}
          >
            {t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_REGISTER, { source })}
          </BrandButton>
        ) : null}
        {status && status.kind !== "ready" && canUseSchedule ? (
          <ScheduleButton setup={setup} disabled={disabled} />
        ) : null}
      </div>
    </div>
  );
}

/**
 * The Events tab of a template: the shared source control and event chips,
 * held to what the template's runner reads and the deployment receives.
 *
 * A choice the template fixes is shown, with why, rather than offered; a
 * source this deployment does not receive or a compatible source that is not
 * registered is said so, with the template's Schedule as the way on.
 */
export function TemplateEventFields({
  entry,
  fields,
  setup,
  disabled,
  renderField,
}: {
  entry: SetupEntry;
  fields: SetupFormFields;
  setup: TemplateSetupState;
  disabled: boolean;
  renderField: (name: string, field: SetupFormField) => ReactNode;
}) {
  const { t } = useTranslation("openhands");
  const setByTemplate = t(I18nKey.TEMPLATE_SETUP$EVENT_SET_BY_TEMPLATE);
  const commit = (name: string, value: string | string[]) => {
    setup.setFieldValue(name, value);
    setup.handleFieldBlur();
  };

  let sourceColumn: ReactNode = null;
  let sourceIsChoice = false;
  const sourceField = fields[SOURCE];
  if (!sourceField && setup.eventProvider) {
    const id = `setup-field-${SOURCE}`;
    sourceColumn = (
      <FieldColumn
        id={id}
        label={t(I18nKey.AUTOMATION_SETUP$EVENT_SOURCE)}
        isControl={false}
        notes={[t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_FROM_REPOSITORIES)]}
      >
        <FixedChip
          id={id}
          value={setup.eventProvider}
          label={formatTriggerSourceLabel(setup.eventProvider)}
        />
      </FieldColumn>
    );
  } else if (sourceField) {
    const id = `setup-field-${SOURCE}`;
    const options = getFieldOptions(SOURCE, sourceField, setup.overrides);
    const fixed = isFixed(sourceField, options);
    sourceIsChoice = !fixed;
    sourceColumn = (
      <FieldColumn
        id={id}
        label={sourceField.label}
        fieldName={SOURCE}
        isControl={!fixed}
        error={setup.resolveFieldError(SOURCE)}
        notes={[fixed ? setByTemplate : undefined, sourceField.help]}
      >
        {fixed ? (
          <FixedChip
            id={id}
            value={options[0].value}
            label={options[0].label}
          />
        ) : (
          // Any reported source, or one typed in that is not registered yet:
          // the manifest's default stays until the user picks another.
          <EventSourceControl
            id={id}
            label={sourceField.label}
            errorId={
              setup.resolveFieldError(SOURCE) ? `${id}-error` : undefined
            }
            value={fieldText(setup.values[SOURCE])}
            options={setup.reportedEventSources ?? []}
            disabled={disabled}
            placeholder={sourceField.placeholder}
            onChange={(value) => setup.setFieldValue(SOURCE, value)}
            onSelectCustom={() => setup.setFieldValue(SOURCE, "")}
            onBlur={setup.handleFieldBlur}
          />
        )}
      </FieldColumn>
    );
  }

  let eventsColumn: ReactNode = null;
  const eventsField = fields[EVENTS];
  if (eventsField) {
    const id = `setup-field-${EVENTS}`;
    const options = getFieldOptions(EVENTS, eventsField, setup.overrides);
    const fixed = isFixed(eventsField, options);
    const isChoice =
      !fixed &&
      (eventsField.type === "select" || eventsField.type === "event-type") &&
      options.length > 0;
    const pickerOptions = options.map(({ value: key, label }) => ({
      key,
      label,
      group: "",
      kind: "event" as const,
    }));
    const single = eventsField.type !== "select" || readsEventKey(entry);
    let control: ReactNode;
    if (fixed) {
      control = (
        <FixedChip id={id} value={options[0].value} label={options[0].label} />
      );
    } else if (isChoice) {
      control = (
        <AutomationEventPicker
          id={id}
          label={eventsField.label}
          errorId={setup.resolveFieldError(EVENTS) ? `${id}-error` : undefined}
          value={
            single
              ? fieldText(setup.values[EVENTS])
              : fieldValues(setup.values[EVENTS]).join(",")
          }
          options={pickerOptions}
          disabled={disabled}
          single={single}
          declaredOnly
          onChange={(value) =>
            commit(EVENTS, single ? value : parseAutomationEventKeys(value))
          }
        />
      );
    }
    eventsColumn = control ? (
      <FieldColumn
        id={id}
        label={eventsField.label}
        fieldName={EVENTS}
        isControl={!fixed}
        error={setup.resolveFieldError(EVENTS)}
        notes={[fixed ? setByTemplate : undefined, eventsField.help]}
      >
        {control}
      </FieldColumn>
    ) : (
      renderField(EVENTS, eventsField)
    );
  }

  let notice: string[] = [];
  if (!sourceIsChoice && setup.unreceivedEventSource) {
    notice = [
      t(I18nKey.TEMPLATE_SETUP$EVENT_SOURCE_NOT_RECEIVED, {
        source: formatTriggerSourceLabel(setup.unreceivedEventSource),
      }),
    ];
  }
  const canUseSchedule = setup.triggerOptions.includes("cron");
  const filter = fields.filter ? "" : triggerFilter(setup);
  const eventsOption = eventsField
    ? getFieldOptions(EVENTS, eventsField, setup.overrides)
    : [];
  const eventsLabel =
    eventsOption.length === 1 ? eventsOption[0].label : eventsField?.label;

  return (
    <>
      <div className="@container min-w-0">
        <div className="grid gap-3 @min-[640px]:grid-cols-2">
          {sourceColumn}
          {eventsColumn}
        </div>
      </div>
      {sourceIsChoice ? (
        <EventSourceGuidance
          setup={setup}
          disabled={disabled}
          eventKey={fieldText(setup.values[EVENTS])}
          eventsLabel={eventsLabel ?? ""}
          canUseSchedule={canUseSchedule}
        />
      ) : null}
      {notice.length > 0 ? (
        <div
          role="note"
          data-testid="template-event-source-notice"
          className="flex flex-col gap-2 rounded-xl border border-border p-3 text-sm"
        >
          <div className="flex items-start gap-2">
            <Info className="mt-0.5 size-4 shrink-0 text-muted" aria-hidden />
            <div className="flex flex-col gap-1">
              {notice.map((line) => (
                <p key={line}>{line}</p>
              ))}
            </div>
          </div>
          {canUseSchedule ? (
            <ScheduleButton setup={setup} disabled={disabled} />
          ) : null}
        </div>
      ) : null}
      {filter ? (
        <details
          data-testid="template-event-filter"
          className="rounded-xl border border-border p-3 text-sm"
        >
          <summary className="cursor-pointer">
            {t(I18nKey.TEMPLATE_SETUP$EVENT_FILTER)}
          </summary>
          <p className="mt-2 text-xs text-muted">{setByTemplate}</p>
          <code className="mt-2 block whitespace-pre-wrap break-all rounded-md bg-tertiary p-code-block text-xs">
            {filter}
          </code>
        </details>
      ) : null}
      {Object.entries(fields)
        .filter(([name]) => name !== SOURCE && name !== EVENTS)
        .map(([name, field]) => renderField(name, field))}
    </>
  );
}
