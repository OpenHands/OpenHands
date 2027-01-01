import { createElement, useEffect, useMemo, useRef, useState } from "react";
import { useTranslation } from "react-i18next";
import { useNavigate } from "react-router";
import {
  AUTOMATION_CATALOG,
  type RecommendedAutomation,
} from "@openhands/extensions/automations";
import { INTEGRATION_CATALOG as MCP_MARKETPLACE } from "@openhands/extensions/integrations";
import { CalendarDays, ChevronDown, Clock, Zap } from "lucide-react";
import CalendarIcon from "#/icons/calendar.svg?react";
import CogIcon from "#/icons/cog.svg?react";
import TerminalIcon from "#/icons/terminal.svg?react";
import {
  PENDING_AUTOMATION_SETUP_ID,
  initializeAutomationFormSession,
} from "#/api/automation-form-session";
import { AutomationPageHeader } from "#/components/features/automations/automation-page-header";
import { AutomationAgentProfileSelector } from "#/components/features/automations/agent-profile-selector";
import {
  AgentCallToAction,
  isAgentCallToActionWaiting,
  type AgentCallToActionState,
} from "#/components/features/automations/setup/agent-call-to-action";
import { SectionCard } from "#/components/features/automations/detail/section-card";
import { SectionConnector } from "#/components/features/automations/detail/section-connector";
import { TriggerCard } from "#/components/features/automations/setup/setup-field";
import {
  FREQUENCIES,
  ScheduleFields,
  TIMEZONE_OPTIONS,
  type Frequency,
} from "#/components/features/automations/setup/schedule-fields";
import { MermaidDiagram } from "#/components/features/markdown/mermaid-diagram";
import { McpLogoBadge } from "#/components/features/mcp-logo-badge";
import { BrandButton } from "#/components/features/settings/brand-button";
import { SettingsDropdownInput } from "#/components/features/settings/settings-dropdown-input";
import { LoadingSpinner } from "#/components/shared/loading-spinner";
import { I18nKey } from "#/i18n/declaration";
import { buildAssistedMessage } from "#/manifests/automation-setup";
import { useStartSetupConversation } from "#/manifests/manifest-actions";
import {
  fieldText,
  getFieldOptions,
} from "#/manifests/manifest-local-validation";
import type {
  SetupEntry,
  SetupFormField as SetupFormFieldDefinition,
  SetupFormFields,
} from "#/manifests/types";
import {
  findAutomationCommand,
  findAutomationSkill,
  getAutomationIcon,
  getEntryDiagram,
  getTemplateLogoIds,
  getTemplateTriggerKinds,
} from "#/utils/automation-catalog";
import {
  cronToScheduleFields,
  scheduleToCron,
  type ScheduleFormValues,
} from "#/utils/automation-schedule";
import {
  groupTemplateFields,
  templateHelpDraft,
  templatePayloadToSetupDraft,
} from "#/utils/automation-template-setup";
import { displayErrorToast } from "#/utils/custom-toast-handlers";
import { getMarketplaceEntryById } from "#/utils/mcp-marketplace-utils";
import { cn } from "#/utils/utils";
import { SetupFormField } from "./manifest-form-field";
import { TemplateEventFields } from "./template-event-fields";
import { TemplateConnections } from "./template-connections";
import {
  useTemplateSetup,
  type TemplateSetupState,
} from "./use-template-setup";

/** The editor a customized template opens in. */
const AUTOMATION_EDITOR_PATH = "/automations/setup";
/** A polling template runs repeatedly, so "once" is not offered. */
const TEMPLATE_FREQUENCIES = FREQUENCIES.filter(
  (frequency) => frequency !== "once",
);
const DEFAULT_TIME = "09:00";
const DEFAULT_WEEKDAY = "1";
const MAX_HERO_LOGOS = 4;

/** The toolbar buttons match the automation editor's compact actions. */
const toolbarButtonClassName = "!h-7 !min-h-7 !px-2.5 !text-xs";

function findCatalogEntry(id: string): RecommendedAutomation | null {
  return (
    (AUTOMATION_CATALOG as readonly RecommendedAutomation[]).find(
      (automation) => automation.id === id,
    ) ?? null
  );
}

export interface TemplateSetupPageProps {
  entry: SetupEntry;
  /** Where the back arrow goes. */
  backTo: string;
  /** Called when a finished setup has nowhere to navigate to. */
  onDone: () => void;
}

/**
 * A catalog template's setup, laid out like the automation editor: the same
 * top bar, the same Trigger → Action → Settings cards, and the same docked
 * composer for asking an agent for help. What the template needs connected
 * sits above the form, and the answers its defaults already cover are folded
 * into Template Options.
 */
export function TemplateSetupPage({
  entry,
  backTo,
  onDone,
}: TemplateSetupPageProps) {
  const { t } = useTranslation("openhands");
  const navigate = useNavigate();
  const setup = useTemplateSetup(entry, { onDone });
  const formRef = useRef<HTMLDivElement>(null);
  const { fieldFocusRequest } = setup;
  useEffect(() => {
    if (!formRef.current || fieldFocusRequest.length === 0) return;
    const requested = new Set(fieldFocusRequest);
    // The page groups fields into sections, so use rendered form order rather
    // than the order in which the service or manifest listed errors.
    const fields =
      formRef.current.querySelectorAll<HTMLElement>("[data-setup-field]");
    for (const field of fields) {
      if (!field.dataset.setupField || !requested.has(field.dataset.setupField))
        continue;
      const controlSelector =
        'input:not([type="hidden"]):not([disabled]), textarea:not([disabled])';
      const control =
        (field.matches(
          controlSelector + ", select:not([disabled]), button:not([disabled])",
        )
          ? field
          : null) ??
        field.querySelector<HTMLElement>(controlSelector) ??
        field.querySelector<HTMLElement>(
          'select:not([disabled]), button[aria-checked="true"]:not([disabled])',
        );
      if (!control) continue;
      control.focus();
      if (control === document.activeElement) {
        control.scrollIntoView?.({ block: "nearest" });
        break;
      }
    }
  }, [fieldFocusRequest]);
  const startConversation = useStartSetupConversation(setup.visibleFields);
  const assistedLaunchInFlight = useRef(false);
  const [isAskingForHelp, setIsAskingForHelp] = useState(false);
  const catalogEntry = useMemo(() => findCatalogEntry(entry.id), [entry.id]);

  const customizedDraft = useMemo(
    () => templatePayloadToSetupDraft(setup.payload),
    [setup.payload],
  );

  const handleCustomize = () => {
    if (!customizedDraft) return;
    initializeAutomationFormSession(
      PENDING_AUTOMATION_SETUP_ID,
      customizedDraft,
    );
    navigate(AUTOMATION_EDITOR_PATH);
  };

  // Help starts from what the user has entered so far, and the conversation
  // keeps the template so its connections show beside it.
  const handleAskForHelp = async () => {
    if (isAskingForHelp) return;
    setIsAskingForHelp(true);
    try {
      const context = buildAssistedMessage(entry, setup.effectiveValues);
      const draft =
        setup.isFormComplete && customizedDraft
          ? customizedDraft
          : templateHelpDraft(setup.payload);
      const { response } = await startConversation(
        [t(I18nKey.TEMPLATE_SETUP$AGENT_HELP_MESSAGE), context]
          .filter(Boolean)
          .join("\n\n"),
        { ...draft, templateId: entry.id },
        setup.effectiveValues,
      );
      if (typeof response.conversation_id === "string") {
        navigate(`/conversations/${response.conversation_id}`);
      }
    } catch (error) {
      displayErrorToast(error instanceof Error ? error.message : null);
      setIsAskingForHelp(false);
    }
  };

  const isBusy = setup.isSubmitting || isAskingForHelp;
  const isReady = !setup.isLoading && !setup.isUnsupported;
  const isBlocked = setup.prerequisites.isBlocked;
  // An assisted template is built in a conversation, so the page explains it
  // and starts that conversation instead of creating anything itself.
  const isAgentSetup = entry.setup.mode === "assisted";
  const callToActionState = getCallToActionState(
    isAgentSetup,
    isBlocked,
    setup.isFormComplete,
  );

  const isAssistedActionDisabled =
    isBusy || isAgentCallToActionWaiting(callToActionState);
  const handleCompleteWithAgent = async () => {
    if (isAssistedActionDisabled || assistedLaunchInFlight.current) return;
    assistedLaunchInFlight.current = true;
    try {
      await setup.create();
    } finally {
      assistedLaunchInFlight.current = false;
    }
  };
  const startAssistedSetup = () => void handleCompleteWithAgent();

  return (
    <div
      data-testid="template-setup-page"
      className="flex h-full min-h-0 flex-col overflow-hidden bg-canvas-base"
    >
      <AutomationPageHeader
        testId="template-setup-topbar"
        title={t(I18nKey.AUTOMATION_SETUP$TITLE)}
        backTo={backTo}
      >
        {isReady && customizedDraft ? (
          <BrandButton
            type="button"
            variant="secondary"
            testId="template-setup-customize"
            className={toolbarButtonClassName}
            isDisabled={isBusy}
            onClick={handleCustomize}
          >
            {t(I18nKey.TEMPLATE_SETUP$CUSTOMIZE)}
          </BrandButton>
        ) : null}
        {isReady && isAgentSetup ? (
          <BrandButton
            type="button"
            variant="primary"
            testId="template-setup-complete-with-agent"
            className={toolbarButtonClassName}
            isDisabled={isAssistedActionDisabled}
            aria-busy={setup.isSubmitting}
            onClick={startAssistedSetup}
          >
            {t(I18nKey.TEMPLATE_SETUP$AGENT_CTA_BUTTON)}
          </BrandButton>
        ) : null}
        {isReady && !isAgentSetup ? (
          <BrandButton
            type="button"
            variant="primary"
            testId="setup-create-button"
            className={toolbarButtonClassName}
            isDisabled={isBlocked || setup.isLoadingLlmProfileOptions || isBusy}
            aria-busy={setup.isSubmitting}
            onClick={() => void setup.create()}
          >
            {t(I18nKey.AUTOMATIONS$CREATE_AUTOMATION_BUTTON)}
          </BrandButton>
        ) : null}
      </AutomationPageHeader>

      <div className="relative flex min-h-0 flex-1 flex-col overflow-hidden">
        <div className="automation-setup-scroll-gutter custom-scrollbar-always min-h-0 flex-1 overflow-y-auto px-5 pb-52 pt-8">
          <div className="automation-setup-content mx-auto flex w-full min-w-0 flex-col gap-6">
            <TemplateHero entry={entry} catalogEntry={catalogEntry} />

            {setup.isLoading ? (
              <div className="flex justify-center py-6">
                <LoadingSpinner size="small" />
              </div>
            ) : null}

            {!setup.isLoading && setup.isUnsupported ? (
              <UnsupportedCard setup={setup} disabled={isBusy} />
            ) : null}

            {isReady ? (
              // Review is now inline with the editable form, not a wizard step.
              <div
                ref={formRef}
                data-testid="setup-review"
                className="flex flex-col gap-6"
              >
                <TemplateConnections prerequisites={setup.prerequisites} />
                <TemplateForm
                  entry={entry}
                  catalogEntry={catalogEntry}
                  setup={setup}
                  disabled={isBusy}
                />
                {setup.formErrors.map((message) => (
                  <p
                    key={message}
                    role="alert"
                    data-testid="setup-form-error"
                    className="text-sm text-feedback-error"
                  >
                    {message}
                  </p>
                ))}
              </div>
            ) : null}
          </div>
        </div>

        <div className="automation-setup-scroll-gutter custom-scrollbar-always pointer-events-none absolute inset-0 z-20 overflow-y-scroll px-5 [&::-webkit-scrollbar-thumb]:bg-transparent">
          <div className="automation-setup-content relative mx-auto h-full w-full min-w-0">
            <div
              data-testid="template-setup-docked-composer"
              className="automation-setup-composer-dock pointer-events-auto absolute inset-x-0 bottom-5"
            >
              {isReady ? (
                <AgentCallToAction
                  state={callToActionState}
                  isDisabled={isBusy}
                  isPending={setup.isSubmitting || isAskingForHelp}
                  onStart={
                    isAgentSetup
                      ? startAssistedSetup
                      : () => void handleAskForHelp()
                  }
                />
              ) : null}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

function TemplateHero({
  entry,
  catalogEntry,
}: {
  entry: SetupEntry;
  catalogEntry: RecommendedAutomation | null;
}) {
  const { t } = useTranslation("openhands");
  const [showDiagram, setShowDiagram] = useState(false);
  const diagram = getEntryDiagram(entry);
  const Icon = catalogEntry ? getAutomationIcon(catalogEntry) : null;
  const logos = useMemo(
    () =>
      (catalogEntry ? getTemplateLogoIds(catalogEntry) : [])
        .flatMap((id) => {
          const logo = getMarketplaceEntryById(id, MCP_MARKETPLACE);
          return logo ? [logo] : [];
        })
        .slice(0, MAX_HERO_LOGOS),
    [catalogEntry],
  );

  return (
    <section data-testid="template-setup-hero" className="flex flex-col gap-3">
      <div className="flex items-center justify-between gap-3">
        <div aria-hidden="true" className="flex items-center gap-2">
          {Icon ? (
            <McpLogoBadge
              entry={null}
              size="md"
              fallback={createElement(Icon, { className: "h-5 w-5" })}
            />
          ) : (
            logos.map((logo, index) => (
              <span key={logo.id} className="flex items-center gap-2">
                {index > 0 ? (
                  <span className="w-5 border-t border-dashed border-border" />
                ) : null}
                <McpLogoBadge entry={logo} size="md" />
              </span>
            ))
          )}
        </div>
        {catalogEntry ? (
          <span className="flex items-center gap-1.5 text-xs text-muted">
            <Clock className="size-3.5" aria-hidden />
            {t(I18nKey.TEMPLATE_SETUP$ESTIMATED_MINUTES, {
              count: catalogEntry.estimatedSetupMinutes,
            })}
            <span aria-hidden>·</span>
            {catalogEntry.category}
          </span>
        ) : null}
      </div>
      <div className="flex flex-col gap-1">
        <h2 className="text-xl font-medium text-content">{entry.name}</h2>
        <p className="text-sm text-muted">{entry.description}</p>
      </div>
      {entry.setup.form.note ? (
        <p className="text-sm text-muted">{entry.setup.form.note}</p>
      ) : null}
      {diagram ? (
        <div className="flex flex-col gap-2">
          <button
            type="button"
            data-testid="template-setup-diagram-toggle"
            aria-expanded={showDiagram}
            onClick={() => setShowDiagram((current) => !current)}
            className="inline-flex w-fit items-center gap-1 text-sm text-muted hover:text-content"
          >
            <ChevronDown
              className={cn(
                "size-4 transition-transform",
                !showDiagram && "-rotate-90",
              )}
              aria-hidden
            />
            {t(I18nKey.TEMPLATE_SETUP$HOW_IT_WORKS)}
          </button>
          {showDiagram ? (
            <div className="rounded-2xl border border-border bg-surface p-4">
              <MermaidDiagram source={diagram} fallback={null} />
            </div>
          ) : null}
        </div>
      ) : null}
    </section>
  );
}

function UnsupportedCard({
  setup,
  disabled,
}: {
  setup: TemplateSetupState;
  disabled: boolean;
}) {
  const { t } = useTranslation("openhands");
  return (
    <section
      data-testid="template-setup-unsupported"
      className="flex flex-col gap-3 rounded-2xl border border-border bg-surface px-5 py-4"
    >
      <h3 className="text-sm font-medium text-content">
        {t(I18nKey.SETUP$UNAVAILABLE_TITLE)}
      </h3>
      <p className="text-sm text-muted">
        {t(I18nKey.SETUP$UNSUPPORTED_MESSAGE)}
      </p>
      {/* The unmet requirements are the names both sides of the contract
          already use, so they are printed rather than translated. */}
      {setup.unmet.length > 0 ? (
        <p
          data-testid="setup-unmet-requirements"
          className="text-sm text-muted"
        >
          {setup.unmet.join(", ")}
        </p>
      ) : null}
      {setup.canFallBackToConversation ? (
        <div>
          <BrandButton
            testId="setup-fallback-conversation"
            type="button"
            variant="primary"
            isDisabled={disabled}
            onClick={() => void setup.fallBackToConversation()}
          >
            {t(I18nKey.SETUP$FALLBACK_CONVERSATION)}
          </BrandButton>
        </div>
      ) : null}
    </section>
  );
}

function TemplateForm({
  entry,
  catalogEntry,
  setup,
  disabled,
}: {
  entry: SetupEntry;
  catalogEntry: RecommendedAutomation | null;
  setup: TemplateSetupState;
  disabled: boolean;
}) {
  const { t } = useTranslation("openhands");
  const isAgentSetup = entry.setup.mode === "assisted";
  const triggerFieldNames = useMemo(() => {
    const kind = setup.selectedTrigger as "cron" | "event" | null;
    return new Set(
      Object.keys((kind && entry.setup.form.triggers?.[kind]) || {}),
    );
  }, [entry, setup.selectedTrigger]);

  const visible = Object.entries(setup.visibleFields);
  const triggerFields: SetupFormFields = Object.fromEntries(
    visible.filter(([name]) => triggerFieldNames.has(name)),
  );
  const { essential, options } = groupTemplateFields(
    Object.fromEntries(
      visible.filter(([name]) => !triggerFieldNames.has(name)),
    ),
  );
  const optionsHaveError = Object.keys(options).some(
    (name) => setup.resolveFieldError(name) !== undefined,
  );

  const hasTrigger =
    isAgentSetup ||
    setup.triggerOptions.length > 0 ||
    Object.keys(triggerFields).length > 0;
  const selectedAction = setup.selectedAction as
    keyof NonNullable<typeof entry.setup.actions> | null;
  const actionHelp = selectedAction
    ? entry.setup.actions?.[selectedAction]?.help
    : undefined;
  const showActionChoice =
    setup.allActionOptions.length > 1 && setup.actionOptions.length > 1;

  const renderField = (
    name: string,
    field: SetupFormFieldDefinition,
    compactDropdown = false,
  ) => (
    <div key={name} data-setup-field={name}>
      <SetupFormField
        name={name}
        field={field}
        compactDropdown={compactDropdown}
        value={setup.values[name] ?? ""}
        error={setup.resolveFieldError(name)}
        options={getFieldOptions(name, field, setup.overrides)}
        repository={setup.repositories[name] ?? null}
        disabled={disabled}
        isOptionsLoading={
          field.type === "llm-profile" && setup.isLoadingLlmProfileOptions
        }
        onChange={(value) => setup.setFieldValue(name, value)}
        onRepositoryChange={(repository) =>
          setup.setRepository(name, repository)
        }
        onBlur={setup.handleFieldBlur}
      />
    </div>
  );

  return (
    <div data-testid="template-setup-form" className="flex flex-col gap-6">
      <div className="flex flex-col">
        {hasTrigger ? (
          <>
            <SectionCard
              testId="template-setup-trigger-group"
              icon={
                setup.selectedTrigger === "event" ? (
                  <Zap className="size-4" aria-hidden />
                ) : (
                  <CalendarIcon className="size-4" />
                )
              }
              title={t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER)}
            >
              <div className="flex flex-col gap-5">
                {isAgentSetup ? (
                  <AgentTriggerHint catalogEntry={catalogEntry} />
                ) : null}
                {setup.triggerOptions.length > 1 ? (
                  <div
                    role="radiogroup"
                    aria-label={t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER)}
                    data-testid="setup-trigger-kind"
                    className="grid grid-cols-2 gap-2"
                  >
                    {setup.triggerOptions.map((kind) =>
                      kind === "event" ? (
                        <TriggerCard
                          key={kind}
                          icon={<Zap className="size-4" aria-hidden />}
                          title={t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER_EVENT)}
                          description={t(
                            I18nKey.AUTOMATION_SETUP$EVENT_DESCRIPTION,
                          )}
                          selected={setup.selectedTrigger === kind}
                          onClick={() => setup.setTrigger(kind)}
                        />
                      ) : (
                        <TriggerCard
                          key={kind}
                          icon={<CalendarDays className="size-4" aria-hidden />}
                          title={t(I18nKey.AUTOMATION_SETUP$SCHEDULE)}
                          description={t(
                            I18nKey.AUTOMATION_SETUP$SCHEDULE_DESCRIPTION,
                          )}
                          selected={setup.selectedTrigger === kind}
                          onClick={() => setup.setTrigger(kind)}
                        />
                      ),
                    )}
                  </div>
                ) : null}
                {setup.selectedTrigger === "event" ? (
                  <TemplateEventFields
                    entry={entry}
                    fields={triggerFields}
                    setup={setup}
                    disabled={disabled}
                    renderField={renderField}
                  />
                ) : (
                  <TriggerFields
                    fields={triggerFields}
                    setup={setup}
                    renderField={renderField}
                  />
                )}
              </div>
            </SectionCard>
            <SectionConnector />
          </>
        ) : null}

        <SectionCard
          testId="template-setup-action-group"
          icon={<TerminalIcon className="size-4" />}
          title={t(I18nKey.AUTOMATIONS$SECTION$ACTION)}
        >
          <div className="flex flex-col gap-5">
            {showActionChoice ? (
              <div className="flex w-full flex-col gap-2.5">
                <SettingsDropdownInput
                  testId="setup-action-kind"
                  name="actionKind"
                  label={t(I18nKey.SETUP$ACTION_LABEL)}
                  items={setup.actionOptions.map((kind) => ({
                    key: kind,
                    label: entry.setup.actions?.[kind]?.label ?? kind,
                  }))}
                  selectedKey={setup.selectedAction ?? undefined}
                  isDisabled={disabled}
                  required
                  onSelectionChange={(key) => {
                    if (key !== null) setup.setAction(String(key));
                  }}
                />
                {actionHelp ? (
                  <p className="text-xs text-muted">{actionHelp}</p>
                ) : null}
              </div>
            ) : null}
            {setup.canSelectAgentProfile ? (
              <AutomationAgentProfileSelector
                // The form stores "no profile" as "", but the selector only
                // reads null/undefined as Default; "" would render it blank.
                value={fieldText(setup.values.agent_profile_id) || null}
                onChange={(value) =>
                  setup.setFieldValue("agent_profile_id", value ?? "")
                }
              />
            ) : null}
            {Object.entries(essential).map(([name, field]) =>
              renderField(name, field),
            )}
            {isAgentSetup ? (
              <p
                data-testid="template-setup-agent-action-hint"
                className="text-sm text-muted"
              >
                {t(I18nKey.TEMPLATE_SETUP$AGENT_ACTION_HINT)}
              </p>
            ) : null}
            {!isAgentSetup &&
            !showActionChoice &&
            !setup.canSelectAgentProfile &&
            Object.keys(essential).length === 0 ? (
              <p className="text-sm text-muted">
                {t(I18nKey.TEMPLATE_SETUP$NOTHING_TO_ANSWER)}
              </p>
            ) : null}
          </div>
        </SectionCard>
      </div>

      {isAgentSetup || Object.keys(options).length > 0 ? (
        <TemplateOptionsCard
          forceOpen={optionsHaveError}
          hint={t(
            isAgentSetup
              ? I18nKey.TEMPLATE_SETUP$AGENT_OPTIONS_HINT
              : I18nKey.TEMPLATE_SETUP$OPTIONS_HINT,
          )}
        >
          {isAgentSetup ? <AgentSetupDetails entry={entry} /> : null}
          {Object.entries(options).map(([name, field]) =>
            renderField(name, field, true),
          )}
        </TemplateOptionsCard>
      ) : null}
    </div>
  );
}

/**
 * The trigger card's fields. A cron schedule and its timezone render with the
 * automation editor's frequency control; anything else (event sources, a
 * phrase to match) renders as the manifest declares it.
 */
function TriggerFields({
  fields,
  setup,
  renderField,
}: {
  fields: SetupFormFields;
  setup: TemplateSetupState;
  renderField: (
    name: string,
    field: SetupFormFieldDefinition,
  ) => React.ReactNode;
}) {
  const entries = Object.entries(fields);
  const cron = entries.find(([, field]) => field.type === "cron");
  const timezone = entries.find(([, field]) => field.type === "timezone");
  const rest = entries.filter(
    ([name]) => name !== cron?.[0] && name !== timezone?.[0],
  );

  return (
    <>
      {cron ? (
        <TemplateScheduleControl
          cronName={cron[0]}
          timezoneName={timezone?.[0] ?? null}
          timezoneField={timezone?.[1] ?? null}
          setup={setup}
        />
      ) : null}
      {!cron && timezone ? renderField(timezone[0], timezone[1]) : null}
      {rest.map(([name, field]) => renderField(name, field))}
    </>
  );
}

function initialSchedule(cron: string): ScheduleFormValues {
  return {
    time: DEFAULT_TIME,
    weekday: DEFAULT_WEEKDAY,
    scheduleDateTime: "",
    customSchedule: cron,
    ...cronToScheduleFields(cron),
  };
}

function templateScheduleToCron(schedule: ScheduleFormValues): string {
  if (
    !schedule.time &&
    (schedule.frequency === "daily" ||
      schedule.frequency === "weekdays" ||
      schedule.frequency === "weekly")
  ) {
    return "";
  }
  if (schedule.frequency === "custom") return schedule.customSchedule;
  return scheduleToCron(schedule);
}

/**
 * A manifest's `cron` field, edited with the automation editor's frequency
 * tabs instead of as a raw expression. The form still stores the expression;
 * this keeps the tab state the expression alone cannot (a half-typed custom
 * schedule, a time picked before switching to Weekly).
 */
function TemplateScheduleControl({
  cronName,
  timezoneName,
  timezoneField,
  setup,
}: {
  cronName: string;
  timezoneName: string | null;
  timezoneField: SetupFormFieldDefinition | null;
  setup: TemplateSetupState;
}) {
  const cron = fieldText(setup.values[cronName]);
  const [schedule, setSchedule] = useState<ScheduleFormValues>(() =>
    initialSchedule(cron),
  );
  const timezone = timezoneName ? fieldText(setup.values[timezoneName]) : "";
  const deploymentTimezones =
    timezoneName && timezoneField
      ? getFieldOptions(timezoneName, timezoneField, setup.overrides).map(
          (option) => option.value,
        )
      : [];
  const scheduleError = setup.resolveFieldError(cronName);
  const timezoneError = timezoneName
    ? setup.resolveFieldError(timezoneName)
    : undefined;
  const scheduleErrorId = scheduleError
    ? `setup-field-${cronName}-error`
    : undefined;
  const timezoneErrorId = timezoneError
    ? `setup-field-${timezoneName}-error`
    : undefined;

  const update = (patch: Partial<ScheduleFormValues>) => {
    const next = { ...schedule, ...patch };
    // Switching to Custom starts from the schedule already chosen.
    if (patch.frequency === "custom" && schedule.frequency !== "custom") {
      next.customSchedule = templateScheduleToCron(schedule);
    }
    setSchedule(next);
    setup.setFieldValue(cronName, templateScheduleToCron(next));
    setup.handleFieldBlur();
  };

  return (
    <div
      data-testid={`setup-field-${cronName}`}
      className="flex flex-col gap-2"
    >
      <ScheduleFields
        frequency={schedule.frequency}
        time={schedule.time}
        weekday={schedule.weekday}
        scheduleDateTime={schedule.scheduleDateTime}
        timezone={timezone || TIMEZONE_OPTIONS[0]}
        showTimezone={timezoneName !== null}
        scheduleFieldName={cronName}
        timezoneFieldName={timezoneName ?? undefined}
        scheduleErrorId={scheduleErrorId}
        timezoneErrorId={timezoneErrorId}
        customSchedule={schedule.customSchedule}
        frequencies={TEMPLATE_FREQUENCIES}
        timezoneOptions={
          deploymentTimezones.length > 0
            ? deploymentTimezones
            : TIMEZONE_OPTIONS
        }
        setFrequency={(frequency: Frequency) => update({ frequency })}
        setTime={(time) => update({ time })}
        setWeekday={(weekday) => update({ weekday })}
        setScheduleDateTime={(scheduleDateTime) => update({ scheduleDateTime })}
        setCustomSchedule={(customSchedule) => update({ customSchedule })}
        setTimezone={(value) => {
          if (!timezoneName) return;
          setup.setFieldValue(timezoneName, value);
          setup.handleFieldBlur();
        }}
      />
      {scheduleError ? (
        <p
          role="alert"
          id={scheduleErrorId}
          data-testid={scheduleErrorId}
          className="text-xs text-feedback-error"
        >
          {scheduleError}
        </p>
      ) : null}
      {timezoneError ? (
        <p
          role="alert"
          id={timezoneErrorId}
          data-testid={timezoneErrorId}
          className="text-xs text-feedback-error"
        >
          {timezoneError}
        </p>
      ) : null}
    </div>
  );
}

function TemplateOptionsCard({
  forceOpen,
  hint,
  children,
}: {
  forceOpen: boolean;
  hint: string;
  children: React.ReactNode;
}) {
  const { t } = useTranslation("openhands");
  // Open by default so the defaults are visible; a rejected field reopens it
  // if the user collapsed it.
  const [isOpen, setIsOpen] = useState(true);
  const open = isOpen || forceOpen;

  return (
    <section
      data-testid="template-setup-options"
      className="rounded-2xl border border-border bg-surface"
    >
      <button
        type="button"
        data-testid="template-setup-options-toggle"
        aria-expanded={open}
        onClick={() => setIsOpen((current) => !current)}
        className={cn(
          "flex w-full items-center gap-2 px-5 py-3 text-left",
          open && "border-b border-border",
        )}
      >
        <CogIcon className="size-4 text-muted" />
        <span className="flex min-w-0 flex-col">
          <span className="text-sm font-medium text-content">
            {t(I18nKey.TEMPLATE_SETUP$OPTIONS)}
          </span>
          <span className="text-xs text-muted">{hint}</span>
        </span>
        <ChevronDown
          className={cn(
            "ml-auto size-4 text-muted transition-transform",
            !open && "-rotate-90",
          )}
          aria-hidden
        />
      </button>
      {/* Hidden rather than unmounted, so a collapsed field keeps its value
          and its label stays reachable for the local check's error. */}
      <div className={cn("flex flex-col gap-5 px-5 py-5", !open && "hidden")}>
        {children}
      </div>
    </section>
  );
}

/** What the agent can set up as the trigger, from the catalog's trigger kinds. */
function AgentTriggerHint({
  catalogEntry,
}: {
  catalogEntry: RecommendedAutomation | null;
}) {
  const { t } = useTranslation("openhands");
  const kinds = catalogEntry ? getTemplateTriggerKinds(catalogEntry) : [];
  return (
    <div
      data-testid="template-setup-agent-trigger-hint"
      className="flex flex-col gap-2"
    >
      <p className="text-sm text-muted">
        {t(I18nKey.TEMPLATE_SETUP$AGENT_TRIGGER_HINT)}
      </p>
      {kinds.length > 0 ? (
        <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
          <span>{t(I18nKey.TEMPLATE_SETUP$AGENT_TRIGGER_KINDS)}</span>
          {kinds.map((kind) => (
            <span
              key={kind}
              className="inline-flex items-center gap-1 rounded-md bg-surface-raised px-2 py-0.5 text-content"
            >
              {kind === "event" ? (
                <Zap className="size-3.5" aria-hidden />
              ) : (
                <CalendarDays className="size-3.5" aria-hidden />
              )}
              {kind === "event"
                ? t(I18nKey.AUTOMATIONS$DETAIL$TRIGGER_EVENT)
                : t(I18nKey.AUTOMATION_SETUP$SCHEDULE)}
            </span>
          ))}
        </div>
      ) : null}
    </div>
  );
}

/**
 * The slash command the conversation starts with and the skill it loads, as
 * the catalog publishes them. The command and skill name are identifiers and
 * the skill description is the catalog's own copy, so neither is translated.
 */
function AgentSetupDetails({ entry }: { entry: SetupEntry }) {
  const { t } = useTranslation("openhands");
  const command = findAutomationCommand(entry);
  const skill = findAutomationSkill(entry);
  return (
    <dl
      data-testid="template-setup-agent-details"
      className="flex flex-col gap-4"
    >
      {command ? (
        <div className="flex flex-col gap-1">
          <dt className="text-sm text-content">
            {t(I18nKey.TEMPLATE_SETUP$COMMAND)}
          </dt>
          <dd className="flex flex-col gap-1">
            <code
              data-testid="template-setup-agent-command"
              className="w-fit rounded-md bg-surface-raised px-2 py-0.5 font-mono text-xs text-content"
            >
              {command}
            </code>
            <span className="text-xs text-muted">
              {t(I18nKey.TEMPLATE_SETUP$COMMAND_HINT)}
            </span>
          </dd>
        </div>
      ) : null}
      {skill ? (
        <div className="flex flex-col gap-1">
          <dt className="text-sm text-content">
            {t(I18nKey.TEMPLATE_SETUP$SKILL)}
          </dt>
          <dd className="flex flex-col gap-1">
            <code
              data-testid="template-setup-agent-skill"
              className="w-fit rounded-md bg-surface-raised px-2 py-0.5 font-mono text-xs text-content"
            >
              {skill.name}
            </code>
            <span className="text-xs text-muted">{skill.description}</span>
            <span className="text-xs text-muted">
              {t(I18nKey.TEMPLATE_SETUP$SKILL_HINT)}
            </span>
          </dd>
        </div>
      ) : null}
    </dl>
  );
}

/** What the docked call to action says, from where setup stands. */
function getCallToActionState(
  isAgentSetup: boolean,
  isBlocked: boolean,
  isFormComplete: boolean,
): AgentCallToActionState {
  if (isAgentSetup) {
    if (isBlocked) return "build-needs-connections";
    return isFormComplete ? "build" : "build-needs-fields";
  }
  if (isBlocked) return "help-needs-connections";
  return isFormComplete ? "help-ready" : "help-needs-fields";
}
