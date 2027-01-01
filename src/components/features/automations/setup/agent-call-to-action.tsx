import { useTranslation } from "react-i18next";
import { Bot } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { I18nKey } from "#/i18n/declaration";

/**
 * Where setup stands, which decides what the call to action says.
 *
 * `build-*` states are for a setup only an agent can finish: its button is the
 * way forward and waits for what the agent needs. `help-*` states are for a
 * form the user can create from: Create Automation is the way forward and the
 * button only starts a conversation to help.
 */
export type AgentCallToActionState =
  | "build"
  | "build-needs-connections"
  | "build-needs-fields"
  | "help"
  | "help-needs-connections"
  | "help-needs-fields"
  | "help-ready";

interface CallToActionCopy {
  title: I18nKey;
  body: I18nKey;
  button: I18nKey;
}

const BUILD_COPY = {
  title: I18nKey.TEMPLATE_SETUP$AGENT_CTA_TITLE,
  button: I18nKey.TEMPLATE_SETUP$AGENT_CTA_BUTTON,
};

const HELP_BUTTON = I18nKey.TEMPLATE_SETUP$HELP_CTA_BUTTON;

const COPY: Record<AgentCallToActionState, CallToActionCopy> = {
  build: { ...BUILD_COPY, body: I18nKey.TEMPLATE_SETUP$AGENT_CTA_BODY },
  "build-needs-connections": {
    ...BUILD_COPY,
    body: I18nKey.TEMPLATE_SETUP$AGENT_CTA_NEEDS_CONNECTIONS,
  },
  "build-needs-fields": {
    ...BUILD_COPY,
    body: I18nKey.TEMPLATE_SETUP$AGENT_CTA_NEEDS_FIELDS,
  },
  help: {
    title: I18nKey.AUTOMATION_SETUP$DOCKED_COMPOSER_PLACEHOLDER,
    body: I18nKey.AUTOMATION_SETUP$HELP_CTA_BODY,
    button: HELP_BUTTON,
  },
  "help-needs-connections": {
    title: I18nKey.TEMPLATE_SETUP$HELP_CTA_CONNECTIONS_TITLE,
    body: I18nKey.TEMPLATE_SETUP$HELP_CTA_CONNECTIONS_BODY,
    button: HELP_BUTTON,
  },
  "help-needs-fields": {
    title: I18nKey.TEMPLATE_SETUP$HELP_CTA_FIELDS_TITLE,
    body: I18nKey.TEMPLATE_SETUP$HELP_CTA_FIELDS_BODY,
    button: HELP_BUTTON,
  },
  "help-ready": {
    title: I18nKey.TEMPLATE_SETUP$HELP_CTA_READY_TITLE,
    body: I18nKey.TEMPLATE_SETUP$HELP_CTA_READY_BODY,
    button: HELP_BUTTON,
  },
};

export function isAgentCallToActionWaiting(state: AgentCallToActionState) {
  return state === "build-needs-connections" || state === "build-needs-fields";
}

/**
 * The docked card at the foot of every setup view that hands setup to an
 * agent: the template page and the New Automation form.
 */
export function AgentCallToAction({
  state,
  isDisabled = false,
  isPending = false,
  onStart,
}: {
  state: AgentCallToActionState;
  /** Busy elsewhere on the page; the state decides the rest. */
  isDisabled?: boolean;
  isPending?: boolean;
  onStart: () => void;
}) {
  const { t } = useTranslation("openhands");
  const copy = COPY[state];
  const isBuild = state.startsWith("build");

  return (
    <section
      data-testid="agent-call-to-action"
      data-state={state}
      className="flex flex-wrap items-center gap-4 rounded-2xl border border-border bg-surface px-5 py-4 shadow-lg"
    >
      <Bot className="size-5 shrink-0 text-muted" aria-hidden />
      {/* At phone width the text keeps a readable column and the button wraps
          below it, instead of squeezing the text beside the button. */}
      <div className="flex min-w-48 flex-1 flex-col gap-1">
        <h3 className="text-sm font-medium text-content">{t(copy.title)}</h3>
        <p
          data-testid="agent-call-to-action-body"
          className="text-xs text-muted"
        >
          {t(copy.body)}
        </p>
      </div>
      <BrandButton
        type="button"
        variant={isBuild ? "primary" : "secondary"}
        testId="agent-call-to-action-start"
        isDisabled={isDisabled || isAgentCallToActionWaiting(state)}
        aria-busy={isPending}
        onClick={onStart}
      >
        {t(copy.button)}
      </BrandButton>
    </section>
  );
}
