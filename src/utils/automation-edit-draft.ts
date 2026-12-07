/**
 * Turn a saved automation into the setup-page draft the editor opens.
 *
 * Edit reuses the create form, so the draft has to carry the same fields
 * the panel already knows how to render. `editingAutomationId` is what
 * switches that page from "save draft / create" to "save / test".
 */
import { formatAutomationEventKeys } from "#/api/automation-setup-events";
import {
  type AutomationSetupDraft,
  type AutomationSetupFormPatch,
  type AutomationSetupFrequency,
  type AutomationSetupKind,
} from "#/api/automation-setup-types";
import type { Automation } from "#/types/automation";
import { formatAutomationRepositories } from "#/utils/automation-repo-sources";
import { formatRunBudgetInput } from "#/utils/automation-run-budget";
import {
  formatTimeOfDay,
  parseCronSchedule,
} from "#/utils/automation-schedule";

const HOURLY_CRON = "0 * * * *";
// Prompt and plugin presets bake their repositories into a package the
// service can rebuild; other automations keep them fixed.
const REPOSITORY_UPDATABLE_PRESET_TYPES = new Set(["prompt", "plugin"]);

function setupKind(automation: Automation): AutomationSetupKind {
  if (automation.plugin_spec) return "custom";
  if ((automation.plugins?.length ?? 0) > 0) return "plugin";
  if (!automation.prompt?.trim() && automation.entrypoint) return "custom";
  return "prompt";
}

function canUpdateRepositories(automation: Automation): boolean {
  const presetType = automation.preset_metadata?.preset_type;
  return (
    typeof presetType === "string" &&
    REPOSITORY_UPDATABLE_PRESET_TYPES.has(presetType)
  );
}

/**
 * Map a cron expression onto the setup form's frequency controls.
 *
 * Presets the shared parser already understands (daily, weekdays, weekly)
 * stay presets. Hourly is recognized here because that parser treats
 * `0 * * * *` as custom. Everything else, including one-time dates, stays
 * a raw cron so we do not invent a date the expression does not contain.
 */
// The setup form edits these event-trigger fields; any other field the service
// stored (such as `destination`) is carried through an edit unchanged.
const FORM_EVENT_TRIGGER_FIELDS = new Set(["type", "source", "on", "filter"]);

function eventTriggerExtras(
  trigger: Automation["trigger"],
): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(trigger).filter(
      ([field, value]) =>
        !FORM_EVENT_TRIGGER_FIELDS.has(field) && value !== undefined,
    ),
  );
}

function scheduleFields(
  schedule: string | undefined,
  timezone: string | undefined,
): AutomationSetupFormPatch {
  const raw = schedule?.trim() ?? "";
  const zone = timezone?.trim() ?? "";
  if (raw === HOURLY_CRON) {
    return {
      triggerKind: "cron",
      frequency: "hourly",
      ...(zone ? { timezone: zone } : {}),
    };
  }

  const parsed = parseCronSchedule(raw);
  if (parsed.kind === "custom") {
    return {
      triggerKind: "cron",
      frequency: "custom",
      customSchedule: parsed.raw,
      ...(zone ? { timezone: zone } : {}),
    };
  }

  const frequency: AutomationSetupFrequency = parsed.kind;
  return {
    triggerKind: "cron",
    frequency,
    time: formatTimeOfDay(parsed.hour, parsed.minute),
    ...(frequency === "weekly" ? { weekday: String(parsed.weekday ?? 1) } : {}),
    ...(zone ? { timezone: zone } : {}),
  };
}

/** Form values for one existing automation, ready to store on a conversation. */
export function setupDraftFromAutomation(
  automation: Automation,
): AutomationSetupDraft {
  const kind = setupKind(automation);
  const prompt = automation.prompt ?? "";
  const plugins = (automation.plugins ?? []).filter(
    (plugin) => plugin.trim().length > 0,
  );
  const trigger = automation.trigger;
  const form: AutomationSetupFormPatch = {
    kind,
    name: automation.name,
    prompt,
    repository:
      formatAutomationRepositories(automation.repositories) ||
      (automation.repository ?? ""),
    model: automation.model ?? "",
    agentProfileId: automation.agent_profile_id ?? "",
    ...(automation.plugin_spec
      ? { pluginConfig: JSON.stringify(automation.plugin_spec.config, null, 2) }
      : {}),
    entrypoint: automation.entrypoint ?? "",
    setupScriptPath: automation.setup_script_path ?? "",
    runBudgetUsd: formatRunBudgetInput(automation.max_budget_per_run),
    ...(trigger.type === "event"
      ? {
          triggerKind: "event" as const,
          eventSource: trigger.source ?? "",
          eventKey: formatAutomationEventKeys(trigger.on) ?? "",
          eventFilter: trigger.filter ?? "",
        }
      : scheduleFields(
          trigger.schedule,
          trigger.timezone ?? automation.timezone,
        )),
  };

  if (automation.timeout != null) {
    form.showTimeout = true;
    form.timeoutSeconds = String(automation.timeout);
  }

  const existingEventTrigger =
    trigger.type === "event" ? eventTriggerExtras(trigger) : {};

  return {
    prompt,
    kind,
    editingAutomationId: automation.id,
    ...(automation.plugin_spec
      ? { existingPluginSpec: automation.plugin_spec }
      : {}),
    existingRepositories: automation.repositories ?? [],
    canUpdateRepositories: canUpdateRepositories(automation),
    ...(Object.keys(existingEventTrigger).length > 0
      ? { existingEventTrigger }
      : {}),
    // Only an automation that runs as a person has a visibility to choose.
    ...(automation.visibility && automation.run_as_kind !== "service"
      ? { existingVisibility: automation.visibility }
      : {}),
    // The stored budget, apart from the form's text: it tells whether the
    // service reports one and whether a save would leave a cap in place.
    ...(automation.max_budget_per_run !== undefined
      ? { existingMaxBudgetPerRun: automation.max_budget_per_run }
      : {}),
    ...(kind === "custom" && automation.tarball_path
      ? { existingCustomTarballPath: automation.tarball_path }
      : {}),
    ...(plugins.length > 0 ? { plugins } : {}),
    form,
  };
}
