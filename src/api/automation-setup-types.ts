import type {
  AutomationPluginSpec,
  AutomationRepository,
  AutomationSandboxPolicy,
  AutomationVisibility,
} from "#/types/automation";

export type AutomationSetupKind = "prompt" | "plugin" | "custom";
export type AutomationSetupTriggerKind = "cron" | "event";
export type AutomationSetupFrequency =
  "once" | "hourly" | "daily" | "weekdays" | "weekly" | "custom";
export type AutomationSetupFieldUpdateSource = "agent" | "user";

export interface AutomationSetupFormValues {
  kind: AutomationSetupKind;
  name: string;
  /** Service account id selected for a new automation; empty means the caller. */
  runAsUserId: string;
  /** Factory a new automation is created in; empty means none. */
  factoryId: string;
  /** Who can see the automation; absent means the whole organization. */
  visibility?: AutomationVisibility;
  /** Whether runs reuse one sandbox; absent means a new sandbox each run. */
  sandboxPolicy?: AutomationSandboxPolicy;
  prompt: string;
  repository: string;
  pluginSource: string;
  pluginRef: string;
  pluginList: string;
  pluginConfig: string;
  customCode: string;
  entrypoint: string;
  setupScriptPath: string;
  setupScript: string;
  triggerKind: AutomationSetupTriggerKind;
  frequency: AutomationSetupFrequency;
  time: string;
  scheduleDateTime: string;
  timezone: string;
  weekday: string;
  customSchedule: string;
  eventSource: string;
  eventKey: string;
  eventFilter: string;
  model: string;
  agentProfileId: string;
  showTimeout: boolean;
  timeoutSeconds: string;
}

export type AutomationSetupField = keyof AutomationSetupFormValues;
export type AutomationSetupFormPatch = Partial<AutomationSetupFormValues>;

export interface AutomationSetupFieldMetadata {
  updatedBy: AutomationSetupFieldUpdateSource;
  updatedAt: string;
  userDirty: boolean;
}

export interface AutomationSetupPatchResult {
  applied: AutomationSetupField[];
  skipped: AutomationSetupField[];
  duplicate: boolean;
}

export interface AutomationSetupDraft {
  prompt: string;
  kind: AutomationSetupKind;
  plugins?: string[];
  editingAutomationId?: string;
  serverDraftId?: string;
  /** Request last saved to `serverDraftId`, to tell unsaved edits apart. */
  savedDraftRequestKey?: string;
  materializedAutomationId?: string | null;
  /**
   * The factory the form was opened from. It is the form's starting factory
   * and where Back returns to; the form's own `factoryId` decides where a new
   * automation is created.
   */
  factoryId?: string;
  existingCustomTarballPath?: string;
  existingPluginSpec?: AutomationPluginSpec;
  /** Repositories the edited automation clones, as the service stores them. */
  existingRepositories?: AutomationRepository[];
  /** Whether the edited automation's repositories can be changed in place. */
  canUpdateRepositories?: boolean;
  /**
   * Fields of the edited event trigger that the form does not edit (such as
   * `destination`), sent back unchanged so a save does not reset them.
   */
  existingEventTrigger?: Record<string, unknown>;
  /**
   * The edited automation's visibility. Set only when it can be changed: the
   * automation runs as a person and the service reports its visibility.
   */
  existingVisibility?: AutomationVisibility;
  /**
   * The edited automation's sandbox policy. Set only when it can be changed:
   * the service reports it and the automation does not keep its sandboxes
   * alive, which the service refuses together with reuse.
   */
  existingSandboxPolicy?: AutomationSandboxPolicy;
  /**
   * The form's event key is the GitHub default the setup form generated,
   * not one a person or the agent chose or a saved event trigger stored.
   */
  generatedEventKey?: boolean;
  form?: AutomationSetupFormPatch;
  fieldMetadata?: Partial<
    Record<AutomationSetupField, AutomationSetupFieldMetadata>
  >;
  appliedAgentEventIds?: string[];
}
