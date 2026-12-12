import { useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { AlertTriangle, Play, ShieldCheck, Trash2 } from "lucide-react";
import { useTranslation } from "react-i18next";
import AutomationService, {
  type AutomationPluginSource,
} from "#/api/automation-service/automation-service.api";
import { BrandButton } from "#/components/features/settings/brand-button";
import { MarkdownRenderer } from "#/components/features/markdown/markdown-renderer";
import { BackNavButton } from "#/components/shared/buttons/back-nav-button";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { AUTOMATION_DETAIL_QUERY_KEY } from "#/hooks/query/use-automation-detail";
import { FACTORIES_QUERY_KEY } from "#/hooks/query/use-factories";
import { useAutomationPermissions } from "#/hooks/use-automation-permissions";
import { I18nKey } from "#/i18n/declaration";
import { hasAutomationInterface } from "#/manifests/automation-interface";
import type { Automation, Factory } from "#/types/automation";
import { getApiErrorMessage } from "#/utils/api-error-message";

const DEFAULT_INPUTS = '{\n  "repository": "OpenHands/OpenHands"\n}';
const DEFAULT_OUTCOME_BODY =
  `\n{\n  "values": [\n    {"key": "reviews_posted", "type": "number", "value": 2},\n    {"key": "reviews_posted", "type": "number", "value": 3}\n  ]\n}`.trim();
const DEFAULT_SOURCE = "github:OpenHands/extensions";
const DEFAULT_REPO_PATH = "factories/pr-review";
const DEFAULT_REF = "main";

export const clientLoader = () => {
  if (!hasAutomationInterface()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }
  return null;
};

type ResultState = {
  title: string;
  status: "success" | "error";
  data: unknown;
  timestamp: string;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function parseJsonObject(value: string, message: string) {
  const parsed = JSON.parse(value) as unknown;
  if (!isRecord(parsed)) throw new Error(message);
  return parsed;
}

function readFactoryId(value: unknown): string | null {
  if (!isRecord(value)) return null;
  if (typeof value.id === "string") return value.id;
  if (isRecord(value.factory) && typeof value.factory.id === "string") {
    return value.factory.id;
  }
  return null;
}

function getFactoryDescription(factory: Factory | undefined): string | null {
  if (!factory) return null;
  if (typeof factory.description === "string") return factory.description;
  const raw = factory as unknown as Record<string, unknown>;
  return typeof raw.description_markdown === "string"
    ? raw.description_markdown
    : null;
}

function getPluginSourceUrl(source: string): string | null {
  const trimmed = source.trim();
  const githubPrefix = "github:";
  if (trimmed.startsWith(githubPrefix)) {
    const repo = trimmed.slice(githubPrefix.length);
    return repo ? `https://github.com/${repo}` : null;
  }
  if (trimmed.startsWith("https://github.com/")) return trimmed;
  return null;
}

function normalizeError(error: unknown, fallback: string) {
  const summary = getApiErrorMessage(error, fallback);
  if (!isRecord(error)) return { message: summary };
  const response = isRecord(error.response) ? error.response : null;
  return { message: summary, status: response?.status, detail: response?.data };
}

function Field({
  label,
  children,
}: {
  label: string;
  children: React.ReactNode;
}) {
  return (
    <label className="flex flex-col gap-1 text-sm font-medium text-content">
      <span>{label}</span>
      {children}
    </label>
  );
}

function TextInput({
  testId,
  value,
  onChange,
}: {
  testId: string;
  value: string;
  onChange: (value: string) => void;
}) {
  return (
    <input
      data-testid={testId}
      value={value}
      onChange={(event) => onChange(event.target.value)}
      className="rounded-lg border border-border bg-background px-3 py-2 text-sm text-content outline-none focus:border-primary focus:ring-1 focus:ring-primary"
    />
  );
}

function JsonPanel({ result }: { result: ResultState }) {
  return (
    <article className="rounded-xl border border-border bg-base-secondary p-4">
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <h3 className="text-sm font-semibold text-content">{result.title}</h3>
        <span
          className={
            result.status === "success"
              ? "rounded-full bg-success-soft px-2 py-0.5 text-xs text-success-soft-foreground"
              : "rounded-full bg-danger-soft px-2 py-0.5 text-xs text-danger-soft-foreground"
          }
        >
          {result.status}
        </span>
      </div>
      <p className="mb-2 text-xs text-muted">{result.timestamp}</p>
      <pre className="max-h-112 overflow-auto whitespace-pre-wrap break-words rounded-lg bg-background p-3 text-xs text-content">
        {JSON.stringify(result.data, null, 2)}
      </pre>
    </article>
  );
}

function Section({
  title,
  children,
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section className="rounded-2xl border border-border bg-background p-5 shadow-sm">
      <h2 className="mb-4 text-lg font-semibold text-content">{title}</h2>
      {children}
    </section>
  );
}

export default function FactorySpecQa() {
  const { t } = useTranslation("openhands");
  const active = useActiveBackend();
  const permissions = useAutomationPermissions();
  const queryClient = useQueryClient();
  const [source, setSource] = useState(DEFAULT_SOURCE);
  const [repoPath, setRepoPath] = useState(DEFAULT_REPO_PATH);
  const [ref, setRef] = useState(DEFAULT_REF);
  const [inputsJson, setInputsJson] = useState(DEFAULT_INPUTS);
  const [factoryName, setFactoryName] = useState("PRD-228 QA Factory");
  const [identifier, setIdentifier] = useState("prd-228-qa-factory");
  const [factoryId, setFactoryId] = useState("");
  const [automationId, setAutomationId] = useState("");
  const [updateMode, setUpdateMode] = useState<"repull" | "plugin">("repull");
  const [confirmDestructive, setConfirmDestructive] = useState(false);
  const [mutationsEnabled, setMutationsEnabled] = useState(false);
  const [outcomeKey, setOutcomeKey] = useState("reviews_posted");
  const [streamName, setStreamName] = useState("code-review");
  const [operation, setOperation] = useState("sum");
  const [outcomeBodyJson, setOutcomeBodyJson] = useState(DEFAULT_OUTCOME_BODY);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [results, setResults] = useState<ResultState[]>([]);

  const factoryQuery = useQuery({
    queryKey: [
      "factory-spec-qa",
      "factory",
      factoryId,
      active.backend.id,
      active.orgId,
    ],
    queryFn: () => AutomationService.getFactory(factoryId),
    enabled: false,
    retry: false,
    meta: { disableToast: true },
  });
  const membersQuery = useQuery({
    queryKey: [
      "factory-spec-qa",
      "members",
      factoryId,
      active.backend.id,
      active.orgId,
    ],
    queryFn: () =>
      AutomationService.listAutomations({ factoryId, limit: 100, offset: 0 }),
    enabled: false,
    retry: false,
    meta: { disableToast: true },
  });

  const plugin = (): AutomationPluginSource => ({
    source: source.trim(),
    ...(repoPath.trim() ? { repo_path: repoPath.trim() } : {}),
    ...(ref.trim() ? { ref: ref.trim() } : {}),
  });
  const automationPluginPatch = () => {
    const nextPlugin = plugin();
    return {
      source: nextPlugin.source,
      ...(nextPlugin.repo_path ? { repo_path: nextPlugin.repo_path } : {}),
      ...(nextPlugin.ref ? { ref: nextPlugin.ref } : {}),
    };
  };
  const inputs = () =>
    parseJsonObject(inputsJson, t(I18nKey.FACTORY_SPEC_QA$INVALID_JSON));
  const outcomeBody = () =>
    parseJsonObject(outcomeBodyJson, t(I18nKey.FACTORY_SPEC_QA$INVALID_JSON));
  const updateRequest = () => ({
    ...(updateMode === "repull"
      ? { mode: "repull" as const }
      : { plugin: plugin() }),
    ...(confirmDestructive ? { confirm_destructive: true } : {}),
  });

  const record = (
    title: string,
    status: ResultState["status"],
    data: unknown,
  ) => {
    setResults((current) => [
      { title, status, data, timestamp: new Date().toISOString() },
      ...current.slice(0, 11),
    ]);
  };

  const run = async (title: string, action: () => Promise<unknown>) => {
    setBusyAction(title);
    try {
      const data = await action();
      record(title, "success", data ?? { ok: true });
      return data;
    } catch (error) {
      record(
        title,
        "error",
        normalizeError(error, t(I18nKey.FACTORY_SPEC_QA$REQUEST_FAILED)),
      );
      return null;
    } finally {
      setBusyAction(null);
    }
  };

  const runMutation = (title: string, action: () => Promise<unknown>) => {
    if (!mutationsEnabled) {
      record(title, "error", {
        message: t(I18nKey.FACTORY_SPEC_QA$MUTATIONS_DISABLED),
      });
      return Promise.resolve(null);
    }
    return run(title, action);
  };

  async function refreshFactory() {
    if (!factoryId.trim()) return;
    setBusyAction("load-factory");
    try {
      const [factoryResult, membersResult] = await Promise.all([
        factoryQuery.refetch(),
        membersQuery.refetch(),
      ]);
      record(t(I18nKey.FACTORY_SPEC_QA$LOAD_FACTORY), "success", {
        factory: factoryResult.data,
        automations: membersResult.data,
      });
    } catch (error) {
      record(
        t(I18nKey.FACTORY_SPEC_QA$LOAD_FACTORY),
        "error",
        normalizeError(error, t(I18nKey.FACTORY_SPEC_QA$REQUEST_FAILED)),
      );
    } finally {
      setBusyAction(null);
    }
  }

  const install = async () => {
    const data = await runMutation(t(I18nKey.FACTORY_SPEC_QA$INSTALL), () =>
      AutomationService.createFactorySpec({
        name: factoryName.trim(),
        identifier: identifier.trim(),
        plugin: plugin(),
        inputs: inputs(),
      }),
    );
    const nextFactoryId = readFactoryId(data);
    if (nextFactoryId) setFactoryId(nextFactoryId);
    await queryClient.invalidateQueries({ queryKey: FACTORIES_QUERY_KEY });
  };

  const createOutcomeFactory = async () => {
    const data = await runMutation(
      t(I18nKey.FACTORY_SPEC_QA$CREATE_OUTCOME_FACTORY),
      () =>
        AutomationService.createFactory(`${factoryName.trim()} outcomes`, {
          [outcomeKey.trim()]: { type: "number" },
        }),
    );
    const nextFactoryId = readFactoryId(data);
    if (nextFactoryId) setFactoryId(nextFactoryId);
    await queryClient.invalidateQueries({ queryKey: FACTORIES_QUERY_KEY });
  };

  const installOutcomeAutomation = async () => {
    const data = await runMutation(
      t(I18nKey.FACTORY_SPEC_QA$INSTALL_OUTCOME_AUTOMATION),
      () =>
        AutomationService.createPluginSpecAutomation({
          name: `${factoryName.trim()} outcome probe`,
          plugin: plugin(),
          config: inputs(),
          factory_id: factoryId.trim(),
          trigger: { type: "cron", schedule: "0 9 * * *", timezone: "UTC" },
        }),
    );
    if (
      isRecord(data) &&
      isRecord(data.automation) &&
      typeof data.automation.id === "string"
    ) {
      setAutomationId(data.automation.id);
    }
    if (factoryId.trim()) await refreshFactory();
  };

  const submitOutcome = async () => {
    await runMutation(t(I18nKey.FACTORY_SPEC_QA$SUBMIT_OUTCOME), () =>
      AutomationService.submitAutomationOutcome(
        automationId.trim(),
        outcomeBody(),
      ),
    );
  };

  const runMemberMutation = async (
    title: string,
    action: () => Promise<unknown>,
  ) => {
    await runMutation(title, action);
    if (automationId.trim()) {
      await queryClient.invalidateQueries({
        queryKey: [...AUTOMATION_DETAIL_QUERY_KEY, automationId.trim()],
      });
    }
  };

  const description = getFactoryDescription(factoryQuery.data);
  const members = membersQuery.data?.automations ?? [];
  const canManage = permissions.canManage && !permissions.isLoading;
  const canUseMutations = canManage && mutationsEnabled;
  const sourceUrl = getPluginSourceUrl(source);

  return (
    <div className="min-h-full bg-base-secondary">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 p-6">
        <BackNavButton to="/automations" testId="factory-spec-qa-back">
          {t(I18nKey.FACTORY_SPEC_QA$BACK)}
        </BackNavButton>
        <header className="rounded-2xl border border-border bg-background p-5">
          <p className="text-xs font-semibold uppercase tracking-wide text-muted">
            {t(I18nKey.FACTORY_SPEC_QA$ACTIVE_BACKEND)}: {active.backend.name} ·{" "}
            {active.backend.kind} · {active.backend.host}
          </p>
          <h1 className="mt-2 text-2xl font-semibold text-content">
            {t(I18nKey.FACTORY_SPEC_QA$TITLE)}
          </h1>
          <p className="mt-2 max-w-3xl text-sm text-muted">
            {t(I18nKey.FACTORY_SPEC_QA$SUBTITLE)}
          </p>
        </header>

        <div className="rounded-2xl border border-warning/40 bg-warning-soft p-4 text-sm text-warning-soft-foreground">
          <div className="flex items-start gap-3">
            <AlertTriangle
              className="mt-0.5 size-5 shrink-0 text-warning"
              aria-hidden
            />
            <div>
              <h2 className="font-semibold">
                {t(I18nKey.FACTORY_SPEC_QA$WARNING_TITLE)}
              </h2>
              <p className="mt-1 text-muted">
                {t(I18nKey.FACTORY_SPEC_QA$WARNING)}
              </p>
              <label className="mt-3 flex items-center gap-2 font-medium text-content">
                <input
                  type="checkbox"
                  checked={mutationsEnabled}
                  onChange={(event) =>
                    setMutationsEnabled(event.target.checked)
                  }
                />
                {t(I18nKey.FACTORY_SPEC_QA$MUTATION_ACK_LABEL)}
              </label>
              {!canManage ? (
                <p className="mt-2 text-xs text-feedback-error">
                  {t(I18nKey.FACTORY_SPEC_QA$MANAGE_REQUIRED)}
                </p>
              ) : null}
            </div>
          </div>
        </div>

        <div className="grid gap-6 lg:grid-cols-2">
          <Section title={t(I18nKey.FACTORY_SPEC_QA$FACTORY_PREVIEW)}>
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$PLUGIN_SOURCE)}>
                <TextInput
                  testId="factory-spec-source"
                  value={source}
                  onChange={setSource}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$PLUGIN_REPO_PATH)}>
                <TextInput
                  testId="factory-spec-repo-path"
                  value={repoPath}
                  onChange={setRepoPath}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$PLUGIN_REF)}>
                <TextInput
                  testId="factory-spec-ref"
                  value={ref}
                  onChange={setRef}
                />
              </Field>
              <div className="rounded-xl border border-border bg-base-secondary p-3 text-sm text-content">
                <p className="font-medium">
                  {t(I18nKey.FACTORY_SPEC_QA$SOURCE_LINK_PATH)}
                </p>
                {sourceUrl ? (
                  <a
                    href={sourceUrl}
                    target="_blank"
                    rel="noreferrer"
                    className="mt-1 block break-all text-primary underline-offset-2 hover:underline"
                  >
                    {sourceUrl}
                  </a>
                ) : (
                  <p className="mt-1 break-all text-muted">{source.trim()}</p>
                )}
                {repoPath.trim() ? (
                  <p className="mt-1 break-all text-xs text-muted">
                    {t(I18nKey.FACTORY_SPEC_QA$PATH_LABEL)}: {repoPath.trim()}
                  </p>
                ) : null}
              </div>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$INPUTS_JSON)}>
                <textarea
                  data-testid="factory-spec-inputs"
                  value={inputsJson}
                  onChange={(event) => setInputsJson(event.target.value)}
                  rows={6}
                  className="rounded-lg border border-border bg-background px-3 py-2 font-mono text-sm text-content outline-none focus:border-primary focus:ring-1 focus:ring-primary"
                />
              </Field>
              <BrandButton
                type="button"
                variant="secondary"
                testId="factory-spec-preflight"
                isDisabled={busyAction !== null}
                onClick={() =>
                  void run(t(I18nKey.FACTORY_SPEC_QA$PRE_FLIGHT), () =>
                    AutomationService.factorySpecPreflight({
                      plugin: plugin(),
                      inputs: inputs(),
                    }),
                  )
                }
              >
                {t(I18nKey.FACTORY_SPEC_QA$PRE_FLIGHT)}
              </BrandButton>
            </div>
          </Section>

          <Section title={t(I18nKey.FACTORY_SPEC_QA$INSTALL_MUTATION)}>
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$NAME)}>
                <TextInput
                  testId="factory-spec-name"
                  value={factoryName}
                  onChange={setFactoryName}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$IDENTIFIER)}>
                <TextInput
                  testId="factory-spec-identifier"
                  value={identifier}
                  onChange={setIdentifier}
                />
              </Field>
              <BrandButton
                type="button"
                variant="primary"
                testId="factory-spec-install"
                isDisabled={!canUseMutations || busyAction !== null}
                onClick={() => void install()}
              >
                {t(I18nKey.FACTORY_SPEC_QA$INSTALL)}
              </BrandButton>
            </div>
          </Section>
        </div>

        <Section title={t(I18nKey.FACTORY_SPEC_QA$MEMBER_PROTECTION)}>
          <div className="grid gap-4 lg:grid-cols-2">
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$FACTORY_ID)}>
                <TextInput
                  testId="factory-spec-factory-id"
                  value={factoryId}
                  onChange={setFactoryId}
                />
              </Field>
              <div className="flex flex-wrap gap-2">
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-load-factory"
                  isDisabled={busyAction !== null || !factoryId.trim()}
                  onClick={() => void refreshFactory()}
                >
                  {t(I18nKey.FACTORY_SPEC_QA$LOAD_FACTORY)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-generic-rename-factory"
                  isDisabled={
                    !canUseMutations || !factoryId.trim() || busyAction !== null
                  }
                  onClick={() =>
                    void runMutation(
                      t(I18nKey.FACTORY_SPEC_QA$GENERIC_RENAME_FACTORY),
                      () =>
                        AutomationService.renameFactory(
                          factoryId.trim(),
                          `${factoryName.trim()} generic rename probe`,
                        ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$GENERIC_RENAME_FACTORY)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="danger"
                  testId="factory-spec-generic-delete-factory"
                  isDisabled={
                    !canUseMutations || !factoryId.trim() || busyAction !== null
                  }
                  onClick={() =>
                    void runMutation(
                      t(I18nKey.FACTORY_SPEC_QA$GENERIC_DELETE_FACTORY),
                      () => AutomationService.deleteFactory(factoryId.trim()),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$GENERIC_DELETE_FACTORY)}
                </BrandButton>
              </div>
              <div className="rounded-xl border border-border bg-base-secondary p-4">
                <h3 className="mb-2 text-sm font-semibold text-content">
                  {t(I18nKey.FACTORY_SPEC_QA$FACTORY_DESCRIPTION)}
                </h3>
                {description ? (
                  <>
                    <p className="mb-3 text-xs text-muted">
                      {t(I18nKey.FACTORY_SPEC_QA$DESCRIPTION_BYTES, {
                        count: new TextEncoder().encode(description).length,
                      })}
                    </p>
                    <div
                      data-testid="factory-spec-description"
                      className="rounded-lg border border-border bg-background p-3"
                    >
                      <MarkdownRenderer
                        content={description}
                        includeStandard
                        includeHeadings
                      />
                    </div>
                  </>
                ) : (
                  <p className="text-sm text-muted">
                    {t(I18nKey.FACTORY_SPEC_QA$NO_DESCRIPTION)}
                  </p>
                )}
              </div>
            </div>
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$AUTOMATION_ID)}>
                <TextInput
                  testId="factory-spec-automation-id"
                  value={automationId}
                  onChange={setAutomationId}
                />
              </Field>
              <p className="rounded-lg border border-border bg-base-secondary p-3 text-sm text-muted">
                {t(I18nKey.FACTORY_SPEC_QA$GENERIC_EDIT_NOTE)}
              </p>
              <div className="flex flex-wrap gap-2">
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-try-detach"
                  isDisabled={
                    !canUseMutations ||
                    !automationId.trim() ||
                    busyAction !== null
                  }
                  startContent={<ShieldCheck className="size-4" aria-hidden />}
                  onClick={() =>
                    void runMemberMutation(
                      t(I18nKey.FACTORY_SPEC_QA$TRY_DETACH),
                      () =>
                        AutomationService.updateAutomation(
                          automationId.trim(),
                          {
                            factory_id: null,
                          },
                        ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$TRY_DETACH)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-try-plugin-patch"
                  isDisabled={
                    !canUseMutations ||
                    !automationId.trim() ||
                    busyAction !== null
                  }
                  onClick={() =>
                    void runMemberMutation(
                      t(I18nKey.FACTORY_SPEC_QA$TRY_PLUGIN_PATCH),
                      () =>
                        AutomationService.updateAutomation(
                          automationId.trim(),
                          {
                            plugin: automationPluginPatch(),
                          },
                        ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$TRY_PLUGIN_PATCH)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-dispatch-member"
                  isDisabled={
                    !canUseMutations ||
                    !automationId.trim() ||
                    busyAction !== null
                  }
                  startContent={<Play className="size-4" aria-hidden />}
                  onClick={() =>
                    void runMemberMutation(
                      t(I18nKey.FACTORY_SPEC_QA$DISPATCH_MEMBER),
                      () =>
                        AutomationService.dispatchAutomation(
                          automationId.trim(),
                        ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$DISPATCH_MEMBER)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="danger"
                  testId="factory-spec-try-delete-member"
                  isDisabled={
                    !canUseMutations ||
                    !automationId.trim() ||
                    busyAction !== null
                  }
                  startContent={<Trash2 className="size-4" aria-hidden />}
                  onClick={() =>
                    void runMemberMutation(
                      t(I18nKey.FACTORY_SPEC_QA$TRY_DELETE_MEMBER),
                      () =>
                        AutomationService.deleteAutomation(automationId.trim()),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$TRY_DELETE_MEMBER)}
                </BrandButton>
              </div>
              <div className="rounded-xl border border-border bg-base-secondary p-4">
                <h3 className="mb-2 text-sm font-semibold text-content">
                  {t(I18nKey.FACTORY_SPEC_QA$MEMBERS)}
                </h3>
                {members.length ? (
                  <ul className="grid gap-2">
                    {members.map((automation: Automation) => (
                      <li
                        key={automation.id}
                        className="rounded-lg border border-border bg-background p-3 text-sm text-content"
                      >
                        <button
                          type="button"
                          className="break-all text-left font-medium underline-offset-2 hover:underline"
                          onClick={() => setAutomationId(automation.id)}
                        >
                          {automation.name}
                        </button>
                        <p className="mt-1 break-all text-xs text-muted">
                          {automation.id}
                        </p>
                      </li>
                    ))}
                  </ul>
                ) : (
                  <p className="text-sm text-muted">
                    {t(I18nKey.FACTORY_SPEC_QA$NO_MEMBERS)}
                  </p>
                )}
              </div>
            </div>
          </div>
        </Section>

        <div className="grid gap-6 lg:grid-cols-2">
          <Section title={t(I18nKey.FACTORY_SPEC_QA$UPDATE_DELETE)}>
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$UPDATE_MODE)}>
                <select
                  data-testid="factory-spec-update-mode"
                  value={updateMode}
                  onChange={(event) =>
                    setUpdateMode(event.target.value as "repull" | "plugin")
                  }
                  className="rounded-lg border border-border bg-background px-3 py-2 text-sm text-content outline-none focus:border-primary focus:ring-1 focus:ring-primary"
                >
                  <option value="repull">
                    {t(I18nKey.FACTORY_SPEC_QA$REPULL)}
                  </option>
                  <option value="plugin">
                    {t(I18nKey.FACTORY_SPEC_QA$USE_PLUGIN)}
                  </option>
                </select>
              </Field>
              <label className="flex items-center gap-2 text-sm font-medium text-content">
                <input
                  type="checkbox"
                  checked={confirmDestructive}
                  onChange={(event) =>
                    setConfirmDestructive(event.target.checked)
                  }
                />
                {t(I18nKey.FACTORY_SPEC_QA$CONFIRM_DESTRUCTIVE)}
              </label>
              <div className="flex flex-wrap gap-2">
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-update-preflight"
                  isDisabled={!factoryId.trim() || busyAction !== null}
                  onClick={() =>
                    void run(t(I18nKey.FACTORY_SPEC_QA$UPDATE_PREFLIGHT), () =>
                      AutomationService.factorySpecUpdatePreflight(
                        factoryId.trim(),
                        updateRequest(),
                      ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$UPDATE_PREFLIGHT)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="primary"
                  testId="factory-spec-apply-update"
                  isDisabled={
                    !canUseMutations || !factoryId.trim() || busyAction !== null
                  }
                  onClick={() =>
                    void runMutation(
                      t(I18nKey.FACTORY_SPEC_QA$APPLY_UPDATE),
                      () =>
                        AutomationService.updateFactorySpec(
                          factoryId.trim(),
                          updateRequest(),
                        ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$APPLY_UPDATE)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="danger"
                  testId="factory-spec-delete"
                  isDisabled={
                    !canUseMutations || !factoryId.trim() || busyAction !== null
                  }
                  onClick={() =>
                    void runMutation(
                      t(I18nKey.FACTORY_SPEC_QA$DELETE_FACTORY_SPEC),
                      () =>
                        AutomationService.deleteFactorySpec(factoryId.trim()),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$DELETE_FACTORY_SPEC)}
                </BrandButton>
              </div>
            </div>
          </Section>

          <Section title={t(I18nKey.FACTORY_SPEC_QA$OUTCOME_STREAM)}>
            <div className="grid gap-3">
              <Field label={t(I18nKey.FACTORY_SPEC_QA$OUTCOME_KEY)}>
                <TextInput
                  testId="factory-spec-outcome-key"
                  value={outcomeKey}
                  onChange={setOutcomeKey}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$STREAM_NAME)}>
                <TextInput
                  testId="factory-spec-stream-name"
                  value={streamName}
                  onChange={setStreamName}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$OPERATION)}>
                <TextInput
                  testId="factory-spec-operation"
                  value={operation}
                  onChange={setOperation}
                />
              </Field>
              <Field label={t(I18nKey.FACTORY_SPEC_QA$OUTCOME_BODY_JSON)}>
                <textarea
                  data-testid="factory-spec-outcome-body"
                  value={outcomeBodyJson}
                  onChange={(event) => setOutcomeBodyJson(event.target.value)}
                  rows={6}
                  className="rounded-lg border border-border bg-background px-3 py-2 font-mono text-sm text-content outline-none focus:border-primary focus:ring-1 focus:ring-primary"
                />
              </Field>
              <div className="flex flex-wrap gap-2">
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-create-outcome-factory"
                  isDisabled={
                    !canUseMutations ||
                    !outcomeKey.trim() ||
                    busyAction !== null
                  }
                  onClick={() => void createOutcomeFactory()}
                >
                  {t(I18nKey.FACTORY_SPEC_QA$CREATE_OUTCOME_FACTORY)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-install-outcome-automation"
                  isDisabled={
                    !canUseMutations || !factoryId.trim() || busyAction !== null
                  }
                  onClick={() => void installOutcomeAutomation()}
                >
                  {t(I18nKey.FACTORY_SPEC_QA$INSTALL_OUTCOME_AUTOMATION)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-submit-outcome"
                  isDisabled={
                    !canUseMutations ||
                    !automationId.trim() ||
                    busyAction !== null
                  }
                  onClick={() => void submitOutcome()}
                >
                  {t(I18nKey.FACTORY_SPEC_QA$SUBMIT_OUTCOME)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-plugin-outcome-preflight"
                  isDisabled={busyAction !== null}
                  onClick={() =>
                    void run(
                      t(I18nKey.FACTORY_SPEC_QA$PLUGIN_OUTCOME_PREFLIGHT),
                      () => AutomationService.pluginSpecPreflight(plugin()),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$PLUGIN_OUTCOME_PREFLIGHT)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-read-values"
                  isDisabled={!factoryId.trim() || busyAction !== null}
                  onClick={() =>
                    void run(t(I18nKey.FACTORY_SPEC_QA$READ_VALUES), () =>
                      AutomationService.getFactoryOutcomeValues(
                        factoryId.trim(),
                        {
                          key: outcomeKey.trim(),
                          streamName: streamName.trim(),
                        },
                      ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$READ_VALUES)}
                </BrandButton>
                <BrandButton
                  type="button"
                  variant="secondary"
                  testId="factory-spec-read-aggregate"
                  isDisabled={
                    !factoryId.trim() ||
                    !outcomeKey.trim() ||
                    !operation.trim() ||
                    busyAction !== null
                  }
                  onClick={() =>
                    void run(t(I18nKey.FACTORY_SPEC_QA$READ_AGGREGATE), () =>
                      AutomationService.getFactoryOutcomeAggregate(
                        factoryId.trim(),
                        {
                          key: outcomeKey.trim(),
                          operation: operation.trim(),
                          streamName: streamName.trim(),
                        },
                      ),
                    )
                  }
                >
                  {t(I18nKey.FACTORY_SPEC_QA$READ_AGGREGATE)}
                </BrandButton>
              </div>
            </div>
          </Section>
        </div>

        <Section title={t(I18nKey.FACTORY_SPEC_QA$RESULTS)}>
          {results.length ? (
            <div className="grid gap-3">
              {results.map((result) => (
                <JsonPanel
                  key={`${result.timestamp}-${result.title}`}
                  result={result}
                />
              ))}
            </div>
          ) : (
            <p className="text-sm text-muted">
              {t(I18nKey.FACTORY_SPEC_QA$NO_RESULTS)}
            </p>
          )}
        </Section>
      </div>
    </div>
  );
}
