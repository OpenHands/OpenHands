import { useRef, useState, type FormEvent } from "react";
import { useInfiniteQuery, useQueryClient } from "@tanstack/react-query";
import { useTranslation } from "react-i18next";
import AutomationService, {
  type CustomWebhook,
  type CustomWebhookUpdateRequest,
} from "#/api/automation-service/automation-service.api";
import { getActiveBackend } from "#/api/backend-registry/active-store";
import { DeleteConfirmationModal } from "#/components/features/automations/delete-confirmation-modal";
import { EditEventSourceModal } from "#/components/features/automations/edit-event-source-modal";
import { useAutomationSubPageNav } from "#/components/features/automations/dashboard/use-automation-sub-page-nav";
import { ManifestSubpageLayout } from "#/components/features/manifest/manifest-subpage-layout";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useActiveBackend } from "#/contexts/active-backend-context";
import { AUTOMATION_WEBHOOK_QUERY_KEYS } from "#/hooks/query/query-keys";
import { getErrorStatus } from "#/hooks/query/use-settings";
import { useAutomationPermissions } from "#/hooks/use-automation-permissions";
import { I18nKey } from "#/i18n/declaration";
import { getEventsPageSpec } from "#/manifests/automation-interface";
import { getApiErrorMessage } from "#/utils/api-error-message";
import { copyToClipboard } from "#/utils/copy-to-clipboard";

const PAGE_SIZE = 50;

type CustomWebhookSignatureScheme =
  "hmac_sha256_hex" | "standard_webhooks" | "slack_v0";

const DEFAULT_SIGNATURE_SCHEME: CustomWebhookSignatureScheme =
  "hmac_sha256_hex";
const DEFAULT_EVENT_KEY_EXPR = "type";
const DEFAULT_SIGNATURE_HEADER = "X-Signature-256";
const SLACK_EVENT_KEY_EXPR = "event.type";
const SLACK_SIGNATURE_HEADER = "X-Slack-Signature";

export const clientLoader = () => {
  if (!getEventsPageSpec()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }
  return null;
};

function EventsContent({
  scope,
  title,
  description,
}: {
  scope: readonly [string, string | null, number];
  title: string;
  description: string;
}) {
  const { t } = useTranslation("openhands");
  const queryClient = useQueryClient();
  const {
    canView,
    canManage,
    isLoading: permissionsLoading,
  } = useAutomationPermissions();
  const [isFormOpen, setFormOpen] = useState(false);
  const [isCreating, setCreating] = useState(false);
  const [createError, setCreateError] = useState<string | null>(null);
  const [generatedSecret, setGeneratedSecret] = useState<string | null>(null);
  const [copyMessage, setCopyMessage] = useState<string | null>(null);
  const [suppliedSecretNotice, setSuppliedSecretNotice] = useState(false);
  const [signatureScheme, setSignatureScheme] =
    useState<CustomWebhookSignatureScheme>(DEFAULT_SIGNATURE_SCHEME);
  const [signatureHeader, setSignatureHeader] = useState(
    DEFAULT_SIGNATURE_HEADER,
  );
  const [eventKeyExpr, setEventKeyExpr] = useState(DEFAULT_EVENT_KEY_EXPR);
  const isSlackV0 = signatureScheme === "slack_v0";
  const [action, setAction] = useState<{
    kind: "edit" | "delete";
    source: CustomWebhook;
  } | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [actionNotice, setActionNotice] = useState<string | null>(null);
  const [isMutating, setMutating] = useState(false);
  const mutationLock = useRef(false);
  const queryKey = AUTOMATION_WEBHOOK_QUERY_KEYS.forScope(...scope);
  const list = useInfiniteQuery({
    queryKey,
    queryFn: ({ pageParam }) =>
      AutomationService.listCustomWebhooks({
        limit: PAGE_SIZE,
        offset: pageParam,
      }),
    initialPageParam: 0,
    getNextPageParam: (lastPage, _pages, lastOffset) =>
      lastOffset + lastPage.webhooks.length < lastPage.total &&
      lastPage.webhooks.length > 0
        ? lastOffset + lastPage.webhooks.length
        : undefined,
    enabled: !permissionsLoading && canView,
    retry: (count, error) =>
      count < 1 && ![403, 404].includes(getErrorStatus(error) ?? 0),
    meta: { disableToast: true },
  });
  const sources = list.data?.pages.flatMap((page) => page.webhooks) ?? [];
  const canWrite =
    !permissionsLoading &&
    canView &&
    canManage &&
    !!list.data &&
    ![403, 404].includes(getErrorStatus(list.error) ?? 0);

  function openAction(kind: "edit" | "delete", source: CustomWebhook) {
    if (!canWrite || mutationLock.current) return;
    setActionError(null);
    setActionNotice(null);
    setAction({ kind, source });
  }

  function cancelAction() {
    if (!mutationLock.current) setAction(null);
  }

  async function mutateSource(patch?: CustomWebhookUpdateRequest) {
    if (!canWrite || !action || mutationLock.current) return;
    const active = getActiveBackend();
    if (
      active.backend.id !== scope[0] ||
      active.orgId !== scope[1] ||
      (active.backend.connectionRevision ?? 0) !== scope[2]
    )
      return;

    const editing = action.kind === "edit";
    if (editing && (!patch || Object.keys(patch).length === 0)) {
      setAction(null);
      return;
    }
    mutationLock.current = true;
    setMutating(true);
    setActionError(null);
    try {
      if (editing && patch) {
        await AutomationService.updateCustomWebhook(
          action.source.id,
          patch,
          active,
        );
      } else {
        await AutomationService.deleteCustomWebhook(action.source.id, active);
      }
      await queryClient.invalidateQueries({ queryKey, exact: true });
      setAction(null);
    } catch (error) {
      const status = getErrorStatus(error);
      if (status === 404) {
        await queryClient.invalidateQueries({ queryKey, exact: true });
        setAction(null);
        setActionNotice(t(I18nKey.AUTOMATIONS$EVENTS$SOURCE_GONE));
      } else {
        const fallback = t(
          editing
            ? I18nKey.AUTOMATIONS$EVENTS$EDIT_ERROR
            : I18nKey.AUTOMATIONS$EVENTS$DELETE_ERROR,
        );
        setActionError(
          status === 403
            ? t(I18nKey.AUTOMATIONS$EVENTS$MANAGE_REQUIRED)
            : editing && [400, 422].includes(status ?? 0)
              ? getApiErrorMessage(error, fallback)
              : fallback,
        );
      }
    } finally {
      mutationLock.current = false;
      setMutating(false);
    }
  }

  async function copy(value: string) {
    if (await copyToClipboard(value)) {
      setCopyMessage(t(I18nKey.AUTOMATIONS$EVENTS$COPIED));
    } else {
      setCopyMessage(t(I18nKey.AUTOMATIONS$EVENTS$COPY_FAILED));
    }
  }

  function resetCustomWebhookFields() {
    setSignatureScheme(DEFAULT_SIGNATURE_SCHEME);
    setSignatureHeader(DEFAULT_SIGNATURE_HEADER);
    setEventKeyExpr(DEFAULT_EVENT_KEY_EXPR);
  }

  function changeSignatureScheme(next: CustomWebhookSignatureScheme) {
    setSignatureScheme(next);
    if (next === "slack_v0") {
      setSignatureHeader(SLACK_SIGNATURE_HEADER);
      setEventKeyExpr(SLACK_EVENT_KEY_EXPR);
      return;
    }
    // Leaving Slack v0 only rewrites the values it prefilled, so a header or
    // expression the user typed themselves survives the switch.
    setSignatureHeader((current) =>
      current === SLACK_SIGNATURE_HEADER ? DEFAULT_SIGNATURE_HEADER : current,
    );
    setEventKeyExpr((current) =>
      current === SLACK_EVENT_KEY_EXPR ? DEFAULT_EVENT_KEY_EXPR : current,
    );
  }

  async function create(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canManage || isCreating) return;
    const form = event.currentTarget;
    const data = new FormData(form);
    const secret = String(data.get("webhook_secret") ?? "");
    if (isSlackV0 && !secret.trim()) return;
    setCreating(true);
    setCreateError(null);
    try {
      const result = await AutomationService.createCustomWebhook({
        name: String(data.get("name") ?? "").trim(),
        source: String(data.get("source") ?? "").trim(),
        event_key_expr: eventKeyExpr.trim(),
        signature_header: signatureHeader.trim(),
        signature_scheme: signatureScheme,
        ...(secret ? { webhook_secret: secret } : {}),
      });
      form.reset();
      resetCustomWebhookFields();
      setFormOpen(false);
      setGeneratedSecret(result.webhook_secret || null);
      setSuppliedSecretNotice(!!secret && !result.webhook_secret);
      setCopyMessage(null);
      void queryClient.invalidateQueries({ queryKey });
    } catch (error) {
      const fallback = t(I18nKey.AUTOMATIONS$EVENTS$CREATE_ERROR);
      setCreateError(
        getErrorStatus(error) === 409
          ? t(I18nKey.AUTOMATIONS$EVENTS$CONFLICT)
          : getErrorStatus(error) === 422
            ? getApiErrorMessage(error, fallback)
            : fallback,
      );
    } finally {
      setCreating(false);
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <div
        data-testid="automation-events-header"
        className="flex flex-wrap items-start justify-between gap-4"
      >
        <div className="min-w-0 flex-1 basis-64">
          <h1 className="text-xl font-semibold text-content">{title}</h1>
          <p className="mt-1 text-sm text-muted">{description}</p>
        </div>
        {canWrite && (
          <BrandButton
            type="button"
            variant="secondary"
            testId="automation-events-create-toggle"
            className="shrink-0 whitespace-nowrap"
            aria-expanded={isFormOpen}
            onClick={() => {
              setFormOpen((open) => !open);
              setCreateError(null);
              resetCustomWebhookFields();
            }}
          >
            {t(
              isFormOpen
                ? I18nKey.BUTTON$CANCEL
                : I18nKey.AUTOMATIONS$EVENTS$ADD,
            )}
          </BrandButton>
        )}
      </div>
      <p
        role="note"
        className="rounded-lg border border-border p-4 text-sm text-content"
      >
        {t(I18nKey.AUTOMATIONS$EVENTS$REACHABILITY_WARNING)}
      </p>
      {generatedSecret && (
        <section role="alert" className="rounded-lg border border-border p-4">
          <h2 className="font-semibold">
            {t(I18nKey.AUTOMATIONS$EVENTS$SECRET_TITLE)}
          </h2>
          <p className="text-sm">{t(I18nKey.AUTOMATIONS$EVENTS$SECRET_ONCE)}</p>
          <code className="block break-all py-2">{generatedSecret}</code>
          <div className="flex flex-wrap gap-2">
            <BrandButton
              type="button"
              variant="secondary"
              onClick={() => copy(generatedSecret)}
            >
              {t(I18nKey.BUTTON$COPY)}
            </BrandButton>
            <BrandButton
              type="button"
              variant="secondary"
              onClick={() => {
                setGeneratedSecret(null);
                setCopyMessage(null);
              }}
            >
              {t(I18nKey.AUTOMATIONS$EVENTS$DONE)}
            </BrandButton>
          </div>
          {copyMessage && <p role="status">{copyMessage}</p>}
        </section>
      )}
      {actionNotice && <p role="status">{actionNotice}</p>}
      {canWrite && action?.kind === "edit" && (
        <EditEventSourceModal
          source={action.source}
          error={actionError}
          isSaving={isMutating}
          onCancel={cancelAction}
          onSave={(patch) => void mutateSource(patch)}
        />
      )}
      {canWrite && action?.kind === "delete" && (
        <DeleteConfirmationModal
          isOpen
          automationName={action.source.name}
          title={t(I18nKey.AUTOMATIONS$EVENTS$DELETE_CONFIRM_TITLE)}
          message={t(I18nKey.AUTOMATIONS$EVENTS$DELETE_CONFIRM_MESSAGE, {
            name: action.source.name,
          })}
          confirmLabel={t(I18nKey.BUTTON$DELETE)}
          isConfirming={isMutating}
          error={actionError}
          onCancel={cancelAction}
          onConfirm={() => void mutateSource()}
        />
      )}
      {permissionsLoading || (canView && list.isPending) ? (
        <p role="status">{t(I18nKey.AUTOMATIONS$EVENTS$LOADING)}</p>
      ) : !canView || getErrorStatus(list.error) === 403 ? (
        <p role="alert">{t(I18nKey.AUTOMATIONS$EVENTS$FETCH_ERROR)}</p>
      ) : getErrorStatus(list.error) === 404 ? (
        <p role="alert">{t(I18nKey.AUTOMATIONS$EVENTS$UNSUPPORTED)}</p>
      ) : list.isError && !list.data ? (
        <div>
          <p role="alert">{t(I18nKey.AUTOMATIONS$EVENTS$FETCH_ERROR)}</p>
          <BrandButton
            type="button"
            variant="secondary"
            className="mt-2"
            onClick={() => void list.refetch()}
          >
            {t(I18nKey.AUTOMATIONS$ERROR_RETRY)}
          </BrandButton>
        </div>
      ) : (
        <>
          {list.isError && (
            <div>
              <p role="alert">{t(I18nKey.AUTOMATIONS$EVENTS$FETCH_ERROR)}</p>
              <BrandButton
                type="button"
                variant="secondary"
                className="mt-2"
                onClick={() => void list.refetch()}
              >
                {t(I18nKey.AUTOMATIONS$ERROR_RETRY)}
              </BrandButton>
            </div>
          )}
          {canWrite && isFormOpen && (
            <form
              onSubmit={create}
              autoComplete="off"
              className="flex flex-col gap-4 rounded-lg border border-border p-4"
            >
              <label className="flex flex-col gap-1 text-sm">
                {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_NAME)}
                <input
                  name="name"
                  required
                  maxLength={500}
                  className="rounded border border-border p-2"
                />
              </label>
              <div className="flex flex-col gap-1 text-sm">
                <label htmlFor="webhook-source-id">
                  {t(I18nKey.AUTOMATIONS$EVENTS$SOURCE)}
                </label>
                <input
                  id="webhook-source-id"
                  name="source"
                  required
                  pattern="[a-z0-9]([a-z0-9\-]{0,48}[a-z0-9])?"
                  maxLength={50}
                  placeholder={t(I18nKey.AUTOMATIONS$EVENTS$SOURCE_PLACEHOLDER)}
                  aria-describedby="webhook-source-help"
                  className="rounded border border-border p-2"
                />
                <span id="webhook-source-help" className="text-muted">
                  {t(I18nKey.AUTOMATIONS$EVENTS$SOURCE_HELP)}
                </span>
              </div>
              <label className="flex flex-col gap-1 text-sm">
                {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_EVENT_KEY_EXPR)}
                <input
                  name="event_key_expr"
                  value={eventKeyExpr}
                  onChange={(event) => setEventKeyExpr(event.target.value)}
                  required
                  maxLength={500}
                  className="rounded border border-border p-2"
                />
              </label>
              <label className="flex flex-col gap-1 text-sm">
                {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_HEADER)}
                <input
                  name="signature_header"
                  value={signatureHeader}
                  onChange={(event) => setSignatureHeader(event.target.value)}
                  required
                  maxLength={100}
                  className="rounded border border-border p-2"
                />
              </label>
              <div className="flex flex-col gap-1 text-sm">
                <label htmlFor="webhook-signature-scheme-id">
                  {t(I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME)}
                </label>
                <select
                  id="webhook-signature-scheme-id"
                  name="signature_scheme"
                  value={signatureScheme}
                  onChange={(event) =>
                    changeSignatureScheme(
                      event.target.value as CustomWebhookSignatureScheme,
                    )
                  }
                  className="rounded border border-border p-2"
                >
                  <option value="hmac_sha256_hex">
                    {t(
                      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_HMAC,
                    )}
                  </option>
                  <option value="standard_webhooks">
                    {t(
                      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_STANDARD,
                    )}
                  </option>
                  <option value="slack_v0">
                    {t(
                      I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SIGNATURE_SCHEME_SLACK,
                    )}
                  </option>
                </select>
              </div>
              <label className="flex flex-col gap-1 text-sm">
                {t(
                  isSlackV0
                    ? I18nKey.AUTOMATIONS$EVENTS$SLACK_SIGNING_SECRET
                    : I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SECRET,
                )}
                <input
                  name="webhook_secret"
                  type="password"
                  required={isSlackV0}
                  pattern={isSlackV0 ? ".*\\S.*" : undefined}
                  minLength={8}
                  maxLength={255}
                  autoComplete="new-password"
                  className="rounded border border-border p-2"
                />
                <span className="text-muted">
                  {t(
                    isSlackV0
                      ? I18nKey.AUTOMATIONS$EVENTS$SLACK_SIGNING_SECRET_HELP
                      : I18nKey.AUTOMATION_SETUP$CUSTOM_WEBHOOK_SECRET_HELP,
                  )}
                </span>
              </label>
              {createError && (
                <p role="alert" className="text-status-error">
                  {createError}
                </p>
              )}
              <BrandButton
                type="submit"
                variant="primary"
                isDisabled={isCreating}
                aria-busy={isCreating}
                className="self-start"
              >
                {t(I18nKey.AUTOMATIONS$EVENTS$ADD)}
              </BrandButton>
            </form>
          )}
          {suppliedSecretNotice && (
            <p role="status">
              {t(I18nKey.AUTOMATIONS$EVENTS$CREATED_WITH_OWN_SECRET)}
            </p>
          )}
          {sources.length === 0 ? (
            <p className="text-sm text-muted">
              {t(I18nKey.AUTOMATIONS$EVENTS$EMPTY)}
            </p>
          ) : (
            <ul className="flex flex-col gap-3">
              {sources.map((source) => (
                <li
                  key={source.id}
                  className="rounded-lg border border-border p-4"
                >
                  <div className="break-words font-semibold text-content">
                    {source.name}
                  </div>
                  <div className="text-sm text-muted">
                    {source.source} ·{" "}
                    {source.enabled
                      ? t(I18nKey.AUTOMATIONS$ACTIVE)
                      : t(I18nKey.AUTOMATIONS$INACTIVE)}
                  </div>
                  <code className="block break-all py-2 text-sm">
                    {source.webhook_url}
                  </code>
                  <div className="flex flex-wrap gap-2">
                    <BrandButton
                      type="button"
                      variant="secondary"
                      onClick={() => copy(source.webhook_url)}
                    >
                      {t(I18nKey.AUTOMATIONS$EVENTS$COPY_URL)}
                    </BrandButton>
                    {canWrite && (
                      <>
                        <BrandButton
                          type="button"
                          variant="secondary"
                          onClick={() => openAction("edit", source)}
                        >
                          {t(I18nKey.BUTTON$EDIT)}
                        </BrandButton>
                        <BrandButton
                          type="button"
                          variant="secondary"
                          onClick={() => openAction("delete", source)}
                        >
                          {t(I18nKey.BUTTON$DELETE)}
                        </BrandButton>
                      </>
                    )}
                  </div>
                </li>
              ))}
            </ul>
          )}
          {list.hasNextPage && (
            <BrandButton
              type="button"
              variant="secondary"
              isDisabled={list.isFetchingNextPage}
              className="self-start"
              onClick={() => list.fetchNextPage()}
            >
              {t(I18nKey.AUTOMATIONS$EVENTS$LOAD_MORE)}
            </BrandButton>
          )}
          {copyMessage && !generatedSecret && (
            <p role="status">{copyMessage}</p>
          )}
        </>
      )}
    </div>
  );
}

export default function AutomationEvents() {
  const { backend, orgId } = useActiveBackend();
  const spec = getEventsPageSpec();
  const nav = useAutomationSubPageNav();
  if (!spec || !nav) return null;
  return (
    <ManifestSubpageLayout
      heading={nav.heading}
      navTestIdBase="automations-navbar"
      items={nav.items}
    >
      <EventsContent
        key={`${backend.id}:${orgId}:${backend.connectionRevision ?? 0}`}
        scope={[backend.id, orgId, backend.connectionRevision ?? 0]}
        title={spec.title}
        description={spec.description}
      />
    </ManifestSubpageLayout>
  );
}
