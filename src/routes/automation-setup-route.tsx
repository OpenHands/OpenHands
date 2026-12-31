import { replace, useLoaderData, useNavigate } from "react-router";
import { Route } from "./+types/automation-setup-route";
import {
  automationListPath,
  AUTOMATION_EDITOR_PATH,
  automationTemplatesPath,
  getTemplatesPageSpec,
  hasAutomationInterface,
} from "#/manifests/automation-interface";
import {
  LEGACY_CUSTOM_AUTOMATION_ID,
  SETUP_REGISTRY,
} from "#/manifests/manifest-sources";
import { TemplateSetupPage } from "#/components/features/manifest/template-setup-page";

/**
 * Setup for one catalog entry.
 *
 * The path is not declared by the manifest: it is the same shape for every
 * entry, so the host derives it from the id. An id no entry claims — or one
 * whose manifest failed admission — is a 404, which the layout's existing
 * error boundary renders.
 */
export const clientLoader = ({ params, request }: Route.ClientLoaderArgs) => {
  if (
    hasAutomationInterface() &&
    params.automationId === LEGACY_CUSTOM_AUTOMATION_ID
  ) {
    return replace(`${AUTOMATION_EDITOR_PATH}${new URL(request.url).search}`);
  }

  const entry = SETUP_REGISTRY.findById(params.automationId ?? "");

  // Setup submits against the interface manifest's endpoints, so without an
  // admitted manifest the page has nothing to submit to either.
  if (!entry || !hasAutomationInterface()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }

  return { automationId: entry.id };
};

export default function AutomationSetupRoute() {
  const { automationId } = useLoaderData<typeof clientLoader>();
  const navigate = useNavigate();

  const entry = SETUP_REGISTRY.findById(automationId);
  if (!entry) return null;

  // Templates are picked from the templates page when the interface declares
  // one, and from the list otherwise; back returns to wherever that is.
  const backTo = getTemplatesPageSpec()
    ? automationTemplatesPath()
    : automationListPath();

  return (
    <TemplateSetupPage
      // A different template is a different form, not an edit of this one.
      key={entry.id}
      entry={entry}
      backTo={backTo}
      onDone={() => navigate(backTo, { replace: true })}
    />
  );
}
