import { useState } from "react";
import { useTranslation } from "react-i18next";
import { Plus } from "lucide-react";
import { BrandButton } from "#/components/features/settings/brand-button";
import { useStartAutomationSetup } from "#/hooks/use-start-automation-setup";
import { I18nKey } from "#/i18n/declaration";
import { useSearchParams } from "react-router";
import { useAutomationSubPageNav } from "#/components/features/automations/dashboard/use-automation-sub-page-nav";
import { RecommendedAutomationsLauncher } from "#/components/features/automations/recommended-automations-launcher";
import { SearchInput } from "#/components/features/automations/search-input";
import {
  EMPTY_TEMPLATE_FILTERS,
  type TemplateFilters,
} from "#/components/features/automations/template-filter-chips";
import { ManifestSubpageLayout } from "#/components/features/manifest/manifest-subpage-layout";
import { getTemplatesPageSpec } from "#/manifests/automation-interface";

/**
 * The templates sub-page. It exists only while the admitted interface
 * manifest declares it — like a setup route for an id no entry claims, an
 * undeclared page is a 404 rendered by the layout's error boundary.
 */
export const clientLoader = () => {
  if (!getTemplatesPageSpec()) {
    throw new Response(null, { status: 404, statusText: "Not Found" });
  }
  return null;
};

export default function AutomationTemplates() {
  const { t } = useTranslation("openhands");
  const { startSetup } = useStartAutomationSetup();
  const [searchParams] = useSearchParams();
  // The Marketplace opens a template here by name.
  const [searchQuery, setSearchQuery] = useState(
    () => searchParams.get("q") ?? "",
  );
  const [filters, setFilters] = useState<TemplateFilters>(
    EMPTY_TEMPLATE_FILTERS,
  );
  const spec = getTemplatesPageSpec();
  const nav = useAutomationSubPageNav();

  if (!spec || !nav) return null;

  return (
    <ManifestSubpageLayout
      heading={nav.heading}
      navTestIdBase="automations-navbar"
      items={nav.items}
    >
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="min-w-0 flex-1 basis-64">
          <h1 className="text-xl font-semibold text-content">{spec.title}</h1>
          <p className="mt-1 text-sm text-muted">{spec.description}</p>
        </div>
        <BrandButton
          type="button"
          variant="primary"
          onClick={startSetup}
          startContent={<Plus className="size-4" aria-hidden />}
        >
          {t(I18nKey.AUTOMATIONS$CREATE_AUTOMATION_BUTTON)}
        </BrandButton>
      </div>
      <div className="w-full">
        <SearchInput value={searchQuery} onChange={setSearchQuery} />
      </div>
      <RecommendedAutomationsLauncher
        query={searchQuery}
        onClearQuery={() => setSearchQuery("")}
        filters={filters}
        onFiltersChange={setFilters}
      />
    </ManifestSubpageLayout>
  );
}
