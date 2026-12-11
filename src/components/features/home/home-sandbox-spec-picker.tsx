import { useSelect } from "downshift";
import { ChevronDown } from "lucide-react";
import { useTranslation } from "react-i18next";
import type { CloudSandboxSpec } from "#/api/cloud/sandbox-service.types";
import { I18nKey } from "#/i18n/declaration";
import {
  dropdownMenuListClassName,
  dropdownMenuRowClassName,
} from "#/utils/dropdown-classes";
import { cn } from "#/utils/utils";

interface SandboxOption {
  id: string | null;
  label: string;
}

export function HomeSandboxSpecPicker({
  specs,
  orgDefaultId,
  value,
  onChange,
  disabled,
}: {
  specs: CloudSandboxSpec[];
  orgDefaultId?: string | null;
  value: string | null;
  onChange: (id: string | null) => void;
  disabled: boolean;
}) {
  const { t } = useTranslation("openhands");
  const label = t(I18nKey.HOME$SANDBOX_SPEC);
  const orgDefault = specs.find((spec) => spec.id === orgDefaultId);
  const defaultOption: SandboxOption = {
    id: null,
    label: orgDefault
      ? t(I18nKey.HOME$SANDBOX_ORG_DEFAULT, {
          name: orgDefault.name || orgDefault.id,
        })
      : t(I18nKey.HOME$SANDBOX_USE_DEFAULT),
  };
  const items: SandboxOption[] = [
    defaultOption,
    ...specs.map((spec) => ({ id: spec.id, label: spec.name || spec.id })),
  ];
  const selected = items.find((option) => option.id === value) || defaultOption;
  const {
    isOpen,
    getToggleButtonProps,
    getMenuProps,
    getItemProps,
    highlightedIndex,
  } = useSelect({
    items,
    selectedItem: selected,
    itemToString: (option) => option?.label ?? "",
    onSelectedItemChange: ({ selectedItem }) => onChange(selectedItem?.id ?? null),
  });

  return (
    <div className="relative inline-flex min-w-0">
      <button
        {...getToggleButtonProps({ "aria-label": label, disabled })}
        type="button"
        data-testid="home-sandbox-spec-picker"
        className="inline-flex min-w-0 items-center gap-2 rounded-pill border border-border-input px-2.5 py-1 text-sm text-contrast hover:border-muted disabled:opacity-50"
      >
        <span className="truncate">
          {label} · {selected.label}
        </span>
        <ChevronDown size={14} aria-hidden="true" />
      </button>
      <ul
        {...getMenuProps()}
        className={cn(
          dropdownMenuListClassName,
          "absolute top-full z-30 mt-1 max-h-60 min-w-52 overflow-auto rounded-lg border border-border-input bg-tertiary p-1",
          !isOpen && "hidden",
        )}
      >
        {isOpen &&
          items.map((option, index) => (
            <li
              key={option.id ?? ""}
              {...getItemProps({ item: option, index })}
              className={cn(
                dropdownMenuRowClassName,
                "cursor-pointer px-2 py-1.5 text-sm",
                highlightedIndex === index && "bg-tertiary-alt",
              )}
            >
              {option.label}
            </li>
          ))}
      </ul>
    </div>
  );
}
