import {
  FactoryPage,
  requireAutomationInterface,
} from "#/components/features/factories/factory-page";

export const clientLoader = requireAutomationInterface;

export default function FactoryOverview() {
  return <FactoryPage section="overview" />;
}
