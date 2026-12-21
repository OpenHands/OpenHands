import {
  FactoryPage,
  requireAutomationInterface,
} from "#/components/features/factories/factory-page";

export const clientLoader = requireAutomationInterface;

export default function FactoryDescription() {
  return <FactoryPage section="description" />;
}
