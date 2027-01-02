import { INTEGRATION_CATALOG } from "@openhands/extensions/integrations";

/** "create_invoice" and "createInvoice" both read "Create invoice". */
export function humanizeName(name: string): string {
  const words = name
    .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
    .replace(/[_.\-/]+/g, " ")
    .trim()
    .toLowerCase();
  return words.charAt(0).toUpperCase() + words.slice(1);
}

/** The names an installed connector's tools can start with. */
const CONNECTOR_PREFIXES: { prefix: string; name: string }[] =
  INTEGRATION_CATALOG.flatMap((entry) => {
    const servers = new Set([entry.id]);
    for (const option of entry.connectionOptions) {
      if (option.provider === "mcp" && option.transport?.kind === "stdio")
        servers.add(option.transport.serverName);
    }
    return [...servers].map((server) => ({
      prefix: `${server}_`,
      name: entry.name,
    }));
  }).sort((a, b) => b.prefix.length - a.prefix.length);

/**
 * What a call of a connector's tool is, in words a person can check: which
 * connector, and which action. With several connectors the agent server names
 * a tool `<server>_<tool>`; a tool without a known prefix has no connector
 * name here.
 */
export function describeConnectorCall(toolName: string): {
  connector: string | null;
  action: string;
} {
  const match = CONNECTOR_PREFIXES.find(({ prefix }) =>
    toolName.startsWith(prefix),
  );
  return {
    connector: match?.name ?? null,
    action: humanizeName(
      match ? toolName.slice(match.prefix.length) : toolName,
    ),
  };
}
