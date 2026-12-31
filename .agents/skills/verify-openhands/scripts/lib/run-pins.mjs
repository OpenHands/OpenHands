// The backend versions a run actually serves: the checkout's pins from
// config/defaults.json, replaced by the launch flags that chose another
// backend (--sdk-version/--sdk-ref/--sdk-path, --automation-*). `bug run`
// labels attempts with these, and `bug proof` compares the labels, so a run
// launched with --automation-version must not report the checkout's default.
export function runPins(versions, env) {
  const pins = { ...versions };
  const agentServer =
    env.OH_AGENT_SERVER_VERSION ??
    (env.OH_AGENT_SERVER_GIT_REF && `ref:${env.OH_AGENT_SERVER_GIT_REF}`) ??
    (env.OH_AGENT_SERVER_LOCAL_PATH && `path:${env.OH_AGENT_SERVER_LOCAL_PATH}`);
  const automation =
    env.OH_AUTOMATION_VERSION ??
    (env.OH_AUTOMATION_GIT_REF && `ref:${env.OH_AUTOMATION_GIT_REF}`) ??
    (env.OH_AUTOMATION_LOCAL_PATH && `path:${env.OH_AUTOMATION_LOCAL_PATH}`);
  if (agentServer) pins.agentServer = agentServer;
  if (automation) pins.automation = automation;
  return pins;
}
