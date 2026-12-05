// UI SDK agent bridge. Created before the first render so it sees every component as it mounts.
import { createAgent, registerTools } from '@ui-sdk/react/agent';

export const agent = createAgent();
Object.assign(window, { uiAgent: agent });

// The browser's own agent may do everything a person can, except steps the page marks with data-agent-confirm.
export const unregisterUiTools = registerTools(agent, { allow: (step) => !step.confirm });
