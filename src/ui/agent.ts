// UI SDK agent bridge (window.uiAgent). Created before the first render so it sees every component as it mounts.
import { createAgent } from '@ui-sdk/react/agent';

export const agent = createAgent();
Object.assign(window, { uiAgent: agent });
