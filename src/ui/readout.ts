// A read-only value an agent can see in the bridge's snapshot, like a lookup or speech result.
import { definePrimitive } from '@ui-sdk/core';
import { createParts } from '@ui-sdk/react/primitive';

type ReadoutOptions = { value?: unknown };

const readout = definePrimitive({
  name: 'readout',
  options: { value: 'value' },
  controlled: ['value'],
  state: (options: ReadoutOptions) => ({ value: options.value ?? null }),
  sync: (options) => (options.value === undefined ? {} : { value: options.value }),
  api: () => ({}),
  slots: (slot) => ({ root: slot({ role: 'group' }) }),
  agent: { actions: [] },
});

export const Readout = createParts(readout, { root: 'section' }).Root;
