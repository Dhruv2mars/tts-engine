// Generic lane scheduler for batched autoregressive models. Model knowledge lives in the adapter:
//   open(jobs) -> batch           prefill `jobs` as lanes 0..n-1
//   step(batch, slots) -> results one batched step; slots[i] is lane i's job (null = idle lane, keep it finite);
//                                 results[i] = { frame?, done? } for every live lane
//   drop(batch, keep)             keep only lanes `keep` (exact when no op mixes lanes)
//   canJoin(batch, job), join(batch, lane, job)   optional: put a queued job into a finished lane
// Schedules: 'pad' keeps finished lanes stepping, 'shrink' slices them out, 'refill' gives them the next
// queued job and shrinks once the queue is empty. Jobs run in groups of `lanes` ('all' = one group).
export async function runLanes(jobs, adapter, { lanes = 1, schedule = 'shrink', order = 'text', emit, end, tick = () => {} }) {
  if (!['pad', 'shrink', 'refill'].includes(schedule)) throw new Error('unknown schedule: ' + schedule);
  if (schedule === 'refill' && !adapter.join) throw new Error('this model cannot refill lanes');
  const width = lanes === 'all' ? jobs.length : Math.max(1, Math.min(jobs.length, Number(lanes) || 1));
  const queue = order === 'longest' ? [...jobs].sort((a, b) => b.cost - a.cost) : [...jobs];
  const stats = { groups: 0, steps: 0, laneSteps: 0, idleLaneSteps: 0, joins: 0, drops: 0 };
  while (queue.length) {
    let slots = queue.splice(0, width);
    const batch = await adapter.open(slots);
    stats.groups++;
    while (slots.some(Boolean)) {
      const results = await adapter.step(batch, slots);
      stats.steps++;
      stats.laneSteps += slots.length;
      let finished = false;
      slots.forEach((job, i) => {
        if (!job) { stats.idleLaneSteps++; return; }
        const r = results[i];
        if (r.frame) emit(job, r.frame);
        if (r.done) { end(job); slots[i] = null; finished = true; }
      });
      tick();
      if (!finished) continue;
      if (schedule === 'refill') {
        for (let i = 0; i < slots.length && queue.length; i++) {
          if (slots[i] || !adapter.canJoin(batch, queue[0])) continue;
          slots[i] = queue.shift();
          await adapter.join(batch, i, slots[i]);
          stats.joins++;
        }
      }
      if (schedule !== 'pad') {
        const keep = slots.flatMap((job, i) => (job ? [i] : []));
        if (keep.length && keep.length < slots.length) {
          adapter.drop(batch, keep);
          slots = keep.map((i) => slots[i]);
          stats.drops++;
        }
      }
    }
  }
  return stats;
}
