// Footprint sampler for a process tree (root pid and all descendants), sudoless.
// Each line: [ms, [[pid, ppid, startAbs, cpuNs, rss, physFootprint, intervalMaxFootprint, lifetimeMaxFootprint, energyNj], ...], hostCoreSeconds]
// intervalMaxFootprint is the kernel's exact peak since the previous sample (reset after each read when the kernel
// allows it), so short spikes between samples are not missed.
#include <libproc.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <sys/resource.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

int proc_reset_footprint_interval(pid_t pid);

typedef struct { pid_t pid, parent; int included; } Entry;

static double now_ms(void) { struct timespec t; clock_gettime(CLOCK_REALTIME, &t); return t.tv_sec * 1000.0 + t.tv_nsec / 1e6; }

int main(int argc, char **argv) {
    if (argc < 2 || atoi(argv[1]) <= 0) return 2;
    pid_t root = atoi(argv[1]);
    int interval_us = argc > 2 ? atoi(argv[2]) * 1000 : 100000;
    mach_timebase_info_data_t tb;
    if (mach_timebase_info(&tb) || !tb.denom) return 1;
    int capacity = proc_listallpids(NULL, 0) + 2048;
    mach_port_t host = mach_host_self();
    long tps = sysconf(_SC_CLK_TCK);
    pid_t *pids = calloc(capacity, sizeof(pid_t));
    Entry *e = calloc(capacity, sizeof(Entry));
    if (!pids || !e) return 1;
    for (;;) {
        int count = proc_listallpids(pids, capacity * sizeof(pid_t));
        if (count < 1 || count >= capacity) return 1;
        for (int i = 0; i < count; i++) {
            struct proc_bsdshortinfo info = {0};
            proc_pidinfo(pids[i], PROC_PIDT_SHORTBSDINFO, 0, &info, sizeof(info));
            e[i] = (Entry){pids[i], info.pbsi_ppid, pids[i] == root};
        }
        int changed;
        do { changed = 0;
            for (int i = 0; i < count; i++) { if (e[i].included) continue;
                for (int j = 0; j < count; j++) if (e[j].included && e[i].parent == e[j].pid) { e[i].included = 1; changed = 1; break; } }
        } while (changed);
        printf("[%.3f,[", now_ms());
        int comma = 0;
        for (int i = 0; i < count; i++) {
            if (!e[i].included) continue;
            struct rusage_info_v6 u = {0};
            if (proc_pid_rusage(e[i].pid, RUSAGE_INFO_V6, (rusage_info_t *)&u)) continue;
            proc_reset_footprint_interval(e[i].pid);
            double cpu = ((double)u.ri_user_time + u.ri_system_time) * tb.numer / tb.denom;
            printf("%s[%d,%d,%llu,%.0f,%llu,%llu,%llu,%llu,%llu]", comma ? "," : "", e[i].pid, e[i].parent, u.ri_proc_start_abstime, cpu,
                u.ri_resident_size, u.ri_phys_footprint, u.ri_interval_max_phys_footprint, u.ri_lifetime_max_phys_footprint, u.ri_energy_nj);
            comma = 1;
        }
        host_cpu_load_info_data_t load = {0};
        mach_msg_type_number_t n = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(host, HOST_CPU_LOAD_INFO, (host_info_t)&load, &n) == KERN_SUCCESS && tps > 0)
            printf("],%.6f]\n", ((double)load.cpu_ticks[CPU_STATE_USER] + load.cpu_ticks[CPU_STATE_SYSTEM] + load.cpu_ticks[CPU_STATE_NICE]) / tps);
        else puts("],null]");
        fflush(stdout);
        usleep(interval_us);
    }
}
