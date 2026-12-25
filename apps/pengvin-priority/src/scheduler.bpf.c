#include <linux/types.h>
#include <linux/bpf.h>
#include <bpf/bpf_helpers.h>
#include <bpf/bpf_tracing.h>
#include <bpf/bpf_core_read.h>
#include "shared.h"

typedef _Bool bool;
typedef __u8 u8;
typedef __u16 u16;
typedef __u32 u32;
typedef __u64 u64;
typedef __s32 s32;
typedef __s64 s64;

#define WEAK __ksym __weak
#define PF_KTHREAD 0x00200000
#define POLICY_IDLE 5
#define NICE_0 120
#define WEIGHT_0 100
#define US 1000ULL
#define MS 1000000ULL

char LICENSE[] SEC("license") = "GPL";

struct cpumask;

struct sched_ext_entity {
   u32 flags;
   u32 weight;
   u64 slice;
} __attribute__((preserve_access_index));

struct task_struct {
   int pid;
   int tgid;
   unsigned int flags;
   int static_prio;
   unsigned int policy;
   int nr_cpus_allowed;
   const struct cpumask *cpus_ptr;
   struct sched_ext_entity scx;
} __attribute__((preserve_access_index));

struct scx_exit_info {
   int kind;
   s64 exit_code;
   const char *reason;
   char *msg;
} __attribute__((preserve_access_index));

struct scx_init_task_args;
struct scx_cpu_release_args;

struct insert_vtime {
   u64 dsq;
   u64 slice;
   u64 vtime;
   u64 flags;
};

s32 scx_bpf_create_dsq(u64 dsq, s32 node) WEAK;
s32 scx_bpf_select_cpu_dfl(struct task_struct *p, s32 prev, u64 flags, bool *idle) WEAK;
void scx_bpf_dsq_insert(struct task_struct *p, u64 dsq, u64 slice, u64 flags) WEAK;
void scx_bpf_dsq_insert_vtime(struct task_struct *p, u64 dsq, u64 slice, u64 vtime, u64 flags) WEAK;
bool __scx_bpf_dsq_insert_vtime(struct task_struct *p, struct insert_vtime *args) WEAK;
bool scx_bpf_dsq_move_to_local(u64 dsq, u64 flags) WEAK;
s32 scx_bpf_dsq_nr_queued(u64 dsq) WEAK;
void scx_bpf_kick_cpu(s32 cpu, u64 flags) WEAK;
s32 scx_bpf_pick_idle_cpu(const struct cpumask *allowed, u64 flags) WEAK;
const struct cpumask *scx_bpf_get_idle_cpumask(void) WEAK;
const struct cpumask *scx_bpf_get_idle_smtmask(void) WEAK;
void scx_bpf_put_idle_cpumask(const struct cpumask *mask) WEAK;
bool scx_bpf_test_and_clear_cpu_idle(s32 cpu) WEAK;
s32 scx_bpf_task_cpu(const struct task_struct *p) WEAK;
bool scx_bpf_task_set_slice(struct task_struct *p, u64 slice) WEAK;
u32 scx_bpf_reenqueue_local(void) WEAK;
bool bpf_cpumask_test_cpu(u32 cpu, const struct cpumask *mask) WEAK;

const volatile u64 SCX_DSQ_LOCAL;
const volatile u64 SCX_DSQ_LOCAL_ON;
const volatile u64 SCX_ENQ_PREEMPT;
const volatile u64 SCX_ENQ_WAKEUP;
const volatile u64 SCX_ENQ_CPU_SELECTED;
const volatile u64 SCX_KICK_IDLE;
const volatile u64 SCX_TASK_QUEUED;
const volatile u64 SCX_DEQ_SLEEP;

const volatile bool inserts_packed;
const volatile bool sets_slice;

const volatile u32 title;
const volatile u32 domains;
const volatile u16 domain_of[MAX_CPUS];
const volatile u16 place_of[MAX_CPUS];
const volatile u16 cpu_at[MAX_DOMAINS * DOMAIN_CPUS];
const volatile u32 fast_cpus;
const volatile u32 slow_cpus;
const volatile u16 fast_cpu[MAX_UNEVEN];
const volatile u16 slow_cpu[MAX_UNEVEN];
const volatile u8 slow[MAX_CPUS];

struct {
   __uint(type, BPF_MAP_TYPE_ARRAY);
   __uint(map_flags, BPF_F_MMAPABLE);
   __uint(max_entries, HINT_PAGES);
   __type(key, u32);
   __type(value, struct hint_page);
} hints SEC(".maps");

struct task {
   u64 vtime;
   u64 started;
   u64 burst;
   u32 usual_burst;
   u16 domain;
   u8 tier;
   u8 running;
};

struct {
   __uint(type, BPF_MAP_TYPE_TASK_STORAGE);
   __uint(map_flags, BPF_F_NO_PREALLOC);
   __type(key, int);
   __type(value, struct task);
} tasks SEC(".maps");

struct domain {
   u64 running[TIERS];
   u64 clock[TIERS];
   u64 due[TIERS];
   u64 served[TIERS];
};

struct domain domain[MAX_DOMAINS];
struct ending ending;

static __always_inline bool before(u64 a, u64 b)
{
   return (s64)(a - b) < 0;
}

static __always_inline u32 within(u32 value, u32 count)
{
   asm volatile("" : "+r"(value));
   return value & (count - 1);
}

static __always_inline u64 queue(u32 at, u32 tier)
{
   return at * TIERS + tier;
}

static __always_inline u32 at_domain(s32 cpu)
{
   return within(domain_of[within(cpu, MAX_CPUS)], MAX_DOMAINS);
}

static __always_inline u64 at_place(s32 cpu)
{
   return 1ULL << within(place_of[within(cpu, MAX_CPUS)], DOMAIN_CPUS);
}

static __always_inline u64 slice(u32 tier)
{
   switch (tier) {
   case PROMPT: return 2 * MS;
   case FRAME: return 1 * MS;
   case SHARED: return 2 * MS;
   default: return 4 * MS;
   }
}

static __always_inline u64 cost(u32 tier)
{
   return tier == SHARED ? 3 : 1;
}

static __always_inline u64 patience(u32 tier, s32 waiting)
{
   switch (tier) {
   case FRAME: return 4 * MS;
   case SHARED: return 8 * MS;
   default: return 48 * MS / (1 + (u32)waiting / 4);
   }
}

static __always_inline u32 hinted(struct task_struct *p)
{
   u32 tid = p->pid, page = tid >> HINT_PAGE_BITS;
   struct hint_page *hints_of = bpf_map_lookup_elem(&hints, &page);
   u8 hint;

   if (!hints_of)
      return FRAME;
   hint = hints_of->hint[tid & ((1 << HINT_PAGE_BITS) - 1)];
   if (hint >= HINT_AWAITED)
      return PROMPT;
   switch (hint & (HINT_AWAITED - 1)) {
   case HINT_PROMPT: return PROMPT;
   case HINT_BEHIND: return BEHIND;
   default: return FRAME;
   }
}

static __always_inline u32 tier_of(struct task_struct *p, struct task *t)
{
   bool light = t && t->usual_burst < 500 * US;

   if (p->tgid == title)
      return hinted(p);
   if (p->flags & PF_KTHREAD)
      return p->static_prio > NICE_0 ? SHARED : light ? PROMPT : SHARED;
   if (p->policy == POLICY_IDLE || p->static_prio >= NICE_0 + 15)
      return BEHIND;
   if (p->static_prio < NICE_0 - 4 || light)
      return FRAME;
   return SHARED;
}

static __always_inline void insert(struct task_struct *p, u64 dsq, u64 ns, u64 vtime, u64 flags)
{
   if (inserts_packed) {
      struct insert_vtime args = { .dsq = dsq, .slice = ns, .vtime = vtime, .flags = flags };
      __scx_bpf_dsq_insert_vtime(p, &args);
   } else {
      scx_bpf_dsq_insert_vtime(p, dsq, ns, vtime, flags);
   }
}

static __always_inline void keep(struct task_struct *p, u32 tier)
{
   if (sets_slice)
      scx_bpf_task_set_slice(p, slice(tier));
   else
      p->scx.slice = slice(tier);
}

static __always_inline bool idle_at(s32 cpu, const struct cpumask *idle, struct task_struct *p)
{
   return bpf_cpumask_test_cpu(cpu, idle) && bpf_cpumask_test_cpu(cpu, p->cpus_ptr) && scx_bpf_test_and_clear_cpu_idle(cpu);
}

static __always_inline s32 idle_of(bool slower, s32 prev, const struct cpumask *idle, struct task_struct *p)
{
   const volatile u16 *cpus = slower ? slow_cpu : fast_cpu;
   u32 i, count = slower ? slow_cpus : fast_cpus;

   if (!slow[within(prev, MAX_CPUS)] == !slower && idle_at(prev, idle, p))
      return prev;
   for (i = 0; i < MAX_UNEVEN && i < count; i++) {
      s32 cpu = cpus[i];

      if (idle_at(cpu, idle, p))
         return cpu;
   }
   return -1;
}

static __always_inline s32 idle_uneven(struct task_struct *p, s32 prev, u32 tier)
{
   const struct cpumask *mask;
   s32 cpu = -1;

   if (tier != BEHIND) {
      mask = scx_bpf_get_idle_smtmask();
      cpu = idle_of(0, prev, mask, p);
      scx_bpf_put_idle_cpumask(mask);
      if (cpu >= 0)
         return cpu;
   }
   mask = scx_bpf_get_idle_cpumask();
   cpu = idle_of(1, prev, mask, p);
   if (cpu < 0)
      cpu = idle_of(0, prev, mask, p);
   scx_bpf_put_idle_cpumask(mask);
   return cpu;
}

static __always_inline s32 claim(struct domain *d, u32 at, u32 tier, struct task_struct *p)
{
   u64 *running = &d->running[within(tier, TIERS)], mask = *running;
   s32 cpu = scx_bpf_task_cpu(p);
   u32 i;

   if (at_domain(cpu) == at && (mask & at_place(cpu)) && bpf_cpumask_test_cpu(cpu, p->cpus_ptr) &&
       (__sync_fetch_and_and(running, ~at_place(cpu)) & at_place(cpu)))
      return cpu;

   for (i = 0; i < 8 && mask; i++) {
      u32 place = within(__builtin_ctzll(mask), DOMAIN_CPUS);
      u64 bit = 1ULL << place;

      mask &= ~bit;
      cpu = cpu_at[within(at * DOMAIN_CPUS + place, MAX_DOMAINS * DOMAIN_CPUS)];
      if (!bpf_cpumask_test_cpu(cpu, p->cpus_ptr))
         continue;
      if (__sync_fetch_and_and(running, ~bit) & bit)
         return cpu;
   }
   return -1;
}

static __always_inline s32 victim(struct task_struct *p, u32 at, u32 tier)
{
   struct domain *d = &domain[within(at, MAX_DOMAINS)];
   s32 cpu;

   if (tier > SHARED)
      return -1;
   cpu = claim(d, at, BEHIND, p);
   if (cpu >= 0 || tier == SHARED)
      return cpu;
   if (tier == PROMPT || !before(d->due[SHARED], d->due[FRAME])) {
      cpu = claim(d, at, SHARED, p);
      if (cpu >= 0)
         return cpu;
   }
   return tier == PROMPT ? claim(d, at, FRAME, p) : -1;
}

SEC("struct_ops/select_cpu")
s32 BPF_PROG(select_cpu, struct task_struct *p, s32 prev, u64 wake)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   u32 tier = tier_of(p, t);
   bool idle = 0;
   s32 cpu;

   if (slow_cpus) {
      cpu = idle_uneven(p, prev, tier);
      idle = cpu >= 0;
      if (!idle)
         cpu = prev;
   } else {
      cpu = scx_bpf_select_cpu_dfl(p, prev, wake, &idle);
   }
   if (idle)
      scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice(tier), 0);
   return cpu;
}

SEC("struct_ops/enqueue")
void BPF_PROG(enqueue, struct task_struct *p, u64 flags)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   s32 cpu = scx_bpf_task_cpu(p), other;
   u32 at = at_domain(cpu), tier;
   struct domain *d = &domain[at];
   u64 clock, lag, vtime;

   tier = within(tier_of(p, t), TIERS);
   if (p->nr_cpus_allowed == 1 && tier == PROMPT) {
      scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL, slice(tier), flags | SCX_ENQ_PREEMPT);
      return;
   }
   if (!(flags & SCX_ENQ_CPU_SELECTED) || !(flags & SCX_ENQ_WAKEUP)) {
      other = slow_cpus ? idle_uneven(p, cpu, tier) : scx_bpf_pick_idle_cpu(p->cpus_ptr, 0);
      if (other >= 0) {
         scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | other, slice(tier), flags);
         scx_bpf_kick_cpu(other, SCX_KICK_IDLE);
         return;
      }
   }
   other = victim(p, at, tier);
   if (other >= 0) {
      scx_bpf_dsq_insert(p, SCX_DSQ_LOCAL_ON | other, slice(tier), flags | SCX_ENQ_PREEMPT);
      return;
   }

   clock = d->clock[tier];
   lag = 4 * MS;
   vtime = t && t->tier == tier && t->domain == at ? t->vtime : clock;
   if (before(vtime, clock - lag))
      vtime = clock - lag;
   else if (before(clock + 8 * lag, vtime))
      vtime = clock + 8 * lag;
   if (t) {
      t->vtime = vtime;
      t->tier = tier;
      t->domain = at;
   }
   if (!scx_bpf_dsq_nr_queued(queue(at, tier))) {
      u64 most = tier == FRAME ? d->due[SHARED] : d->due[FRAME];

      if (before(d->due[tier], most - 4 * MS))
         d->due[tier] = most - 4 * MS;
      d->served[tier] = bpf_ktime_get_ns();
   }
   insert(p, queue(at, tier), slice(tier), vtime, flags);
}

static __always_inline bool take(u32 at, u32 tier)
{
   return scx_bpf_dsq_nr_queued(queue(at, tier)) > 0 && scx_bpf_dsq_move_to_local(queue(at, tier), 0);
}

static __always_inline bool rescue(struct domain *d, u32 at, u32 tier, u64 now)
{
   s32 waiting = scx_bpf_dsq_nr_queued(queue(at, tier));

   return waiting > 0 && before(d->served[tier] + patience(tier, waiting), now) && take(at, tier);
}

static __always_inline bool steal(u32 at, u32 tier)
{
   u32 i;

   for (i = 1; i < MAX_DOMAINS && i < domains; i++) {
      u32 other = at + i;

      if (other >= domains)
         other -= domains;
      if (take(within(other, MAX_DOMAINS), tier))
         return 1;
   }
   return 0;
}

SEC("struct_ops/dispatch")
void BPF_PROG(dispatch, s32 cpu, struct task_struct *prev)
{
   u32 at = at_domain(cpu), mine = TIERS, first, second;
   struct domain *d = &domain[at];
   u64 now = bpf_ktime_get_ns();

   if (prev && (prev->scx.flags & SCX_TASK_QUEUED)) {
      struct task *t = bpf_task_storage_get(&tasks, prev, 0, 0);

      mine = tier_of(prev, t);
   }
   if (rescue(d, at, FRAME, now) || rescue(d, at, SHARED, now) || rescue(d, at, BEHIND, now))
      return;
   if (take(at, PROMPT))
      return;
   if (mine == PROMPT) {
      keep(prev, PROMPT);
      return;
   }
   if (steal(at, PROMPT))
      return;
   first = before(d->due[SHARED], d->due[FRAME]) ? SHARED : FRAME;
   second = FRAME + SHARED - first;
   if (take(at, first))
      return;
   if (mine == first) {
      keep(prev, first);
      return;
   }
   if (take(at, second))
      return;
   if (mine == second) {
      keep(prev, second);
      return;
   }
   if (steal(at, FRAME) || steal(at, SHARED) || take(at, BEHIND))
      return;
   if (mine == BEHIND) {
      keep(prev, BEHIND);
      return;
   }
   steal(at, BEHIND);
}

SEC("struct_ops/running")
void BPF_PROG(running, struct task_struct *p)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   s32 cpu = scx_bpf_task_cpu(p);
   u32 at = at_domain(cpu), tier;
   struct domain *d = &domain[at];
   u64 now = bpf_ktime_get_ns();

   tier = within(tier_of(p, t), TIERS);
   if (t) {
      if (t->tier != tier || t->domain != at)
         t->vtime = d->clock[tier];
      t->tier = tier;
      t->domain = at;
      t->started = now;
      t->running = 1;
      if (before(d->clock[tier], t->vtime))
         d->clock[tier] = t->vtime;
   }
   if (p->scx.slice > slice(tier))
      keep(p, tier);
   d->served[tier] = now;
   __sync_fetch_and_or(&d->running[tier], at_place(cpu));
}

SEC("struct_ops/stopping")
void BPF_PROG(stopping, struct task_struct *p, bool runnable)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   s32 cpu = scx_bpf_task_cpu(p);
   u32 tier;
   u64 used, bit = at_place(cpu);
   struct domain *d = &domain[at_domain(cpu)];

   if (!t) {
      for (tier = 0; tier < TIERS; tier++)
         __sync_fetch_and_and(&d->running[tier], ~bit);
      return;
   }
   if (!t->running)
      return;
   tier = within(t->tier, TIERS);
   if (d->running[tier] & bit)
      __sync_fetch_and_and(&d->running[tier], ~bit);
   t->running = 0;
   used = bpf_ktime_get_ns() - t->started;
   t->burst += used;
   t->vtime += used * WEIGHT_0 / (p->scx.weight ?: 1);
   if (tier != PROMPT)
      __sync_fetch_and_add(&d->due[tier], used * cost(tier));
}

SEC("struct_ops/tick")
void BPF_PROG(tick, struct task_struct *p)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   s32 cpu = scx_bpf_task_cpu(p);
   struct domain *d = &domain[at_domain(cpu)];
   u32 tier, was;

   if (!t || !t->running || p->tgid != title)
      return;
   tier = within(tier_of(p, t), TIERS);
   was = within(t->tier, TIERS);
   if (tier == was)
      return;
   __sync_fetch_and_and(&d->running[was], ~at_place(cpu));
   __sync_fetch_and_or(&d->running[tier], at_place(cpu));
   t->tier = tier;
   t->vtime = d->clock[tier];
}

SEC("struct_ops/quiescent")
void BPF_PROG(quiescent, struct task_struct *p, u64 flags)
{
   struct task *t = bpf_task_storage_get(&tasks, p, 0, 0);
   u64 burst;

   if (!t || !(flags & SCX_DEQ_SLEEP))
      return;
   burst = t->burst < 100 * MS ? t->burst : 100 * MS;
   t->usual_burst = (t->usual_burst * 3ULL + burst) / 4;
   t->burst = 0;
}

SEC("struct_ops/cpu_release")
void BPF_PROG(cpu_release, s32 cpu, struct scx_cpu_release_args *args)
{
   scx_bpf_reenqueue_local();
}

SEC("struct_ops.s/init_task")
s32 BPF_PROG(init_task, struct task_struct *p, struct scx_init_task_args *args)
{
   struct task *t = 0;
   u32 i;

   for (i = 0; i < 8 && !t; i++)
      t = bpf_task_storage_get(&tasks, p, 0, BPF_LOCAL_STORAGE_GET_F_CREATE);
   if (t) {
      t->usual_burst = 1 * MS;
      t->tier = SHARED;
   }
   return 0;
}

SEC("struct_ops.s/init")
s32 BPF_PROG(init)
{
   u32 i;

   for (i = 0; i < MAX_DOMAINS * TIERS && i < domains * TIERS; i++) {
      s32 failed = scx_bpf_create_dsq(i, -1);

      if (failed)
         return failed;
   }
   return 0;
}

SEC("struct_ops/exit")
void BPF_PROG(ended, struct scx_exit_info *info)
{
   bpf_probe_read_kernel_str(ending.reason, sizeof(ending.reason), info->reason);
   bpf_probe_read_kernel_str(ending.message, sizeof(ending.message), info->msg);
   ending.code = info->exit_code;
   ending.kind = info->kind;
}
