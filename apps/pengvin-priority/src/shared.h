#pragma once

#define MAX_CPUS 1024
#define MAX_DOMAINS 64
#define DOMAIN_CPUS 64
#define MAX_UNEVEN 64

#define HINT_PAGE_BITS 12
#define HINT_PAGES 1024

enum tier { PROMPT, FRAME, SHARED, BEHIND, TIERS };

enum hint {
   HINT_NONE,
   HINT_PROMPT,
   HINT_BEHIND,
   HINT_AWAITED = 16,
};

struct hint_page {
   __u8 hint[1 << HINT_PAGE_BITS];
};

struct ending {
   __s64 code;
   __u32 kind;
   char reason[64];
   char message[256];
};
