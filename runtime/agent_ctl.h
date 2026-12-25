// Opt-in live agent control bridge (TOTK_AGENT_CTL=<dir>).
// Zero overhead when TOTK_AGENT_CTL is unset or empty.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

void agent_ctl_init(void);
void agent_ctl_tick(void);
void agent_ctl_apply_input(uint64_t *buttons, int32_t sl[2], int32_t sr[2],
                           int32_t *mx, int32_t *my, int32_t *wh);
const char *agent_ctl_pending_shot(void);
void agent_ctl_shot_done(int w, int h);
int agent_ctl_want_capture(void);
void agent_ctl_on_capture(const uint8_t *rgba, int w, int h);
int agent_ctl_quit_requested(void);

#ifdef __cplusplus
}
#endif
