/* Print the byte layout of cs2.c's CS2EnvState / CS2PlayerState as JSON (cs2.c fidelity check).
 * Build against the same headers as the pinned libcs2.so:
 *   gcc -I $WS/cs2.c/src -o state_offsets state_offsets.c && ./state_offsets > state_offsets.json */
#include <stddef.h>
#include <stdio.h>
#include "engine/types.h"

#define P(f) printf("  \"p.%s\": %zu,\n", #f, offsetof(CS2PlayerState, f))
#define E(f) printf("  \"e.%s\": %zu,\n", #f, offsetof(CS2EnvState, f))

int main(void) {
    printf("{\n");
    P(pos); P(vel); P(yaw); P(pitch);
    P(aim_punch_pitch); P(aim_punch_yaw); P(aim_punch_vel_pitch); P(aim_punch_vel_yaw);
    P(duck_amount); P(stamina); P(fire_cooldown); P(reload_timer); P(inaccuracy);
    P(hp); P(alive); P(weapon_id); P(clip); P(reserve); P(shots_fired); P(scoped); P(flags);
    P(vel_modifier); P(duck_speed); P(surface_friction); P(maxspeed_override);
    P(desires_duck); P(ducked); P(ducking); P(last_land_tick); P(last_land_vz); P(sim_tick);
    P(burst_mode); P(burst_shots_left); P(flinch_stack); P(eye_z_offset);
    E(players); E(num_players); E(controlled_idx); E(tick); E(max_ticks); E(round_ticks_left); E(done);
    E(rng_state); E(tracer_start); E(tracer_end); E(tracer_ttl); E(mode);
    printf("  \"sizeof_player\": %zu,\n", sizeof(CS2PlayerState));
    printf("  \"sizeof_env\": %zu\n}\n", sizeof(CS2EnvState));
    return 0;
}
