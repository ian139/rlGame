// Print byte offsets of the CS2EnvState fields the rlGame cs2.c evaluator reads, as JSON.
// Build: g++ -std=c++17 -I<cs2.c>/src state_offsets.cpp -o state_offsets && ./state_offsets > state_offsets.json
#include <cstddef>
#include <cstdio>

#include "engine/types.h"

int main() {
    printf("{\"env_bytes\": %zu, \"player_bytes\": %zu, \"players\": %zu, \"num_players\": %zu, \"controlled_idx\": %zu, "
           "\"tick\": %zu, \"done\": %zu, \"winner\": %zu, \"round_win_reason\": %zu, \"p_damage_dealt\": %zu, \"p_hp\": %zu, "
           "\"p_team\": %zu, \"p_alive\": %zu, \"p_kills\": %zu, \"p_deaths\": %zu}\n",
           sizeof(CS2EnvState), sizeof(CS2PlayerState), offsetof(CS2EnvState, players), offsetof(CS2EnvState, num_players),
           offsetof(CS2EnvState, controlled_idx), offsetof(CS2EnvState, tick), offsetof(CS2EnvState, done),
           offsetof(CS2EnvState, winner), offsetof(CS2EnvState, round_win_reason), offsetof(CS2PlayerState, damage_dealt),
           offsetof(CS2PlayerState, hp), offsetof(CS2PlayerState, team), offsetof(CS2PlayerState, alive),
           offsetof(CS2PlayerState, kills), offsetof(CS2PlayerState, deaths));
    return 0;
}
