# Game TODO

Goals for the game itself. The ML/agent work (live RL, sim, data, perception, StrikeBench) is tracked in `TODO.md`.

Status markers: `[ ]` todo, `[~]` in progress, `[x]` done (add commit), `[!]` blocked (say on what), `[-]` dropped (say why).

## Game polish (user request, 2026-12-15)

Goal: bring the game up to the standard of a top competitive FPS: CS-accurate movement, a real menu, clean rendering, a solid multiplayer stack and low latency wherever possible.

1. [ ] **Movement.** Match official CS:GO/CS2 movement: acceleration, friction, air strafing, bunny hopping, crouch/walk speeds, stop speeds and weapon speed modifiers. Take the physics from the user's `csmc` repo (given as `../csmc`; not found at `/Users/ian/Projects/csmc`, and the closest match is `~/csmc-server`, so confirm the path) and check against the official values.
2. [ ] **Main menu and loading screen.** Make them polished and official-looking, like a real game's front end. Elements should be live, not static (animated backgrounds, player/weapon previews, live queue and lobby state), show the game's real features, and every control must be clickable and do something.
3. [ ] **Gameplay clarity and modes.** Fix the choppy frame pacing, warping and blur. The pixel/surf art style is intended, but the warping and blurriness are not. Ship modes that are complete and playable.
4. [ ] **Multiplayer.** Rework queue and ranking: matchmaking by Elo, in-game chat, player names with a mild profanity filter, and the rest of a competitive FPS stack. Keep latency low wherever possible.
5. [ ] **Local asset cache.** Download game assets once to each player's machine in browser storage (IndexedDB or Cache Storage; cookies and localStorage are too small) to cut load times and fix the streaming problems behind items 2–3.
6. [ ] **Cases.** Polish the case-opening system again.

## Model routing

- Optimization: Neon, as hill-climbing runs (the prompt says "hillclimb").
- General refinement and UI: Claude Opus.
- Higher-level design and planning: Fable.
- Nuanced, complex work (physics, 3D modelling and the like): Astra.
