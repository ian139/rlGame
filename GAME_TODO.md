# Game TODO

Goals for the game itself; the ML/agent work is tracked in `TODO.md`. Goal: bring the game up to the standard of a top competitive FPS, with CS-accurate movement, a real menu, clean rendering, a solid multiplayer stack and low latency wherever possible (user request, 2026-12-15).

Model routing: optimization goes to Neon as hill-climbing runs (the prompt says "hillclimb"); general refinement and UI to Claude Opus; higher-level design and planning to Fable; nuanced, complex work (physics, 3D modelling and the like) to Astra.

## Todo

- [ ] Movement matches official CS:GO/CS2 #movement
  Acceleration, friction, air strafing, bunny hopping, crouch/walk speeds, stop speeds and weapon speed modifiers. Take the physics from the user's `csmc` repo (given as `../csmc`; not found at `/Users/ian/Projects/csmc`, closest match `~/csmc-server`, so confirm the path) and check against the official values.
- [ ] Polished main menu and loading screen #ui
  Official-looking, like a real game's front end. Live elements, not static (animated backgrounds, player/weapon previews, live queue and lobby state) that show the game's real features; every control clickable and working.
- [ ] Clean gameplay and playable modes #rendering
  Fix the choppy frame pacing, warping and blur. The pixel/surf art style is intended; the warping and blurriness are not. Ship modes that are complete and playable.
- [ ] Multiplayer: Elo queue, ranking, chat, names #multiplayer
  Matchmaking by Elo, in-game chat, player names with a mild profanity filter, and the rest of a competitive FPS stack. Keep latency low wherever possible.
- [ ] Local asset cache in the browser #assets
  Download game assets once to each player's machine in browser storage (IndexedDB or Cache Storage; cookies and localStorage are too small) to cut load times and fix the streaming problems behind the menu and gameplay items.
- [ ] Polish the case-opening system #cases

## In progress

## Done
