//! PyO3 bindings: one `SimCore` class that owns the batched env and writes into
//! caller-owned contiguous NumPy buffers in place (zero copy; wrap them with
//! `torch.from_numpy` on the Python side). The GIL is released while stepping.

use std::sync::Arc;

use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

use rayon::prelude::*;

use crate::combat;
use crate::script;
use crate::env::{self, Actions, BatchEnv, Scenario, Spawn, StepOut};
use crate::math::v3;
use crate::world::World;

fn want(name: &str, got: usize, expect: usize) -> PyResult<()> {
    if got != expect {
        return Err(PyValueError::new_err(format!("{name}: expected {expect} elements, got {got}")));
    }
    Ok(())
}

#[pyclass]
struct SimCore {
    env: BatchEnv,
}

type RoF<'py> = PyReadonlyArrayDyn<'py, f32>;
type RoU8<'py> = PyReadonlyArrayDyn<'py, u8>;
type RwF<'py> = PyReadwriteArrayDyn<'py, f32>;
type RwU8<'py> = PyReadwriteArrayDyn<'py, u8>;
type RwI32<'py> = PyReadwriteArrayDyn<'py, i32>;
type RoI64<'py> = PyReadonlyArrayDyn<'py, i64>;
type RwI64<'py> = PyReadwriteArrayDyn<'py, i64>;

#[pymethods]
impl SimCore {
    /// `tris`: float32 `[N,3,3]` triangles; `flags`: uint8 `[N]` (bit0 blocks players,
    /// bit1 bullets, bit2 vision). `scen_meta`: int32 `[S,3]` = (ego_team, max_steps,
    /// n_spawns). `spawns`: float32 `[S,P,8]` = (team, x, y, z, yaw, pitch, weapon item
    /// id, health).
    #[new]
    fn new(
        tris: RoF<'_>,
        flags: RoU8<'_>,
        scen_meta: PyReadonlyArrayDyn<'_, i32>,
        spawns: RoF<'_>,
        num_envs: usize,
        max_players: usize,
        seed: u64,
    ) -> PyResult<SimCore> {
        let tris = tris.as_slice()?;
        let flags = flags.as_slice()?;
        want("tris", tris.len(), flags.len() * 9)?;
        let meta = scen_meta.as_slice()?;
        let sp = spawns.as_slice()?;
        if meta.len() % 3 != 0 {
            return Err(PyValueError::new_err("scen_meta must be [S,3]"));
        }
        let s = meta.len() / 3;
        want("spawns", sp.len(), s * max_players * 8)?;
        let mut scenarios = Vec::with_capacity(s);
        for i in 0..s {
            let n = meta[i * 3 + 2] as usize;
            if n > max_players {
                return Err(PyValueError::new_err(format!("scenario {i} has {n} spawns > max_players")));
            }
            let mut list = Vec::with_capacity(n);
            for k in 0..n {
                let r = &sp[(i * max_players + k) * 8..(i * max_players + k + 1) * 8];
                list.push(Spawn {
                    team: r[0] as u8,
                    pos: v3(r[1], r[2], r[3]),
                    yaw: r[4],
                    pitch: r[5],
                    weapon_id: r[6] as u16,
                    health: r[7],
                });
            }
            scenarios.push(Scenario {
                ego_team: meta[i * 3] as u8,
                max_steps: meta[i * 3 + 1] as u32,
                spawns: list,
                bomb_carrier: -1,
                defusers: 0,
            });
        }
        let world = Arc::new(World::new(tris, flags));
        let env = BatchEnv::new(world, scenarios, num_envs, max_players, seed).map_err(PyValueError::new_err)?;
        Ok(SimCore { env })
    }

    #[getter]
    fn num_envs(&self) -> usize {
        self.env.num_envs()
    }
    #[getter]
    fn max_players(&self) -> usize {
        self.env.pmax
    }
    #[getter]
    fn obs_dim(&self) -> usize {
        self.env.obs_dim()
    }
    #[getter]
    fn num_triangles(&self) -> usize {
        self.env.world.num_tris()
    }

    fn set_allowed_scenarios(&mut self, ids: Vec<usize>) -> PyResult<()> {
        if ids.is_empty() || ids.iter().any(|&i| i >= self.env.num_scenarios()) {
            return Err(PyValueError::new_err("scenario ids must be a non-empty list of valid indices"));
        }
        self.env.allowed = ids;
        Ok(())
    }

    /// Bomb carrier slot per scenario (-1: none) and defuse-kit slots as a bit mask; used
    /// only with the `("sim", "bomb")` param on.
    fn set_scenario_bomb(&mut self, carriers: Vec<i32>, defusers: Vec<u32>) -> PyResult<()> {
        self.env.set_scenario_bomb(&carriers, &defusers).map_err(PyValueError::new_err)
    }

    /// Groups: "move", "sim", "reward", "bot", "combat".
    fn set_param(&mut self, group: &str, name: &str, value: f64) -> PyResult<()> {
        let ok = match group {
            "move" => env::set_move_param(&mut self.env.mp, name, value),
            "sim" => env::set_sim_param(&mut self.env.sp, name, value),
            "reward" => env::set_reward_param(&mut self.env.rc, name, value),
            "bot" => env::set_bot_param(&mut self.env.bp, name, value),
            "combat" => env::set_combat_param(&mut self.env.cp, name, value),
            _ => return Err(PyKeyError::new_err(format!("unknown parameter group {group:?}"))),
        };
        if ok {
            if group == "sim" {
                self.env.refresh_hitboxes();
            }
            Ok(())
        } else {
            Err(PyKeyError::new_err(format!("unknown parameter {group}.{name}")))
        }
    }

    fn get_param(&self, group: &str, name: &str) -> PyResult<f64> {
        let v = match group {
            "move" => env::get_move_param(&self.env.mp, name),
            "sim" => env::get_sim_param(&self.env.sp, name),
            "reward" => env::get_reward_param(&self.env.rc, name),
            "bot" => env::get_bot_param(&self.env.bp, name),
            "combat" => env::get_combat_param(&self.env.cp, name),
            _ => return Err(PyKeyError::new_err(format!("unknown parameter group {group:?}"))),
        };
        v.ok_or_else(|| PyKeyError::new_err(format!("unknown parameter {group}.{name}")))
    }

    #[staticmethod]
    fn param_names(group: &str) -> PyResult<Vec<&'static str>> {
        Ok(match group {
            "move" => env::move_param_names(),
            "sim" => env::sim_param_names(),
            "reward" => env::reward_param_names(),
            "bot" => env::bot_param_names(),
            "combat" => env::combat_param_names(),
            _ => return Err(PyKeyError::new_err(format!("unknown parameter group {group:?}"))),
        }
        .to_vec())
    }

    #[allow(clippy::too_many_arguments)]
    fn reset(
        &mut self,
        py: Python<'_>,
        seed: u64,
        mut players: RwF<'_>,
        mut globals: RwF<'_>,
        mut events: RwF<'_>,
        mut n_events: RwI32<'_>,
        mut reward: RwF<'_>,
        mut terminated: RwU8<'_>,
        mut truncated: RwU8<'_>,
        mut obs: RwF<'_>,
    ) -> PyResult<()> {
        let mut out = StepOut {
            players: players.as_slice_mut()?,
            globals: globals.as_slice_mut()?,
            events: events.as_slice_mut()?,
            n_events: n_events.as_slice_mut()?,
            reward: reward.as_slice_mut()?,
            terminated: terminated.as_slice_mut()?,
            truncated: truncated.as_slice_mut()?,
            obs: obs.as_slice_mut()?,
        };
        self.check_out(&out)?;
        let env = &mut self.env;
        py.detach(|| env.reset_all(seed, &mut out));
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn step(
        &mut self,
        py: Python<'_>,
        d_pitch: RoF<'_>,
        d_yaw: RoF<'_>,
        buttons: RoU8<'_>,
        controlled: RoU8<'_>,
        mut players: RwF<'_>,
        mut globals: RwF<'_>,
        mut events: RwF<'_>,
        mut n_events: RwI32<'_>,
        mut reward: RwF<'_>,
        mut terminated: RwU8<'_>,
        mut truncated: RwU8<'_>,
        mut obs: RwF<'_>,
    ) -> PyResult<()> {
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        let act = Actions {
            d_pitch: d_pitch.as_slice()?,
            d_yaw: d_yaw.as_slice()?,
            buttons: buttons.as_slice()?,
            controlled: controlled.as_slice()?,
        };
        want("d_pitch", act.d_pitch.len(), b * p)?;
        want("d_yaw", act.d_yaw.len(), b * p)?;
        want("buttons", act.buttons.len(), b * p * env::NUM_BUTTONS)?;
        want("controlled", act.controlled.len(), b * p)?;
        let mut out = StepOut {
            players: players.as_slice_mut()?,
            globals: globals.as_slice_mut()?,
            events: events.as_slice_mut()?,
            n_events: n_events.as_slice_mut()?,
            reward: reward.as_slice_mut()?,
            terminated: terminated.as_slice_mut()?,
            truncated: truncated.as_slice_mut()?,
            obs: obs.as_slice_mut()?,
        };
        self.check_out(&out)?;
        let env = &mut self.env;
        py.detach(|| env.step(&act, &mut out));
        Ok(())
    }

    /// Observations for externally supplied state; see `BatchEnv::observe_external`.
    fn observe_external(&mut self, py: Python<'_>, players: RoF<'_>, meta: RoF<'_>, mut obs: RwF<'_>) -> PyResult<()> {
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        let (players, meta, obs) = (players.as_slice()?, meta.as_slice()?, obs.as_slice_mut()?);
        want("players", players.len(), b * p * env::PLAYER_FEATS)?;
        want("meta", meta.len(), b * 3)?;
        want("obs", obs.len(), b * p * self.env.obs_dim())?;
        let env = &mut self.env;
        py.detach(|| env.observe_external(players, meta, obs));
        Ok(())
    }

    /// See `BatchEnv::set_episode_scenario`: env `env_idx` plays a live episode with these
    /// spawns (`spawns` float32 `[n, 8]`, the row layout of the constructor; slot 0 = the ego),
    /// `carrier` its bomb carrier slot (-1 none), `t_site` / `ct_site` 1 = A, 2 = B, 0 = default.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (env_idx, ego_team, max_steps, spawns, carrier=-1, t_site=0, ct_site=0))]
    fn set_episode_scenario(&mut self, env_idx: usize, ego_team: u8, max_steps: u32, spawns: RoF<'_>, carrier: i32, t_site: u8, ct_site: u8) -> PyResult<()> {
        let sp = spawns.as_slice()?;
        if sp.len() % 8 != 0 {
            return Err(PyValueError::new_err("spawns must be [n, 8]"));
        }
        let list = sp
            .chunks(8)
            .map(|r| Spawn { team: r[0] as u8, pos: v3(r[1], r[2], r[3]), yaw: r[4], pitch: r[5], weapon_id: r[6] as u16, health: r[7] })
            .collect();
        let sc = Scenario { ego_team, max_steps, spawns: list, bomb_carrier: carrier, defusers: 0 };
        self.env.set_episode_scenario(env_idx, sc, t_site, ct_site).map_err(PyValueError::new_err)
    }

    /// See `BatchEnv::observe_detections` (schema 7, `perceive` on). `dets` float32
    /// `[B, 5, 5]`, `spotted` uint32 `[B, P]`, `bomb` float32 `[B, 8]`.
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (players, meta, dets, spotted, bomb, obs, conf_min=0.5))]
    fn observe_detections(
        &mut self, py: Python<'_>, players: RoF<'_>, meta: RoF<'_>, dets: RoF<'_>, spotted: PyReadonlyArrayDyn<'_, u32>, bomb: RoF<'_>,
        mut obs: RwF<'_>, conf_min: f32,
    ) -> PyResult<()> {
        if !self.env.sp.perceive {
            return Err(PyValueError::new_err("observe_detections needs the (sim, perceive) param (schema 7)"));
        }
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        let (pl, m, d, s, bm, o) = (players.as_slice()?, meta.as_slice()?, dets.as_slice()?, spotted.as_slice()?, bomb.as_slice()?, obs.as_slice_mut()?);
        want("players", pl.len(), b * p * env::PLAYER_FEATS)?;
        want("meta", m.len(), b * 3)?;
        want("dets", d.len(), b * env::MAX_DETS * 5)?;
        want("spotted", s.len(), b * p)?;
        want("bomb", bm.len(), b * 8)?;
        want("obs", o.len(), b * p * self.env.obs_dim())?;
        let env = &mut self.env;
        py.detach(|| env.observe_detections(pl, m, d, s, bm, conf_min, o));
        Ok(())
    }

    /// See `BatchEnv::register_obs_weapons`; returns the item ids now resolved exactly.
    fn register_obs_weapons(&mut self) -> Vec<u16> {
        self.env.register_obs_weapons();
        self.env.weapon_ids().to_vec()
    }

    /// See `BatchEnv::visibility_masks`; `out` is int32 `[B, P, 2]`.
    fn visibility_masks(&self, mut out: RwI32<'_>) -> PyResult<()> {
        let o = out.as_slice_mut()?;
        want("out", o.len(), self.env.num_envs() * self.env.pmax * 2)?;
        self.env.visibility_masks(o);
        Ok(())
    }

    /// Per env, the source of the ego's legal goal: 0 none, 1 remembered sighting or sound,
    /// 2 scenario enemy spawn, 3 fixed map point, 4 the bomb objective. `out` is uint8 `[B]`.
    fn ego_goal_kinds(&self, mut out: RwU8<'_>) -> PyResult<()> {
        let o = out.as_slice_mut()?;
        want("out", o.len(), self.env.num_envs())?;
        self.env.ego_goal_kinds(o);
        Ok(())
    }

    /// See `BatchEnv::slot_aim_points` (`slot` 0 = the ego); `out` is float32 `[B, P, 3]`.
    #[pyo3(signature = (out, first=0, slot=0))]
    fn ego_aim_points(&self, py: Python<'_>, mut out: RwF<'_>, first: usize, slot: usize) -> PyResult<()> {
        let o = out.as_slice_mut()?;
        want("out", o.len(), self.env.num_envs() * self.env.pmax * 3)?;
        let env = &self.env;
        if slot >= self.env.pmax {
            return Err(PyValueError::new_err("slot out of range"));
        }
        py.detach(|| env.slot_aim_points(slot, first, o));
        Ok(())
    }

    /// See `BatchEnv::scripted_actions`. `players` float32 `[B, P, PLAYER_FEATS]` (the buffer
    /// this core wrote); `version`, `hold_fire` uint8 and `moves`, `target_rank` int64, all
    /// `[B, P]`; `yaw_centers`, `pitch_centers` the action space's float32 bin centres.
    /// Writes `d_pitch`, `d_yaw` float32 `[B, P]` and `buttons` uint8 `[B, P, 12]` where `version > 0`.
    #[allow(clippy::too_many_arguments)]
    fn scripted_actions(
        &self, py: Python<'_>, players: RoF<'_>, version: RoU8<'_>, moves: RoI64<'_>, hold_fire: RoU8<'_>, target_rank: RoI64<'_>,
        yaw_centers: RoF<'_>, pitch_centers: RoF<'_>, mut d_pitch: RwF<'_>, mut d_yaw: RwF<'_>, mut buttons: RwU8<'_>,
    ) -> PyResult<()> {
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        let (pl, ver, mv, hold, rank) = (players.as_slice()?, version.as_slice()?, moves.as_slice()?, hold_fire.as_slice()?, target_rank.as_slice()?);
        want("players", pl.len(), b * p * env::PLAYER_FEATS)?;
        for (name, n) in [("version", ver.len()), ("moves", mv.len()), ("hold_fire", hold.len()), ("target_rank", rank.len())] {
            want(name, n, b * p)?;
        }
        let bins = script::Bins::new(yaw_centers.as_slice()?, pitch_centers.as_slice()?);
        if bins.yaw.len() < 2 || bins.pitch.len() < 2 {
            return Err(PyValueError::new_err("bin centres need at least two non-negative values"));
        }
        let (dp, dy, bt) = (d_pitch.as_slice_mut()?, d_yaw.as_slice_mut()?, buttons.as_slice_mut()?);
        want("d_pitch", dp.len(), b * p)?;
        want("d_yaw", dy.len(), b * p)?;
        want("buttons", bt.len(), b * p * env::NUM_BUTTONS)?;
        let env = &self.env;
        py.detach(|| env.scripted_actions(pl, ver, mv, hold, rank, &bins, dp, dy, bt));
        Ok(())
    }

    /// `BatchEnv::visible_points`: `eyes`, `feet` float32 `[N, 3]`, `duck` `[N]`, `out` `[N, 3]`
    /// (the aim point in clear sight, or NaN).
    fn visible_points(&self, py: Python<'_>, eyes: RoF<'_>, feet: RoF<'_>, duck: RoF<'_>, mut out: RwF<'_>) -> PyResult<()> {
        let (e, f, d, o) = (eyes.as_slice()?, feet.as_slice()?, duck.as_slice()?, out.as_slice_mut()?);
        let n = d.len();
        want("eyes", e.len(), n * 3)?;
        want("feet", f.len(), n * 3)?;
        want("out", o.len(), n * 3)?;
        let env = &self.env;
        py.detach(|| env.visible_points(e, f, d, o));
        Ok(())
    }

    /// Per env: can the player in `slot` plant or defuse right now (bomb rules on, alive, on
    /// the ground, the carrier inside a plant zone or a CT within reach of the planted bomb)?
    /// `out` is uint8 `[B]`.
    fn slot_bomb_ready(&self, mut out: RwU8<'_>, slot: usize) -> PyResult<()> {
        let o = out.as_slice_mut()?;
        want("out", o.len(), self.env.num_envs())?;
        self.env.slot_bomb_ready(slot, o);
        Ok(())
    }

    /// Per (env, slot): living enemies in that player's own view (`script::in_view_count`),
    /// from `players` float32 `[B, P, PLAYER_FEATS]`, into int64 `out` `[B, P]`.
    fn in_view_counts(&self, py: Python<'_>, players: RoF<'_>, mut out: RwI64<'_>) -> PyResult<()> {
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        let (pl, o) = (players.as_slice()?, out.as_slice_mut()?);
        want("players", pl.len(), b * p * env::PLAYER_FEATS)?;
        want("out", o.len(), b * p)?;
        if self.env.sp.perceive {
            // Schema 7: what each player perceives, not the true line of sight.
            self.env.perceived_in_view_counts(o);
            return Ok(());
        }
        py.detach(|| {
            pl.par_chunks(p * env::PLAYER_FEATS).zip(o.par_chunks_mut(p)).for_each(|(rows, out)| {
                for (s, c) in out.iter_mut().enumerate() {
                    *c = script::in_view_count(rows, p, s);
                }
            })
        });
        Ok(())
    }

    /// Walk-graph waypoint from each env's ego toward its nearest living enemy, `[B, 3]`.
    #[pyo3(signature = (out, lookahead=3))]
    fn ego_waypoints(&self, py: Python<'_>, mut out: RwF<'_>, lookahead: usize) -> PyResult<()> {
        let o = out.as_slice_mut()?;
        want("out", o.len(), self.env.num_envs() * 3)?;
        let env = &self.env;
        py.detach(|| env.ego_waypoints(lookahead, o));
        Ok(())
    }

    /// Walk point and look point from each env's ego toward its nearest living enemy, `[B, 3]` each.
    #[pyo3(signature = (walk, look, lookahead=3, look_nodes=48, slot=0, legal=false))]
    #[allow(clippy::too_many_arguments)]
    fn ego_routes(
        &self, py: Python<'_>, mut walk: RwF<'_>, mut look: RwF<'_>, lookahead: usize, look_nodes: usize, slot: usize, legal: bool,
    ) -> PyResult<()> {
        let (w, l) = (walk.as_slice_mut()?, look.as_slice_mut()?);
        want("walk", w.len(), self.env.num_envs() * 3)?;
        want("look", l.len(), self.env.num_envs() * 3)?;
        let env = &self.env;
        if slot >= self.env.pmax {
            return Err(PyValueError::new_err("slot out of range"));
        }
        py.detach(|| env.slot_routes(slot, legal, lookahead, look_nodes, w, l));
        Ok(())
    }

    /// Open-loop movement replay of recorded inputs; see `env::replay_movement`.
    #[allow(clippy::too_many_arguments)]
    fn replay_movement(
        &self,
        py: Python<'_>,
        ticks: usize,
        pos0: RoF<'_>,
        vel0: RoF<'_>,
        duck0: RoF<'_>,
        grounded0: RoU8<'_>,
        jump_held0: RoU8<'_>,
        max_speed: RoF<'_>,
        yaw: RoF<'_>,
        buttons: RoU8<'_>,
        mut out_pos: RwF<'_>,
        mut out_vel: RwF<'_>,
        mut out_grounded: RwU8<'_>,
        mut out_duck: RwF<'_>,
    ) -> PyResult<()> {
        let (pos0, vel0, duck0) = (pos0.as_slice()?, vel0.as_slice()?, duck0.as_slice()?);
        let (grounded0, jump_held0, max_speed) = (grounded0.as_slice()?, jump_held0.as_slice()?, max_speed.as_slice()?);
        let (yaw, buttons) = (yaw.as_slice()?, buttons.as_slice()?);
        let s = duck0.len();
        want("pos0", pos0.len(), s * 3)?;
        want("vel0", vel0.len(), s * 3)?;
        want("grounded0", grounded0.len(), s)?;
        want("jump_held0", jump_held0.len(), s)?;
        want("max_speed", max_speed.len(), s)?;
        want("yaw", yaw.len(), s * ticks)?;
        want("buttons", buttons.len(), s * ticks * env::NUM_BUTTONS)?;
        let (op, ov) = (out_pos.as_slice_mut()?, out_vel.as_slice_mut()?);
        let (og, od) = (out_grounded.as_slice_mut()?, out_duck.as_slice_mut()?);
        want("out_pos", op.len(), s * ticks * 3)?;
        want("out_vel", ov.len(), s * ticks * 3)?;
        want("out_grounded", og.len(), s * ticks)?;
        want("out_duck", od.len(), s * ticks)?;
        let (world, mp, dt) = (&*self.env.world, &self.env.mp, self.env.sp.tick_dt);
        py.detach(|| {
            env::replay_movement(
                world, mp, dt, ticks, pos0, vel0, duck0, grounded0, jump_held0, max_speed, yaw, buttons, op, ov, og, od,
            )
        });
        Ok(())
    }

    /// For each segment a[i] -> b[i] (`[N,3]` each): 1 if blocked by a triangle with
    /// `flags & mask != 0`.
    fn occluded(&self, a: RoF<'_>, b: RoF<'_>, mask: u8, mut out: RwU8<'_>) -> PyResult<()> {
        let (a, b, o) = (a.as_slice()?, b.as_slice()?, out.as_slice_mut()?);
        want("b", b.len(), a.len())?;
        want("out", o.len() * 3, a.len())?;
        for (i, r) in o.iter_mut().enumerate() {
            let pa = v3(a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
            let pb = v3(b[i * 3], b[i * 3 + 1], b[i * 3 + 2]);
            *r = self.env.world.occluded(pa, pb, mask) as u8;
        }
        Ok(())
    }

    /// (health damage, armor lost) for one bullet hit.
    fn damage(&self, weapon_id: u16, distance: f32, hitgroup: u8, armor: i32, helmet: bool) -> PyResult<(i32, i32)> {
        let def = combat::weapon_def(weapon_id)
            .ok_or_else(|| PyKeyError::new_err(format!("no weapon definition for item id {weapon_id}")))?;
        Ok(combat::compute_damage(def, &self.env.cp, distance, hitgroup, armor, helmet))
    }
}

impl SimCore {
    fn check_out(&self, out: &StepOut) -> PyResult<()> {
        let (b, p) = (self.env.num_envs(), self.env.pmax);
        want("players", out.players.len(), b * p * env::PLAYER_FEATS)?;
        want("globals", out.globals.len(), b * env::GLOBAL_FEATS)?;
        want("events", out.events.len(), b * env::MAX_EVENTS * env::EVENT_FIELDS)?;
        want("n_events", out.n_events.len(), b)?;
        want("reward", out.reward.len(), b * p)?;
        want("terminated", out.terminated.len(), b)?;
        want("truncated", out.truncated.len(), b)?;
        want("obs", out.obs.len(), b * p * self.env.obs_dim())
    }
}

/// Walk graph over a collision mesh for path queries from Python. Build once per map.
#[pyclass]
struct NavMesh {
    nav: crate::nav::Nav,
    world: World,
}

#[pymethods]
impl NavMesh {
    /// `tris` float32 `[N,3,3]`, `flags` uint8 `[N]`, `seeds` float32 `[K,3]`: feet positions
    /// on or just above walkable floor; the graph is everything walkable from them.
    #[new]
    fn new(py: Python<'_>, tris: RoF<'_>, flags: RoU8<'_>, seeds: RoF<'_>) -> PyResult<NavMesh> {
        let (tris, flags, seeds) = (tris.as_slice()?, flags.as_slice()?, seeds.as_slice()?);
        want("tris", tris.len(), flags.len() * 9)?;
        if seeds.is_empty() || seeds.len() % 3 != 0 {
            return Err(PyValueError::new_err("seeds must be a non-empty [K,3] array"));
        }
        let pts: Vec<_> = seeds.chunks(3).map(|c| v3(c[0], c[1], c[2])).collect();
        let (nav, world) = py.detach(|| {
            let world = World::new(tris, flags);
            (crate::nav::Nav::build(&world, &pts), world)
        });
        if nav.nodes.is_empty() {
            return Err(PyValueError::new_err("no seed landed on walkable floor"));
        }
        Ok(NavMesh { nav, world })
    }

    #[getter]
    fn num_nodes(&self) -> usize {
        self.nav.nodes.len()
    }

    /// Graph node nearest to `pos` (searched in its 32 u cell and the 8 around it), or None.
    fn nearest(&self, pos: [f32; 3]) -> Option<[f32; 3]> {
        self.nav.nearest(v3(pos[0], pos[1], pos[2])).map(|i| self.nav.nodes[i as usize].to_array())
    }

    /// Point to walk toward from `start` to reach `goal`: the node `lookahead` edges along
    /// the shortest walkable path (`goal` itself once both snap to the same node). None when
    /// either end is off the graph or no walking path exists.
    #[pyo3(signature = (start, goal, lookahead=3))]
    fn waypoint(&self, start: [f32; 3], goal: [f32; 3], lookahead: usize) -> Option<[f32; 3]> {
        self.nav
            .waypoint(v3(start[0], start[1], start[2]), v3(goal[0], goal[1], goal[2]), lookahead)
            .map(|p| p.to_array())
    }

    /// `(walk point, look point)` from `start` toward `goal`: the walk point is `waypoint`, the
    /// look point the farthest point of the path (up to `look_nodes` edges ahead) in unbroken
    /// sight from eye height, i.e. the next corner. None when there is no walking path.
    #[pyo3(signature = (start, goal, lookahead=3, look_nodes=48))]
    fn route(&self, start: [f32; 3], goal: [f32; 3], lookahead: usize, look_nodes: usize) -> Option<([f32; 3], [f32; 3])> {
        self.nav
            .route(&self.world, v3(start[0], start[1], start[2]), v3(goal[0], goal[1], goal[2]), lookahead, look_nodes)
            .map(|(w, l)| (w.to_array(), l.to_array()))
    }

    /// Edges the flood fill proposed and walking with the movement code rejected, flat
    /// `[m*6]` (from xyz, to xyz).
    fn pruned_edges(&self) -> Vec<f32> {
        self.nav.pruned.iter().flat_map(|(a, b)| [a.x, a.y, a.z, b.x, b.y, b.z]).collect()
    }

    #[getter]
    fn num_edges(&self) -> usize {
        self.nav.num_edges()
    }

    /// All node positions, flat `[n*3]` (for plotting and tests).
    fn nodes(&self) -> Vec<f32> {
        self.nav.nodes.iter().flat_map(|p| p.to_array()).collect()
    }
}

/// `env::on_teammate` over a batch, for offline checks with the exact pipeline code: `eye`,
/// `aim` float32 `[N,3]`, `dist` `[N]`, teammate body segments `lo`, `hi` `[N,M,3]` (NaN rows =
/// no teammate). True where detection i sits on any of its teammates.
#[pyfunction]
fn on_teammate_batch(eye: RoF<'_>, aim: RoF<'_>, dist: RoF<'_>, lo: RoF<'_>, hi: RoF<'_>, deg: f32, tol: f32) -> PyResult<Vec<bool>> {
    let (eye, aim, dist, lo, hi) = (eye.as_slice()?, aim.as_slice()?, dist.as_slice()?, lo.as_slice()?, hi.as_slice()?);
    let n = dist.len();
    want("eye", eye.len(), n * 3)?;
    want("aim", aim.len(), n * 3)?;
    want("hi", hi.len(), lo.len())?;
    if n == 0 || lo.len() % (n * 3) != 0 {
        return Err(PyValueError::new_err("lo / hi must be [N, M, 3]"));
    }
    let m = lo.len() / (n * 3);
    let at = |a: &[f32], i: usize| v3(a[i * 3], a[i * 3 + 1], a[i * 3 + 2]);
    Ok((0..n)
        .map(|i| {
            (0..m).any(|j| {
                let (l, h) = (at(lo, i * m + j), at(hi, i * m + j));
                l.x.is_finite() && env::on_teammate(at(eye, i), at(aim, i), dist[i], l, h, deg, tol)
            })
        })
        .collect())
}

#[pymodule]
fn cs2rl_sim_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SimCore>()?;
    m.add_function(wrap_pyfunction!(on_teammate_batch, m)?)?;
    m.add_class::<NavMesh>()?;
    m.add("PLAYER_FEATS", env::PLAYER_FEATS)?;
    m.add("GLOBAL_FEATS", env::GLOBAL_FEATS)?;
    m.add("EVENT_FIELDS", env::EVENT_FIELDS)?;
    m.add("MAX_EVENTS", env::MAX_EVENTS)?;
    m.add("NUM_BUTTONS", env::NUM_BUTTONS)?;
    m.add("MAX_PLAYERS", env::MAXP)?;
    m.add("OBS_SELF", env::OBS_SELF)?;
    m.add("OBS_OTHER", env::OBS_OTHER)?;
    m.add("OBS_SOUND", env::OBS_SOUND)?;
    m.add("OBS_BOMB", env::OBS_BOMB)?;
    m.add("MAX_DETS", env::MAX_DETS)?;
    m.add("PF_WALK_HELD", env::PF_WALK_HELD)?;
    m.add("PF_BOMB_PROGRESS", env::PF_BOMB_PROGRESS)?;
    m.add("BLOCK_PLAYER", crate::world::BLOCK_PLAYER)?;
    m.add("BLOCK_BULLET", crate::world::BLOCK_BULLET)?;
    m.add("BLOCK_VISION", crate::world::BLOCK_VISION)?;
    Ok(())
}
