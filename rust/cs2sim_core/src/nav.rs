//! Walkable-node graph for scripted-bot pathfinding, built by flood fill from seed points
//! with the same hull traces the movement code uses. Bots do not jump or duck, so edges
//! cover walking, steps, ramps and drops only.

use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::math::{v3, V3};
use crate::movement::{self, MoveCmd, MoveParams, MoveState};
use crate::world::{World, BLOCK_PLAYER, BLOCK_VISION};

const CELL: f32 = 32.0;
const STEP: f32 = 18.0;
/// Highest rise between neighbouring cells: a 45 degree walkable ramp over one cell.
const MAX_RISE: f32 = 34.0;
const MAX_DROP: f32 = 72.0;
const NONE: u32 = u32::MAX;
/// Standing eye height above the feet, for the look point's sight test.
const EYE: f32 = 64.0;
const DIRS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];
const MAX_NODES: usize = 200_000;

/// The last A* chain a caller asked for: (start node, goal node, chain or None if no path).
pub type ChainCache = Option<(u32, u32, Option<Vec<u32>>)>;

pub struct Nav {
    pub nodes: Vec<V3>,
    edges: Vec<[u32; 8]>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    /// Walking distance between every pair of nodes in whole units (`u16::MAX` = no path),
    /// row = from, column = to. Built on first use (about n^2 * 2 bytes).
    all_pairs: OnceLock<Vec<u16>>,
    /// Edges the flood fill found that a walking player could not cross (`prune_unwalkable`),
    /// as (from, to) node positions.
    pub pruned: Vec<(V3, V3)>,
}

thread_local! {
    static SCRATCH: RefCell<(Vec<f32>, Vec<u32>, Vec<u32>, u32)> = const { RefCell::new((Vec::new(), Vec::new(), Vec::new(), 0)) };
}

#[derive(PartialEq)]
struct Open(f32, u32);
impl Eq for Open {}
impl Ord for Open {
    fn cmp(&self, o: &Self) -> std::cmp::Ordering {
        o.0.partial_cmp(&self.0).unwrap_or(std::cmp::Ordering::Equal).then(o.1.cmp(&self.1))
    }
}
impl PartialOrd for Open {
    fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(o))
    }
}

/// How far (u, sideways) a path node may lie off the straight line to a walk point beyond it.
const PATH_STRAIGHT: f32 = 20.0;
const EDGE_WALK_TICKS: usize = 96;
const EDGE_ARRIVE: f32 = 12.0;

/// Can a standing player at `a` reach `b` by holding forward toward it?
fn walks(world: &World, mp: &MoveParams, a: V3, b: V3) -> bool {
    let mut st = MoveState::spawn(a + v3(0.0, 0.0, 1.0));
    movement::settle(world, mp, &mut st);
    for _ in 0..EDGE_WALK_TICKS {
        let d = b - st.pos;
        if d.len2d() <= EDGE_ARRIVE && d.z.abs() <= STEP {
            return true;
        }
        let cmd = MoveCmd { forward: 1.0, side: 0.0, jump: false, duck: false, walk: false, yaw_deg: d.y.atan2(d.x).to_degrees(), max_speed: 215.0 };
        movement::tick(world, mp, &mut st, &cmd, 1.0 / 64.0);
    }
    false
}

fn cell_of(p: V3) -> (i32, i32) {
    ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32)
}

impl Nav {
    /// Flood fill from `seeds` (feet positions on or just above a floor).
    pub fn build(world: &World, seeds: &[V3]) -> Nav {
        let mins = v3(-16.0, -16.0, 0.0);
        let maxs = v3(16.0, 16.0, 72.0);
        let mut nav = Nav { nodes: Vec::new(), edges: Vec::new(), cells: HashMap::new(), all_pairs: OnceLock::new(), pruned: Vec::new() };
        let mut queue: Vec<u32> = Vec::new();
        // Standing spot in cell `c` reached by dropping the hull from height `z_top`.
        let land = |c: (i32, i32), z_top: f32| -> Option<V3> {
            let x = (c.0 as f32 + 0.5) * CELL;
            let y = (c.1 as f32 + 0.5) * CELL;
            let t = world.trace_box(v3(x, y, z_top), v3(x, y, z_top - MAX_RISE - MAX_DROP - STEP), mins, maxs, BLOCK_PLAYER);
            (t.hit && !t.start_solid && t.normal.z >= 0.7).then_some(t.end)
        };
        for &s in seeds {
            if let Some(p) = land(cell_of(s), s.z + STEP) {
                let id = nav.add(p);
                if id as usize == nav.nodes.len() - 1 && !queue.contains(&id) {
                    queue.push(id);
                }
            }
        }
        let mut head = 0;
        while head < queue.len() && nav.nodes.len() < MAX_NODES {
            let a = queue[head];
            head += 1;
            let pa = nav.nodes[a as usize];
            let ca = cell_of(pa);
            for (k, d) in DIRS.iter().enumerate() {
                let cb = (ca.0 + d.0, ca.1 + d.1);
                let tx = (cb.0 as f32 + 0.5) * CELL;
                let ty = (cb.1 as f32 + 0.5) * CELL;
                // Walk across at step height, or at ramp height when that is blocked.
                let mut reached = None;
                for lift in [STEP, MAX_RISE] {
                    let from = pa + v3(0.0, 0.0, lift);
                    let up = world.trace_box(pa + v3(0.0, 0.0, 0.5), from, mins, maxs, BLOCK_PLAYER);
                    if up.hit {
                        continue;
                    }
                    let across = world.trace_box(from, v3(tx, ty, from.z), mins, maxs, BLOCK_PLAYER);
                    if !across.hit && !across.start_solid {
                        reached = Some(from.z);
                        break;
                    }
                }
                let Some(z_top) = reached else { continue };
                let Some(pb) = land(cb, z_top) else { continue };
                if pb.z - pa.z > MAX_RISE || pa.z - pb.z > MAX_DROP {
                    continue;
                }
                let before = nav.nodes.len();
                let b = nav.add(pb);
                nav.edges[a as usize][k] = b;
                if nav.nodes.len() > before {
                    queue.push(b);
                }
            }
        }
        nav.prune_unwalkable(world);
        nav
    }

    /// Remove every edge a player cannot walk with the real movement code.
    ///
    /// The flood fill accepts an edge on hull traces alone, which lets through ledges higher
    /// than a step and gaps a corner blocks. Here each directed edge is walked: a standing
    /// player at the from node holds forward toward the to node (view re-aimed every tick)
    /// for up to `EDGE_WALK_TICKS` at 64 Hz, and the edge stays only if it gets within
    /// `EDGE_ARRIVE` u of the to node at about its height.
    fn prune_unwalkable(&mut self, world: &World) {
        let mp = MoveParams::default();
        let failed: Vec<(usize, usize)> = (0..self.nodes.len())
            .into_par_iter()
            .flat_map_iter(|a| {
                let nav = &*self;
                let mp = &mp;
                (0..8).filter_map(move |k| {
                    let b = nav.edges[a][k];
                    (b != NONE && !walks(world, mp, nav.nodes[a], nav.nodes[b as usize])).then_some((a, k))
                })
            })
            .collect();
        for (a, k) in failed {
            self.pruned.push((self.nodes[a], self.nodes[self.edges[a][k] as usize]));
            self.edges[a][k] = NONE;
        }
    }

    /// Directed edges in the graph.
    pub fn num_edges(&self) -> usize {
        self.edges.iter().map(|e| e.iter().filter(|&&b| b != NONE).count()).sum()
    }

    fn add(&mut self, p: V3) -> u32 {
        let c = cell_of(p);
        let list = self.cells.entry(c).or_default();
        for &i in list.iter() {
            if (self.nodes[i as usize].z - p.z).abs() < STEP {
                return i;
            }
        }
        let id = self.nodes.len() as u32;
        list.push(id);
        self.nodes.push(p);
        self.edges.push([NONE; 8]);
        id
    }

    /// Node nearest to `p` in its cell or the 8 around it.
    pub fn nearest(&self, p: V3) -> Option<u32> {
        let c = cell_of(p);
        let mut best = None;
        let mut best_d = f32::MAX;
        for dx in -1..=1 {
            for dy in -1..=1 {
                if let Some(list) = self.cells.get(&(c.0 + dx, c.1 + dy)) {
                    for &i in list {
                        let q = self.nodes[i as usize];
                        let d = (q.x - p.x).powi(2) + (q.y - p.y).powi(2) + 4.0 * (q.z - p.z).powi(2);
                        if d < best_d {
                            best_d = d;
                            best = Some(i);
                        }
                    }
                }
            }
        }
        best
    }

    /// Walking distance in units from `from` to `to` along the graph, or None when either
    /// end is off the graph or no path exists. O(1) after the first call builds the table.
    pub fn distance(&self, from: V3, to: V3) -> Option<f32> {
        let (s, g) = (self.nearest(from)? as usize, self.nearest(to)? as usize);
        let n = self.nodes.len();
        let table = self.all_pairs.get_or_init(|| {
            let mut t = vec![u16::MAX; n * n];
            t.par_chunks_mut(n).enumerate().for_each(|(src, row)| {
                let mut dist = vec![f32::MAX; n];
                let mut open = BinaryHeap::new();
                dist[src] = 0.0;
                open.push(Open(0.0, src as u32));
                while let Some(Open(d, a)) = open.pop() {
                    if d > dist[a as usize] {
                        continue;
                    }
                    for &b in self.edges[a as usize].iter() {
                        if b == NONE {
                            continue;
                        }
                        let c = d + (self.nodes[b as usize] - self.nodes[a as usize]).len();
                        if c < dist[b as usize] {
                            dist[b as usize] = c;
                            open.push(Open(c, b));
                        }
                    }
                }
                for (o, &d) in row.iter_mut().zip(dist.iter()) {
                    *o = if d < 65_000.0 { d.round() as u16 } else { u16::MAX };
                }
            });
            t
        });
        let d = table[s * n + g];
        (d != u16::MAX).then_some(d as f32)
    }

    /// Node indices of the A* path from node `s` to node `g`, goal first. None when no path exists.
    fn chain(&self, s: u32, g: u32) -> Option<Vec<u32>> {
        let goal = self.nodes[g as usize];
        SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            let (cost, parent, stamp, epoch) = &mut *sc;
            if cost.len() != self.nodes.len() {
                cost.clear();
                cost.resize(self.nodes.len(), 0.0);
                parent.clear();
                parent.resize(self.nodes.len(), NONE);
                stamp.clear();
                stamp.resize(self.nodes.len(), 0);
                *epoch = 0;
            }
            *epoch += 1;
            let ep = *epoch;
            let mut open = BinaryHeap::new();
            cost[s as usize] = 0.0;
            parent[s as usize] = NONE;
            stamp[s as usize] = ep;
            open.push(Open((self.nodes[s as usize] - goal).len(), s));
            let mut found = false;
            let mut expanded = 0;
            while let Some(Open(_, a)) = open.pop() {
                if a == g {
                    found = true;
                    break;
                }
                expanded += 1;
                if expanded > 40_000 {
                    break;
                }
                let pa = self.nodes[a as usize];
                for &b in self.edges[a as usize].iter() {
                    if b == NONE {
                        continue;
                    }
                    let pb = self.nodes[b as usize];
                    let c = cost[a as usize] + (pb - pa).len();
                    if stamp[b as usize] != ep || c < cost[b as usize] {
                        stamp[b as usize] = ep;
                        cost[b as usize] = c;
                        parent[b as usize] = a;
                        open.push(Open(c + (pb - goal).len(), b));
                    }
                }
            }
            if !found {
                return None;
            }
            let mut chain = Vec::with_capacity(64);
            let mut n = g;
            while n != NONE {
                chain.push(n);
                n = parent[n as usize];
            }
            Some(chain)
        })
    }

    /// Point to walk toward from `from` to get to `to`: the node `lookahead` edges along the
    /// A* path, or a nearer one where the path bends before that (`walk_index`). None when
    /// either end is off the graph or no path exists.
    pub fn waypoint(&self, from: V3, to: V3, lookahead: usize) -> Option<V3> {
        let (s, g) = (self.nearest(from)?, self.nearest(to)?);
        if s == g {
            return Some(to);
        }
        let chain = self.chain(s, g)?;
        Some(self.nodes[chain[chain.len() - 1 - self.walk_index(&chain, from, lookahead)] as usize])
    }

    /// How many edges along `chain` (goal first) a walker at `from` may head for: up to
    /// `lookahead`, fewer where the path bends before that. Heading for a node past a bend
    /// cuts the corner, and where the path bends to climb a step in stages the cut leads
    /// into the ledge it was going round.
    fn walk_index(&self, chain: &[u32], from: V3, lookahead: usize) -> usize {
        let last = chain.len() - 1;
        let at = |k: usize| self.nodes[chain[last - k.min(last)] as usize];
        let straight = |k: usize| {
            let (d, len) = (at(k) - from, (at(k) - from).len2d().max(1.0));
            (1..k).all(|j| {
                let q = at(j) - from;
                let along = ((q.x * d.x + q.y * d.y) / (len * len)).clamp(0.0, 1.0);
                (q.x * d.y - q.y * d.x).abs() / len <= PATH_STRAIGHT && (q.z - d.z * along).abs() <= STEP
            })
        };
        (1..=lookahead.min(last)).rev().find(|&k| straight(k)).unwrap_or(lookahead.min(1).min(last))
    }

    /// Walk point and look point for a walker at `from` heading to `to`.
    ///
    /// The walk point is the path node up to `lookahead` edges on, or a nearer one where the
    /// path bends before that (so it never cuts a corner). The look point is where a walker
    /// would rest its view: the farthest node of the path, up to `look_nodes` edges ahead,
    /// that is in unbroken sight from eye height (the next corner), never nearer than the
    /// walk point. It is always a point of the path on the floor and never `to` itself, so
    /// it follows the direction of travel and does not aim at whoever stands at the goal.
    /// Both are feet positions.
    pub fn route(&self, world: &World, from: V3, to: V3, lookahead: usize, look_nodes: usize) -> Option<(V3, V3)> {
        self.route_cached(world, from, to, lookahead, look_nodes, &mut None)
    }

    /// `route`, reusing the A* chain in `cache` when the start and goal nodes are the ones it
    /// was found for. A* is deterministic given (start node, goal node), so the result is
    /// identical to `route`'s; only the search is skipped.
    pub fn route_cached(
        &self, world: &World, from: V3, to: V3, lookahead: usize, look_nodes: usize, cache: &mut ChainCache,
    ) -> Option<(V3, V3)> {
        let (s, g) = (self.nearest(from)?, self.nearest(to)?);
        if s == g {
            return Some((to, self.nodes[s as usize]));
        }
        let hit = matches!(cache, Some((cs, cg, _)) if *cs == s && *cg == g);
        if !hit {
            *cache = Some((s, g, self.chain(s, g)));
        }
        let chain = cache.as_ref().and_then(|(_, _, c)| c.as_ref())?;
        let last = chain.len() - 1;
        let at = |k: usize| self.nodes[chain[last - k.min(last)] as usize];
        let walk = self.walk_index(&chain, from, lookahead);
        let eye = v3(0.0, 0.0, EYE);
        let mut look = walk;
        for k in look + 1..=look_nodes.min(last) {
            if world.ray(from + eye, at(k) + eye, BLOCK_VISION).is_some() {
                break;
            }
            look = k;
        }
        Some((at(walk), at(look)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad(v: &mut Vec<f32>, a: [f32; 3], b: [f32; 3], c: [f32; 3], d: [f32; 3]) {
        for p in [a, b, c, a, c, d] {
            v.extend_from_slice(&p);
        }
    }

    /// A 640 x 640 floor split by a wall with a gap at one end: the path must go around.
    #[test]
    fn path_goes_around_a_wall() {
        let mut v = Vec::new();
        quad(&mut v, [0.0, 0.0, 0.0], [640.0, 0.0, 0.0], [640.0, 640.0, 0.0], [0.0, 640.0, 0.0]);
        // Wall along x = 320 from y = 0 to y = 480, 200 high, 8 thick.
        for x in [316.0, 324.0] {
            quad(&mut v, [x, 0.0, 0.0], [x, 480.0, 0.0], [x, 480.0, 200.0], [x, 0.0, 200.0]);
        }
        quad(&mut v, [316.0, 480.0, 0.0], [324.0, 480.0, 0.0], [324.0, 480.0, 200.0], [316.0, 480.0, 200.0]);
        let flags = vec![7u8; v.len() / 9];
        let world = World::new(&v, &flags);
        let start = v3(100.0, 100.0, 1.0);
        let goal = v3(540.0, 100.0, 1.0);
        let nav = Nav::build(&world, &[start]);
        assert!(nav.nodes.len() > 200, "flood fill found {} nodes", nav.nodes.len());
        // Follow waypoints; the walk must pass the gap (y > 480) and reach the goal.
        let mut p = start;
        let mut max_y: f32 = 0.0;
        let mut steps = 0;
        while (p - goal).len2d() > 40.0 && steps < 200 {
            let w = nav.waypoint(p, goal, 1).expect("path exists");
            // No waypoint may sit inside the wall slab.
            assert!(!(w.x > 300.0 && w.x < 340.0 && w.y < 464.0), "waypoint {w:?} is in the wall");
            p = w;
            max_y = max_y.max(p.y);
            steps += 1;
        }
        assert!((p - goal).len2d() <= 40.0, "did not reach the goal in {steps} steps");
        assert!(max_y > 480.0, "path did not go through the gap (max y {max_y})");
        // The look point from the start is in sight, on the far side of nothing: the goal is
        // behind the wall, so it is a point on the way to the gap, at least as far as the walk point.
        let (walk, look) = nav.route(&world, start, goal, 3, 48).expect("path exists");
        assert!((walk - start).len2d() <= (nav.waypoint(start, goal, 3).unwrap() - start).len2d() + 0.5);
        let eye = v3(0.0, 0.0, EYE);
        assert!(world.ray(start + eye, look + eye, BLOCK_VISION).is_none(), "look point {look:?} is hidden");
        assert!(look.x < 316.0 && look.y > 300.0, "look point {look:?} should be up toward the gap");
        assert!((look - start).len2d() >= (walk - start).len2d());
        // With the whole path in sight the look point is the path's last node, not the goal itself.
        let open = v3(100.0, 400.0, 1.0);
        let end = nav.route(&world, start, open, 3, 48).unwrap().1;
        assert!(end != open && (end - open).len2d() < 40.0 && end == nav.nodes[nav.nearest(open).unwrap() as usize]);
        assert!(nav.route(&world, start, v3(5000.0, 5000.0, 0.0), 3, 48).is_none());
        // Unreachable target (outside the floor) gives no waypoint.
        assert!(nav.waypoint(start, v3(5000.0, 5000.0, 0.0), 1).is_none());
        // Walking distance goes around the wall: far longer than the 440 u straight line, and
        // it shrinks along the path.
        let d0 = nav.distance(start, goal).expect("distance exists");
        assert!(d0 > 900.0 && d0 < 1400.0, "distance {d0}");
        // A waypoint is at least one cell on (it stops early where the path bends).
        let mid = nav.waypoint(start, goal, 6).unwrap();
        assert!(nav.distance(mid, goal).unwrap() < d0 - 30.0);
        assert_eq!(nav.distance(start, start), Some(0.0));
        assert!(nav.distance(start, v3(5000.0, 5000.0, 0.0)).is_none());
    }
}
