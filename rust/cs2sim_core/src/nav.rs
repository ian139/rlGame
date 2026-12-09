//! Walkable-node graph for scripted-bot pathfinding, built by flood fill from seed points
//! with the same hull traces the movement code uses. Bots do not jump or duck, so edges
//! cover walking, steps, ramps and drops only.

use std::cell::RefCell;
use std::collections::{BinaryHeap, HashMap};
use std::sync::OnceLock;

use rayon::prelude::*;

use crate::math::{v3, V3};
use crate::world::{World, BLOCK_PLAYER};

const CELL: f32 = 32.0;
const STEP: f32 = 18.0;
/// Highest rise between neighbouring cells: a 45 degree walkable ramp over one cell.
const MAX_RISE: f32 = 34.0;
const MAX_DROP: f32 = 72.0;
const NONE: u32 = u32::MAX;
const DIRS: [(i32, i32); 8] = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)];
const MAX_NODES: usize = 200_000;

pub struct Nav {
    pub nodes: Vec<V3>,
    edges: Vec<[u32; 8]>,
    cells: HashMap<(i32, i32), Vec<u32>>,
    /// Walking distance between every pair of nodes in whole units (`u16::MAX` = no path),
    /// row = from, column = to. Built on first use (about n^2 * 2 bytes).
    all_pairs: OnceLock<Vec<u16>>,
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

fn cell_of(p: V3) -> (i32, i32) {
    ((p.x / CELL).floor() as i32, (p.y / CELL).floor() as i32)
}

impl Nav {
    /// Flood fill from `seeds` (feet positions on or just above a floor).
    pub fn build(world: &World, seeds: &[V3]) -> Nav {
        let mins = v3(-16.0, -16.0, 0.0);
        let maxs = v3(16.0, 16.0, 72.0);
        let mut nav = Nav { nodes: Vec::new(), edges: Vec::new(), cells: HashMap::new(), all_pairs: OnceLock::new() };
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
        nav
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

    /// Point to walk toward from `from` to get to `to`: the node `lookahead` edges along the
    /// A* path. None when either end is off the graph or no path exists.
    pub fn waypoint(&self, from: V3, to: V3, lookahead: usize) -> Option<V3> {
        let (s, g) = (self.nearest(from)?, self.nearest(to)?);
        if s == g {
            return Some(to);
        }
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
            // Walk back from the goal, keeping the last `lookahead + 1` nodes nearest the start.
            let mut chain = Vec::with_capacity(64);
            let mut n = g;
            while n != NONE {
                chain.push(n);
                n = parent[n as usize];
            }
            let idx = chain.len().saturating_sub(1 + lookahead);
            Some(self.nodes[chain[idx] as usize])
        })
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
        // Unreachable target (outside the floor) gives no waypoint.
        assert!(nav.waypoint(start, v3(5000.0, 5000.0, 0.0), 1).is_none());
        // Walking distance goes around the wall: far longer than the 440 u straight line, and
        // it shrinks along the path.
        let d0 = nav.distance(start, goal).expect("distance exists");
        assert!(d0 > 900.0 && d0 < 1400.0, "distance {d0}");
        let mid = nav.waypoint(start, goal, 6).unwrap();
        assert!(nav.distance(mid, goal).unwrap() < d0 - 100.0);
        assert_eq!(nav.distance(start, start), Some(0.0));
        assert!(nav.distance(start, v3(5000.0, 5000.0, 0.0)).is_none());
    }
}
