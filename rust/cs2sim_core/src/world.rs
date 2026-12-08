//! Static collision world: a triangle soup behind a flattened BVH.
//!
//! Units are Source world units (f32), z up. Three queries:
//! - `ray` / `occluded`: segment vs triangles (double-sided Moller-Trumbore).
//! - `trace_box`: continuous swept AABB vs triangles (separating-axis sweep over 13 axes),
//!   with Quake/Source trace semantics (`fraction`, `start_solid`, DIST_EPSILON back-off).
//! - `box_overlaps`: static AABB vs triangles.
//!
//! Conventions that callers rely on:
//! - Touching is not overlapping. A box whose face lies exactly on a surface is free to move
//!   parallel to it or away from it; moving into it yields `fraction == 0`.
//! - Back-off is measured along the contact normal, as in Quake/Source
//!   (`fraction = (d1 - DIST_EPSILON) / (d1 - d2)` with plane distances): after a hit the box
//!   sits DIST_EPSILON away from the contact plane. For a head-on hit this equals backing off
//!   DIST_EPSILON along the motion; for a glancing hit it backs off further along the motion.
//! - `tri` indices returned by queries index the arrays passed to `World::new`.
//! - Box half extents below MIN_HALF_EXTENT (including zero and inverted mins/maxs) are raised
//!   to it, so a point or flat hull is swept as a tiny box instead of passing through.
//! - A query with a NaN or infinite input is reported as blocked at its start (see each
//!   query), so a bad velocity stops the mover instead of teleporting it through geometry.

use crate::math::{v3, V3};

/// Triangle blocks player hull movement.
pub const BLOCK_PLAYER: u8 = 1;
/// Triangle blocks hitscan bullets.
pub const BLOCK_BULLET: u8 = 2;
/// Triangle blocks line of sight.
pub const BLOCK_VISION: u8 = 4;
/// Distance (world units) a box trace stops short of a surface. SDK: DIST_EPSILON = 0.03125.
pub const DIST_EPSILON: f32 = 0.03125;

/// Max triangles per BVH leaf.
const LEAF_SIZE: usize = 4;
/// Bins per axis for the binned SAH split.
const SAH_BINS: usize = 12;
/// Below this depth splits use binned SAH; deeper levels use median splits, which bounds the
/// tree depth at SAH_MAX_DEPTH + log2(n) and keeps traversal inside the fixed stack.
const SAH_MAX_DEPTH: u32 = 36;
/// Traversal stack size (entries).
const STACK: usize = 64;
/// Node bounds are grown by this many world units so slab-test rounding at coordinates of a
/// few thousand units (f32 ulp ~2.4e-4) can never cull a triangle lying on a node face.
const NODE_PAD: f32 = 0.01;
/// Triangles whose doubled area squared is below this (units^4) are dropped as degenerate.
const DEGENERATE_AREA2_SQ: f32 = 1e-8;
/// Ray hits accept barycentrics this far outside the triangle so rays cannot leak through
/// the shared edge of two adjacent triangles. The ray kernel runs in f64 (see `tri_ray`),
/// whose rounding error on u, v is orders of magnitude below this.
const BARY_EPS: f64 = 1e-9;
/// Smallest box half extent (world units) used by `trace_box` / `box_overlaps`. A box with
/// zero thickness has an empty overlap interval on that axis and would never register.
const MIN_HALF_EXTENT: f32 = 1.0 / 256.0;
/// A box that starts inside a triangle is blocked only when the motion points into the
/// surface by more than this sine (about 0.006 degrees); float noise on a clipped velocity
/// must not read as "deepening".
const DEEPEN_TOL: f32 = 1e-4;

/// Result of `World::ray`.
#[derive(Copy, Clone, Debug)]
pub struct RayHit {
    /// Fraction in [0,1] along a->b.
    pub t: f32,
    /// Index of the triangle in the arrays given to `World::new`; u32::MAX for the
    /// "non-finite input" result.
    pub tri: u32,
    /// Unit triangle normal, flipped to face against the ray; ZERO for the "non-finite
    /// input" result.
    pub normal: V3,
}

/// Result of `World::trace_box`.
#[derive(Copy, Clone, Debug)]
pub struct Trace {
    /// Fraction of start->end travelled, in [0,1], already backed off.
    pub fraction: f32,
    /// Box origin at `fraction` (exactly `end` when nothing was hit).
    pub end: V3,
    /// Unit contact normal pointing away from the surface toward the box; ZERO if no hit
    /// (and for the "non-finite input" result).
    pub normal: V3,
    /// True when the motion was blocked before reaching `end`.
    pub hit: bool,
    /// True when the box overlapped a masked triangle at `start`.
    pub start_solid: bool,
    /// Blocking triangle (index into the arrays given to `World::new`); u32::MAX if none.
    pub tri: u32,
}

#[derive(Copy, Clone)]
struct Node {
    bmin: V3,
    bmax: V3,
    /// Interior: index of the left child (right child is `a + 1`). Leaf: first triangle.
    a: u32,
    /// Triangle count; 0 marks an interior node.
    n: u32,
}

/// Immutable collision world. Plain owned data, so it is Send + Sync.
pub struct World {
    nodes: Vec<Node>,
    /// Triangles in BVH leaf order.
    tris: Vec<[V3; 3]>,
    /// BLOCK_* bits, leaf order.
    flags: Vec<u8>,
    /// Leaf order -> index in the arrays given to `new`.
    orig: Vec<u32>,
    bmin: V3,
    bmax: V3,
}

impl World {
    /// verts: flat `[n_tris * 9]` (x,y,z per vertex, 3 vertices per triangle); flags:
    /// `[n_tris]` bitmask of BLOCK_*. Degenerate or non-finite triangles are dropped.
    pub fn new(verts: &[f32], flags: &[u8]) -> World {
        assert_eq!(verts.len(), flags.len() * 9, "verts must hold 9 floats per flag");
        let mut src: Vec<[V3; 3]> = Vec::with_capacity(flags.len());
        let mut src_orig: Vec<u32> = Vec::with_capacity(flags.len());
        for (i, p) in verts.chunks_exact(9).enumerate() {
            if !p.iter().all(|x| x.is_finite()) {
                continue;
            }
            let t = [v3(p[0], p[1], p[2]), v3(p[3], p[4], p[5]), v3(p[6], p[7], p[8])];
            if (t[1] - t[0]).cross(t[2] - t[0]).len_sq() < DEGENERATE_AREA2_SQ {
                continue;
            }
            src.push(t);
            src_orig.push(i as u32);
        }
        let n = src.len();
        let lo: Vec<V3> = src.iter().map(|t| t[0].min(t[1]).min(t[2])).collect();
        let hi: Vec<V3> = src.iter().map(|t| t[0].max(t[1]).max(t[2])).collect();
        let cen: Vec<V3> = (0..n).map(|i| (lo[i] + hi[i]) * 0.5).collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        let mut nodes: Vec<Node> = Vec::with_capacity(n / 2 + 1);
        let (mut bmin, mut bmax) = (V3::ZERO, V3::ZERO);
        if n > 0 {
            nodes.push(Node { bmin: V3::ZERO, bmax: V3::ZERO, a: 0, n: 0 });
            build(&mut nodes, 0, &mut order, 0, &lo, &hi, &cen, 0);
            let pad = v3(NODE_PAD, NODE_PAD, NODE_PAD);
            bmin = nodes[0].bmin + pad;
            bmax = nodes[0].bmax - pad;
        }
        World {
            nodes,
            tris: order.iter().map(|&i| src[i as usize]).collect(),
            flags: order.iter().map(|&i| flags[src_orig[i as usize] as usize]).collect(),
            orig: order.iter().map(|&i| src_orig[i as usize]).collect(),
            bmin,
            bmax,
        }
    }

    /// Number of triangles kept (degenerate ones excluded).
    pub fn num_tris(&self) -> usize {
        self.tris.len()
    }

    /// Axis-aligned bounds (min, max) of all kept triangles; (ZERO, ZERO) when empty.
    pub fn bounds(&self) -> (V3, V3) {
        (self.bmin, self.bmax)
    }

    /// Closest hit of segment a->b against triangles whose `flags & mask != 0` (double-sided).
    /// A NaN or infinite endpoint returns a hit at `t == 0` with `tri == u32::MAX` and a
    /// ZERO normal.
    pub fn ray(&self, a: V3, b: V3, mask: u8) -> Option<RayHit> {
        if !(finite(a) && finite(b)) {
            return Some(RayHit { t: 0.0, tri: u32::MAX, normal: V3::ZERO });
        }
        if self.nodes.is_empty() {
            return None;
        }
        let d = b - a;
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut best_t = 1.0f32;
        let mut best = usize::MAX;
        let mut stack = [(0u32, 0.0f32); STACK];
        let mut sp = 0usize;
        let root = &self.nodes[0];
        let mut ni = 0u32;
        let mut nt = slab(a, inv, root.bmin, root.bmax, best_t);
        loop {
            if nt <= best_t {
                let node = &self.nodes[ni as usize];
                if node.n > 0 {
                    for i in node.a as usize..(node.a + node.n) as usize {
                        if self.flags[i] & mask == 0 {
                            continue;
                        }
                        if let Some(t) = tri_ray(&self.tris[i], a, d, best_t) {
                            best_t = t;
                            best = i;
                        }
                    }
                } else {
                    let (l, r) = (node.a, node.a + 1);
                    let (ln, rn) = (&self.nodes[l as usize], &self.nodes[r as usize]);
                    let tl = slab(a, inv, ln.bmin, ln.bmax, best_t);
                    let tr = slab(a, inv, rn.bmin, rn.bmax, best_t);
                    let (near, tn, far, tf) = if tl <= tr { (l, tl, r, tr) } else { (r, tr, l, tl) };
                    if tn < f32::INFINITY {
                        if tf < f32::INFINITY {
                            stack[sp] = (far, tf);
                            sp += 1;
                        }
                        ni = near;
                        nt = tn;
                        continue;
                    }
                }
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            (ni, nt) = stack[sp];
        }
        if best == usize::MAX {
            return None;
        }
        let t = &self.tris[best];
        let mut n = (t[1] - t[0]).cross(t[2] - t[0]).normalized();
        if n.dot(d) > 0.0 {
            n = -n;
        }
        Some(RayHit { t: best_t, tri: self.orig[best], normal: n })
    }

    /// Any-hit version of `ray` (early exit): true when a->b is blocked by a masked triangle,
    /// or when an endpoint is NaN or infinite.
    pub fn occluded(&self, a: V3, b: V3, mask: u8) -> bool {
        if !(finite(a) && finite(b)) {
            return true;
        }
        if self.nodes.is_empty() {
            return false;
        }
        let d = b - a;
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut stack = [0u32; STACK];
        let mut sp = 0usize;
        let mut ni = 0u32;
        loop {
            let node = &self.nodes[ni as usize];
            if slab(a, inv, node.bmin, node.bmax, 1.0) < f32::INFINITY {
                if node.n > 0 {
                    for i in node.a as usize..(node.a + node.n) as usize {
                        if self.flags[i] & mask != 0 && tri_ray(&self.tris[i], a, d, 1.0).is_some() {
                            return true;
                        }
                    }
                } else {
                    stack[sp] = node.a + 1;
                    sp += 1;
                    ni = node.a;
                    continue;
                }
            }
            if sp == 0 {
                return false;
            }
            sp -= 1;
            ni = stack[sp];
        }
    }

    /// Sweep the axis-aligned box `[start+mins, start+maxs]` to `end`.
    ///
    /// Quake/Source trace semantics on a triangle soup:
    /// - On a hit, `fraction` is backed off so the box stops DIST_EPSILON short of the contact
    ///   plane (measured along `normal`), clamped at 0.
    /// - A triangle the box already overlaps at `start` sets `start_solid`. It does not block
    ///   motion that leaves it or runs parallel to it; motion that deepens the penetration
    ///   returns `fraction == 0` with the minimum-penetration normal.
    /// - A zero-length sweep never hits; it only reports `start_solid`.
    /// - The blocking triangle is the one the box touches first. Other triangles of the same
    ///   surface, reached later, never shorten the move or supply the normal.
    /// - Half extents are raised to MIN_HALF_EXTENT, so `mins == maxs` traces a tiny box.
    /// - Any NaN or infinite input returns `hit` and `start_solid` with `fraction == 0`,
    ///   `end == start`, a ZERO normal and `tri == u32::MAX`.
    pub fn trace_box(&self, start: V3, end: V3, mins: V3, maxs: V3, mask: u8) -> Trace {
        if !(finite(start) && finite(end) && finite(mins) && finite(maxs)) {
            return Trace { fraction: 0.0, end: start, normal: V3::ZERO, hit: true, start_solid: true, tri: u32::MAX };
        }
        let h = half_extents(mins, maxs);
        let c = start + (mins + maxs) * 0.5;
        let d = end - start;
        let mut acc = TraceAcc::new();
        self.visit_box(c, h, d, |i| {
            if self.flags[i] & mask != 0 {
                acc.add(self.orig[i], sweep_tri(c, h, d, &self.tris[i]));
            }
            false
        });
        acc.finish(start, end)
    }

    /// True when the static box `[pos+mins, pos+maxs]` overlaps any masked triangle
    /// (touching does not count). Half extents are raised to MIN_HALF_EXTENT. Any NaN or
    /// infinite input returns true.
    pub fn box_overlaps(&self, pos: V3, mins: V3, maxs: V3, mask: u8) -> bool {
        if !(finite(pos) && finite(mins) && finite(maxs)) {
            return true;
        }
        let h = half_extents(mins, maxs);
        let c = pos + (mins + maxs) * 0.5;
        let mut found = false;
        self.visit_box(c, h, V3::ZERO, |i| {
            found = self.flags[i] & mask != 0 && sweep_tri(c, h, V3::ZERO, &self.tris[i]).kind >= SOLID_FREE;
            found
        });
        found
    }

    /// Call `f(leaf_order_index)` for every triangle in a leaf whose bounds the box (centre
    /// `c`, half extents `h`) may touch while moving by `d`. `f` returns true to stop.
    #[inline(always)]
    fn visit_box(&self, c: V3, h: V3, d: V3, mut f: impl FnMut(usize) -> bool) {
        if self.nodes.is_empty() {
            return;
        }
        let inv = v3(1.0 / d.x, 1.0 / d.y, 1.0 / d.z);
        let mut stack = [0u32; STACK];
        let mut sp = 0usize;
        let mut ni = 0u32;
        loop {
            let node = &self.nodes[ni as usize];
            // Moving box vs node == moving point vs node grown by the half extents.
            if slab(c, inv, node.bmin - h, node.bmax + h, 1.0) < f32::INFINITY {
                if node.n > 0 {
                    for i in node.a as usize..(node.a + node.n) as usize {
                        if f(i) {
                            return;
                        }
                    }
                } else {
                    stack[sp] = node.a + 1;
                    sp += 1;
                    ni = node.a;
                    continue;
                }
            }
            if sp == 0 {
                return;
            }
            sp -= 1;
            ni = stack[sp];
        }
    }
}

/// Recursive BVH build over `order` (triangle ids), which becomes leaf order. `first` is the
/// position of `order[0]` in the final triangle array.
#[allow(clippy::too_many_arguments)]
fn build(nodes: &mut Vec<Node>, ni: usize, order: &mut [u32], first: usize, lo: &[V3], hi: &[V3], cen: &[V3], depth: u32) {
    let inf = f32::INFINITY;
    let (mut bmin, mut bmax) = (v3(inf, inf, inf), v3(-inf, -inf, -inf));
    let (mut cmin, mut cmax) = (bmin, bmax);
    for &i in order.iter() {
        let i = i as usize;
        bmin = bmin.min(lo[i]);
        bmax = bmax.max(hi[i]);
        cmin = cmin.min(cen[i]);
        cmax = cmax.max(cen[i]);
    }
    let pad = v3(NODE_PAD, NODE_PAD, NODE_PAD);
    nodes[ni].bmin = bmin - pad;
    nodes[ni].bmax = bmax + pad;
    let n = order.len();
    if n <= LEAF_SIZE {
        nodes[ni].a = first as u32;
        nodes[ni].n = n as u32;
        return;
    }

    // Binned SAH over all three axes: cost = area(L) * count(L) + area(R) * count(R).
    let ext = cmax - cmin;
    let mut best = (inf, 0usize, 0usize); // (cost, axis, split bin)
    if depth < SAH_MAX_DEPTH {
        for axis in 0..3 {
            let e = ext.get(axis);
            if e <= 0.0 {
                continue;
            }
            let scale = SAH_BINS as f32 / e;
            let mut cnt = [0u32; SAH_BINS];
            let mut blo = [v3(inf, inf, inf); SAH_BINS];
            let mut bhi = [v3(-inf, -inf, -inf); SAH_BINS];
            for &i in order.iter() {
                let i = i as usize;
                let b = (((cen[i].get(axis) - cmin.get(axis)) * scale) as usize).min(SAH_BINS - 1);
                cnt[b] += 1;
                blo[b] = blo[b].min(lo[i]);
                bhi[b] = bhi[b].max(hi[i]);
            }
            // right_cost[k] = area * count of bins k..SAH_BINS
            let mut right_cost = [0.0f32; SAH_BINS];
            let (mut rl, mut rh, mut rc) = (v3(inf, inf, inf), v3(-inf, -inf, -inf), 0u32);
            for k in (1..SAH_BINS).rev() {
                rl = rl.min(blo[k]);
                rh = rh.max(bhi[k]);
                rc += cnt[k];
                right_cost[k] = if rc > 0 { half_area(rl, rh) * rc as f32 } else { inf };
            }
            let (mut ll, mut lh, mut lc) = (v3(inf, inf, inf), v3(-inf, -inf, -inf), 0u32);
            for k in 1..SAH_BINS {
                ll = ll.min(blo[k - 1]);
                lh = lh.max(bhi[k - 1]);
                lc += cnt[k - 1];
                if lc == 0 {
                    continue;
                }
                let cost = half_area(ll, lh) * lc as f32 + right_cost[k];
                if cost < best.0 {
                    best = (cost, axis, k);
                }
            }
        }
    }

    let mut mid = 0usize;
    if best.0 < inf {
        let (_, axis, k) = best;
        let scale = SAH_BINS as f32 / ext.get(axis);
        let c0 = cmin.get(axis);
        let mut j = n;
        while mid < j {
            let b = (((cen[order[mid] as usize].get(axis) - c0) * scale) as usize).min(SAH_BINS - 1);
            if b < k {
                mid += 1;
            } else {
                j -= 1;
                order.swap(mid, j);
            }
        }
    }
    if mid == 0 || mid == n {
        // Median split on the widest centroid axis (also the fallback for coincident centroids).
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        mid = n / 2;
        order.select_nth_unstable_by(mid, |&a, &b| cen[a as usize].get(axis).total_cmp(&cen[b as usize].get(axis)));
    }

    let left = nodes.len();
    nodes[ni].a = left as u32;
    nodes[ni].n = 0;
    let blank = Node { bmin: V3::ZERO, bmax: V3::ZERO, a: 0, n: 0 };
    nodes.push(blank);
    nodes.push(blank);
    let (lo_half, hi_half) = order.split_at_mut(mid);
    build(nodes, left, lo_half, first, lo, hi, cen, depth + 1);
    build(nodes, left + 1, hi_half, first + mid, lo, hi, cen, depth + 1);
}

#[inline(always)]
fn half_area(lo: V3, hi: V3) -> f32 {
    let e = hi - lo;
    e.x * e.y + e.y * e.z + e.z * e.x
}

/// Segment `o + t * d`, t in [0, tmax], vs AABB. `inv` is the component-wise 1/d (infinite
/// for zero components). Returns the entry t (>= 0), or INFINITY on a miss.
#[inline(always)]
fn slab(o: V3, inv: V3, bmin: V3, bmax: V3, tmax: f32) -> f32 {
    let (ax, bx) = ((bmin.x - o.x) * inv.x, (bmax.x - o.x) * inv.x);
    let (ay, by) = ((bmin.y - o.y) * inv.y, (bmax.y - o.y) * inv.y);
    let (az, bz) = ((bmin.z - o.z) * inv.z, (bmax.z - o.z) * inv.z);
    // f32::min/max return the non-NaN operand, so a 0 * inf on a node face resolves to the
    // other plane; node padding keeps real triangles off the faces.
    let t0 = ax.min(bx).max(ay.min(by)).max(az.min(bz)).max(0.0);
    let t1 = ax.max(bx).min(ay.max(by)).min(az.max(bz)).min(tmax);
    if t0 <= t1 {
        t0
    } else {
        f32::INFINITY
    }
}

#[inline(always)]
fn finite(v: V3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

/// Box half extents (world units), each at least MIN_HALF_EXTENT.
#[inline(always)]
fn half_extents(mins: V3, maxs: V3) -> V3 {
    ((maxs - mins) * 0.5).max(v3(MIN_HALF_EXTENT, MIN_HALF_EXTENT, MIN_HALF_EXTENT))
}

#[inline(always)]
fn sub64(a: V3, b: V3) -> [f64; 3] {
    [a.x as f64 - b.x as f64, a.y as f64 - b.y as f64, a.z as f64 - b.z as f64]
}

#[inline(always)]
fn cross64(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

#[inline(always)]
fn dot64(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Moller-Trumbore, double-sided. Returns t in [0, tmax] along `a + t * d`.
///
/// Evaluated in f64: `a - tri[0]` is thousands of units long for a long ray, and in f32 the
/// barycentrics of a triangle a few units across then carry an error of 1e-5..1e-4, enough
/// for a ray to miss both triangles sharing an edge.
#[inline(always)]
fn tri_ray(tri: &[V3; 3], a: V3, d: V3, tmax: f32) -> Option<f32> {
    let e1 = sub64(tri[1], tri[0]);
    let e2 = sub64(tri[2], tri[0]);
    let d = [d.x as f64, d.y as f64, d.z as f64];
    let p = cross64(d, e2);
    let det = dot64(e1, p);
    if det.abs() < 1e-12 {
        return None; // parallel to the triangle plane (or zero-length segment)
    }
    let inv_det = 1.0 / det;
    let s = sub64(a, tri[0]);
    let u = dot64(s, p) * inv_det;
    if !(u >= -BARY_EPS && u <= 1.0 + BARY_EPS) {
        return None;
    }
    let q = cross64(s, e1);
    let v = dot64(d, q) * inv_det;
    if !(v >= -BARY_EPS && u + v <= 1.0 + BARY_EPS) {
        return None;
    }
    let t = (dot64(e2, q) * inv_det) as f32;
    if t >= 0.0 && t <= tmax {
        Some(t)
    } else {
        None
    }
}

/// `Sweep::kind` values.
const MISS: u8 = 0;
/// Blocked at `f` (already backed off).
const HIT: u8 = 1;
/// Overlapping at the start, motion does not deepen it: reported, not blocking.
const SOLID_FREE: u8 = 2;
/// Overlapping at the start and the motion deepens it: blocks at fraction 0.
const SOLID_BLOCK: u8 = 3;

/// Box-vs-one-triangle sweep result.
#[derive(Copy, Clone)]
struct Sweep {
    kind: u8,
    /// Fraction at which the box first touches the triangle (HIT), before any back-off;
    /// 0 for SOLID_BLOCK.
    enter: f32,
    /// Backed-off fraction (HIT / SOLID_BLOCK).
    f: f32,
    /// `normal . d`, <= 0 for blocking results (world units).
    dn: f32,
    normal: V3,
}

const SWEEP_MISS: Sweep = Sweep { kind: MISS, enter: 1.0, f: 1.0, dn: 0.0, normal: V3::ZERO };

/// Running separating-axis state for one box/triangle pair, in the box-centred frame.
struct Sat {
    v: [V3; 3],
    h: V3,
    d: V3,
    /// Latest time any axis starts overlapping, earliest time any axis stops.
    enter: f32,
    exit: f32,
    /// Axis chosen as contact normal (oriented against the motion), its entry time and
    /// |axis . d|. Near-ties go to the triangle normal, then box faces, then edge axes.
    axis: V3,
    axis_t: f32,
    axis_s: f32,
    /// Overlapping on every axis so far at t = 0, with the shallowest depth and its
    /// direction (pointing the way the box must move to get out).
    solid: bool,
    depth: f32,
    push: V3,
}

impl Sat {
    /// Feed one unit axis. Returns false once the pair can never touch during the sweep.
    /// `prefer` lets this axis win near-ties against the axes fed before it.
    #[inline(always)]
    fn axis(&mut self, a: V3, prefer: bool) -> bool {
        let r = self.h.dot(a.abs());
        let (p0, p1, p2) = (a.dot(self.v[0]), a.dot(self.v[1]), a.dot(self.v[2]));
        // The box centre projects to s * t; it overlaps the triangle while lo < s*t < hi.
        let lo = p0.min(p1).min(p2) - r;
        let hi = p0.max(p1).max(p2) + r;
        let inside = lo < 0.0 && hi > 0.0;
        if !inside {
            self.solid = false;
        } else {
            let (dep, dir) = if -lo < hi { (-lo, -a) } else { (hi, a) };
            if dep < self.depth || (prefer && dep <= self.depth + 1e-6) {
                self.depth = self.depth.min(dep);
                self.push = dir;
            }
        }
        let s = a.dot(self.d);
        if s.abs() < 1e-12 {
            return inside; // no relative motion on this axis
        }
        let (t0, t1) = if s > 0.0 { (lo / s, hi / s) } else { (hi / s, lo / s) };
        if t0 > self.axis_t + 1e-6 || (prefer && t0 >= self.axis_t - 1e-6) {
            self.axis_t = self.axis_t.max(t0);
            self.axis = if s > 0.0 { -a } else { a };
            self.axis_s = s.abs();
        }
        self.enter = self.enter.max(t0);
        self.exit = self.exit.min(t1);
        self.enter < self.exit
    }
}

/// Sweep a box (centre `c`, half extents `h`) by `d` against one triangle using the
/// separating-axis theorem over 13 axes: 3 box face normals, the triangle normal, and the 9
/// cross products of box axes with triangle edges.
#[inline]
fn sweep_tri(c: V3, h: V3, d: V3, tri: &[V3; 3]) -> Sweep {
    let v = [tri[0] - c, tri[1] - c, tri[2] - c];
    let e = [v[1] - v[0], v[2] - v[1], v[0] - v[2]];
    let mut s = Sat {
        v,
        h,
        d,
        enter: f32::NEG_INFINITY,
        exit: f32::INFINITY,
        axis: V3::ZERO,
        axis_t: f32::NEG_INFINITY,
        axis_s: 0.0,
        solid: true,
        depth: f32::INFINITY,
        push: V3::ZERO,
    };
    let n = e[0].cross(e[1]);
    let nl = n.len();
    if nl < 1e-12 {
        return SWEEP_MISS; // cannot happen for triangles kept by World::new
    }
    // Box axes first: they are the cheap swept-AABB reject. The triangle normal then wins
    // near-ties, so a box landing flat on a face reports the face normal.
    if !(s.axis(v3(1.0, 0.0, 0.0), false) && s.axis(v3(0.0, 1.0, 0.0), false) && s.axis(v3(0.0, 0.0, 1.0), false) && s.axis(n * (1.0 / nl), true)) {
        return SWEEP_MISS;
    }
    for ed in e {
        // X x e, Y x e, Z x e. Components are exact copies of e's, so these are only
        // unreliable when e is (near) parallel to the box axis: skip those.
        let el = ed.len_sq();
        for a in [v3(0.0, -ed.z, ed.y), v3(ed.z, 0.0, -ed.x), v3(-ed.y, ed.x, 0.0)] {
            let l2 = a.len_sq();
            if l2 <= 1e-10 * el {
                continue;
            }
            if !s.axis(a * (1.0 / l2.sqrt()), false) {
                return SWEEP_MISS;
            }
        }
    }
    if s.solid {
        let dn = d.dot(s.push);
        if dn < -DEEPEN_TOL * d.len() {
            return Sweep { kind: SOLID_BLOCK, enter: 0.0, f: 0.0, dn, normal: s.push };
        }
        return Sweep { kind: SOLID_FREE, enter: 1.0, f: 1.0, dn: 0.0, normal: V3::ZERO };
    }
    // Not overlapping at t = 0, so a real contact has enter >= 0; enter < 0 means the pair
    // is touching and separating.
    if !(s.enter >= 0.0 && s.enter <= 1.0) {
        return SWEEP_MISS;
    }
    let f = (s.enter - DIST_EPSILON / s.axis_s).max(0.0);
    Sweep { kind: HIT, enter: s.enter, f, dn: -s.axis_s, normal: s.axis }
}

/// Folds per-triangle sweep results into a `Trace`. The triangle touched first (lowest raw
/// contact time) wins and supplies its own backed-off fraction; exact ties go to the surface
/// the motion runs into most directly, then to the lower triangle index, so the result does
/// not depend on visiting order.
///
/// The winner must not be the lowest backed-off fraction: the back-off is
/// DIST_EPSILON / |normal . d|, which is large for a triangle met at a glancing angle. On a
/// flat multi-triangle wall, a neighbouring triangle that the box only reaches edge-on after
/// it has crossed the wall plane would then beat the triangle really in front of the box.
struct TraceAcc {
    enter: f32,
    f: f32,
    dn: f32,
    normal: V3,
    tri: u32,
    hit: bool,
    start_solid: bool,
}

impl TraceAcc {
    fn new() -> TraceAcc {
        TraceAcc { enter: 1.0, f: 1.0, dn: 0.0, normal: V3::ZERO, tri: u32::MAX, hit: false, start_solid: false }
    }

    #[inline(always)]
    fn add(&mut self, tri: u32, r: Sweep) {
        if r.kind == MISS {
            return;
        }
        if r.kind >= SOLID_FREE {
            self.start_solid = true;
            if r.kind == SOLID_FREE {
                return;
            }
        }
        let first = r.enter < self.enter
            || (r.enter == self.enter && (r.dn < self.dn || (r.dn == self.dn && tri < self.tri)));
        if !self.hit || first {
            self.hit = true;
            self.enter = r.enter;
            self.f = r.f;
            self.dn = r.dn;
            self.normal = r.normal;
            self.tri = tri;
        }
    }

    fn finish(&self, start: V3, end: V3) -> Trace {
        if !self.hit {
            return Trace { fraction: 1.0, end, normal: V3::ZERO, hit: false, start_solid: self.start_solid, tri: u32::MAX };
        }
        Trace {
            fraction: self.f,
            end: start + (end - start) * self.f,
            normal: self.normal,
            hit: true,
            start_solid: self.start_solid,
            tri: self.tri,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const ALL: u8 = BLOCK_PLAYER | BLOCK_BULLET | BLOCK_VISION;

    struct Lcg(u64);
    impl Lcg {
        /// Uniform in [0, 1).
        fn f(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }
        fn range(&mut self, lo: f32, hi: f32) -> f32 {
            lo + (hi - lo) * self.f()
        }
        fn v(&mut self, lo: f32, hi: f32) -> V3 {
            v3(self.range(lo, hi), self.range(lo, hi), self.range(lo, hi))
        }
        fn below(&mut self, n: usize) -> usize {
            ((self.f() * n as f32) as usize).min(n - 1)
        }
    }

    const SOUP_SIZE: f32 = 2000.0;

    /// Random triangles (edge length up to ~80 units) in a SOUP_SIZE cube, with mixed flags.
    fn soup(rng: &mut Lcg, n: usize) -> (Vec<f32>, Vec<u8>) {
        let mut verts = Vec::with_capacity(n * 9);
        let mut flags = Vec::with_capacity(n);
        for i in 0..n {
            let p = rng.v(0.0, SOUP_SIZE);
            for _ in 0..3 {
                let q = p + rng.v(-80.0, 80.0);
                verts.extend_from_slice(&q.to_array());
            }
            flags.push(if i % 5 == 0 { BLOCK_VISION } else { ALL });
        }
        (verts, flags)
    }

    impl World {
        fn ray_brute(&self, a: V3, b: V3, mask: u8) -> Option<(f32, u32)> {
            let mut best: Option<(f32, u32)> = None;
            for i in 0..self.tris.len() {
                if self.flags[i] & mask == 0 {
                    continue;
                }
                if let Some(t) = tri_ray(&self.tris[i], a, b - a, 1.0) {
                    if best.map_or(true, |(bt, _)| t < bt) {
                        best = Some((t, self.orig[i]));
                    }
                }
            }
            best
        }

        fn trace_box_brute(&self, start: V3, end: V3, mins: V3, maxs: V3, mask: u8) -> Trace {
            let h = (maxs - mins) * 0.5;
            let c = start + (mins + maxs) * 0.5;
            let mut acc = TraceAcc::new();
            for i in 0..self.tris.len() {
                if self.flags[i] & mask != 0 {
                    acc.add(self.orig[i], sweep_tri(c, h, end - start, &self.tris[i]));
                }
            }
            acc.finish(start, end)
        }
    }

    /// Independent oracle: static AABB-triangle overlap (Akenine-Moller SAT) in f64 with
    /// unnormalised axes. Touching does not count.
    fn oracle_overlap(bmin: V3, bmax: V3, tri: &[f32]) -> bool {
        let c = [
            (bmin.x as f64 + bmax.x as f64) * 0.5,
            (bmin.y as f64 + bmax.y as f64) * 0.5,
            (bmin.z as f64 + bmax.z as f64) * 0.5,
        ];
        let h = [
            (bmax.x as f64 - bmin.x as f64) * 0.5,
            (bmax.y as f64 - bmin.y as f64) * 0.5,
            (bmax.z as f64 - bmin.z as f64) * 0.5,
        ];
        let mut v = [[0.0f64; 3]; 3];
        for i in 0..3 {
            for k in 0..3 {
                v[i][k] = tri[i * 3 + k] as f64 - c[k];
            }
        }
        let cross = |a: [f64; 3], b: [f64; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
        let separated = |ax: [f64; 3]| {
            let p = [dot(ax, v[0]), dot(ax, v[1]), dot(ax, v[2])];
            let r = h[0] * ax[0].abs() + h[1] * ax[1].abs() + h[2] * ax[2].abs();
            let lo = p[0].min(p[1]).min(p[2]);
            let hi = p[0].max(p[1]).max(p[2]);
            lo >= r || hi <= -r
        };
        let edges = [sub(v[1], v[0]), sub(v[2], v[1]), sub(v[0], v[2])];
        let unit = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        for u in unit {
            if separated(u) {
                return false;
            }
        }
        if separated(cross(edges[0], edges[1])) {
            return false;
        }
        for e in edges {
            for u in unit {
                let ax = cross(u, e);
                if dot(ax, ax) > 1e-18 && separated(ax) {
                    return false;
                }
            }
        }
        true
    }

    fn oracle_any(verts: &[f32], flags: &[u8], mask: u8, bmin: V3, bmax: V3) -> Option<usize> {
        (0..flags.len()).find(|&i| flags[i] & mask != 0 && oracle_overlap(bmin, bmax, &verts[i * 9..i * 9 + 9]))
    }

    fn quad(verts: &mut Vec<f32>, a: V3, b: V3, c: V3, d: V3) {
        for p in [a, b, c, a, c, d] {
            verts.extend_from_slice(&p.to_array());
        }
    }

    fn world_of(verts: &[f32]) -> World {
        World::new(verts, &vec![ALL; verts.len() / 9])
    }

    fn near(a: V3, b: V3, tol: f32) -> bool {
        (a - b).len() < tol
    }

    const HULL_MIN: V3 = v3(-16.0, -16.0, 0.0);
    const HULL_MAX: V3 = v3(16.0, 16.0, 72.0);

    #[test]
    fn world_is_send_sync() {
        fn check<T: Send + Sync>() {}
        check::<World>();
    }

    #[test]
    fn build_drops_degenerates_and_keeps_bounds() {
        let mut verts = Vec::new();
        quad(&mut verts, v3(-5.0, -6.0, 1.0), v3(7.0, -6.0, 1.0), v3(7.0, 8.0, 2.0), v3(-5.0, 8.0, 2.0));
        verts.extend_from_slice(&[1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0, 3.0, 3.0]); // collinear
        verts.extend_from_slice(&[4.0; 9]); // point
        let w = world_of(&verts);
        assert_eq!(w.num_tris(), 2);
        let (lo, hi) = w.bounds();
        assert!(near(lo, v3(-5.0, -6.0, 1.0), 1e-4) && near(hi, v3(7.0, 8.0, 2.0), 1e-4), "{lo:?} {hi:?}");
        let empty = World::new(&[], &[]);
        assert_eq!(empty.num_tris(), 0);
        assert!(empty.ray(V3::ZERO, v3(1.0, 0.0, 0.0), ALL).is_none());
        assert!(!empty.box_overlaps(V3::ZERO, HULL_MIN, HULL_MAX, ALL));
        assert!(!empty.trace_box(V3::ZERO, v3(9.0, 0.0, 0.0), HULL_MIN, HULL_MAX, ALL).hit);
    }

    #[test]
    fn ray_matches_brute_force_and_occluded() {
        let mut rng = Lcg(1);
        let (verts, flags) = soup(&mut rng, 3000);
        let w = World::new(&verts, &flags);
        assert_eq!(w.num_tris(), 3000);
        let (mut hits, mut misses, mut mask_differs) = (0, 0, 0);
        for i in 0..6000 {
            let a = rng.v(0.0, SOUP_SIZE);
            let dir = rng.v(-1.0, 1.0).normalized();
            let b = a + dir * rng.range(50.0, 1500.0);
            let mask = if i % 2 == 0 { BLOCK_BULLET } else { BLOCK_VISION };
            let fast = w.ray(a, b, mask);
            let slow = w.ray_brute(a, b, mask);
            assert_eq!(fast.is_some(), slow.is_some(), "ray {i}");
            assert_eq!(w.occluded(a, b, mask), fast.is_some(), "occluded {i}");
            match (fast, slow) {
                (Some(h), Some((t, tri))) => {
                    hits += 1;
                    assert!((h.t - t).abs() <= 1e-4, "ray {i}: {} vs {t}", h.t);
                    assert_eq!(h.tri, tri);
                    assert!((h.normal.len() - 1.0).abs() < 1e-4 && h.normal.dot(b - a) <= 0.0);
                    assert!(flags[h.tri as usize] & mask != 0);
                    // The hit point lies on the reported triangle's plane.
                    let p = a + (b - a) * h.t;
                    let v0 = v3(verts[tri as usize * 9], verts[tri as usize * 9 + 1], verts[tri as usize * 9 + 2]);
                    assert!((p - v0).dot(h.normal).abs() < 0.05);
                }
                _ => misses += 1,
            }
            if w.occluded(a, b, BLOCK_VISION) != w.occluded(a, b, BLOCK_BULLET) {
                mask_differs += 1;
            }
        }
        assert!(hits > 300 && misses > 300, "hits {hits} misses {misses}");
        assert!(mask_differs > 0, "mask never mattered");
    }

    fn random_sweep(rng: &mut Lcg, i: usize) -> (V3, V3, V3, V3) {
        let mins = v3(-rng.range(2.0, 40.0), -rng.range(2.0, 40.0), -rng.range(0.0, 40.0));
        let maxs = v3(rng.range(2.0, 40.0), rng.range(2.0, 40.0), rng.range(2.0, 72.0));
        let start = rng.v(0.0, SOUP_SIZE);
        let len = rng.range(0.5, 400.0);
        let d = match i % 10 {
            0 => v3(len, 0.0, 0.0),
            1 => v3(0.0, 0.0, -len),
            2 => v3(len, -len, 0.0),
            3 => V3::ZERO,
            _ => rng.v(-1.0, 1.0).normalized() * len,
        };
        (start, start + d, mins, maxs)
    }

    #[test]
    fn trace_box_matches_brute_force() {
        let mut rng = Lcg(2);
        let (verts, flags) = soup(&mut rng, 2500);
        let w = World::new(&verts, &flags);
        let (mut hits, mut clear, mut solid) = (0, 0, 0);
        for i in 0..6000 {
            let (start, end, mins, maxs) = random_sweep(&mut rng, i);
            let fast = w.trace_box(start, end, mins, maxs, BLOCK_PLAYER);
            let slow = w.trace_box_brute(start, end, mins, maxs, BLOCK_PLAYER);
            assert_eq!(fast.fraction, slow.fraction, "sweep {i}");
            assert_eq!((fast.hit, fast.start_solid), (slow.hit, slow.start_solid), "sweep {i}");
            assert_eq!(fast.end, slow.end);
            assert_eq!(w.box_overlaps(start, mins, maxs, BLOCK_PLAYER), fast.start_solid, "sweep {i}");
            assert!(fast.fraction >= 0.0 && fast.fraction <= 1.0);
            if fast.hit {
                hits += 1;
                assert!((fast.normal.len() - 1.0).abs() < 1e-4, "normal {:?}", fast.normal);
                assert!(fast.normal.dot(end - start) < 0.0);
                assert!(flags[fast.tri as usize] & BLOCK_PLAYER != 0);
            } else {
                clear += 1;
                assert_eq!(fast.fraction, 1.0);
                assert_eq!(fast.end, end);
                assert_eq!(fast.normal, V3::ZERO);
                assert_eq!(fast.tri, u32::MAX);
            }
            solid += fast.start_solid as usize;
        }
        assert!(hits > 500 && clear > 500 && solid > 50, "hits {hits} clear {clear} solid {solid}");
    }

    #[test]
    fn sweep_is_sound_against_static_oracle() {
        let mut rng = Lcg(3);
        let (verts, flags) = soup(&mut rng, 2000);
        let w = World::new(&verts, &flags);
        let mask = BLOCK_PLAYER;
        let (mut cases, mut hits, mut clear, mut probed, mut solid_cases) = (0, 0, 0, 0, 0);
        let mut i = 0;
        while cases < 5000 {
            i += 1;
            let (start, end, mins, maxs) = random_sweep(&mut rng, i);
            let tr = w.trace_box(start, end, mins, maxs, mask);
            let solid = oracle_any(&verts, &flags, mask, start + mins, start + maxs).is_some();
            assert_eq!(tr.start_solid, solid, "start_solid disagrees with oracle, sweep {i}");
            if solid {
                solid_cases += 1;
                continue;
            }
            cases += 1;
            let d = end - start;
            // No tunnelling: the box is clear of every triangle all the way to trace.end.
            for k in 0..=8 {
                let p = if k == 8 { tr.end } else { start + d * (tr.fraction * k as f32 / 8.0) };
                let o = oracle_any(&verts, &flags, mask, p + mins, p + maxs);
                assert!(o.is_none(), "sweep {i}: box overlaps tri {o:?} at step {k}/8 of fraction {}", tr.fraction);
            }
            if !tr.hit {
                clear += 1;
                continue;
            }
            hits += 1;
            // Tightness: just past the contact the box is inside the reported triangle.
            let len = d.len();
            let dir = d * (1.0 / len);
            let cos = -tr.normal.dot(dir);
            assert!(cos > 0.0);
            if cos < 0.05 {
                continue; // grazing: the contact point along the motion is ill-conditioned
            }
            let t = &verts[tr.tri as usize * 9..tr.tri as usize * 9 + 9];
            let contact = DIST_EPSILON / cos; // distance from trace.end, exact when fraction > 0
            if tr.fraction > 0.0 {
                assert!((tr.fraction * len + contact) <= len * (1.0 + 1e-4) + 1e-3, "contact beyond the sweep");
            }
            let mut found = false;
            for k in 0..12 {
                let adv = if tr.fraction > 0.0 { contact + 0.01 + 0.02 * k as f32 } else { (contact + 0.25) * (k + 1) as f32 / 12.0 };
                let p = tr.end + dir * adv;
                if oracle_overlap(p + mins, p + maxs, t) {
                    found = true;
                    break;
                }
            }
            assert!(found, "sweep {i}: reported triangle {} is not just ahead of trace.end", tr.tri);
            probed += 1;
        }
        assert!(hits > 500 && clear > 500 && probed > 400 && solid_cases > 50, "hits {hits} clear {clear} probed {probed} solid {solid_cases}");
    }

    fn floor_two_tris() -> World {
        let mut verts = Vec::new();
        quad(&mut verts, v3(-100.0, -100.0, 0.0), v3(100.0, -100.0, 0.0), v3(100.0, 100.0, 0.0), v3(-100.0, 100.0, 0.0));
        world_of(&verts)
    }

    #[test]
    fn drop_onto_floor() {
        let w = floor_two_tris();
        for (x, y) in [(10.0, 5.0), (0.0, 0.0), (-40.0, 40.0), (99.0, -99.0)] {
            let tr = w.trace_box(v3(x, y, 50.0), v3(x, y, -50.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(tr.hit && !tr.start_solid);
            assert!((tr.end.z - DIST_EPSILON).abs() < 1e-4, "end.z {}", tr.end.z);
            assert!(near(tr.normal, v3(0.0, 0.0, 1.0), 1e-5), "{:?}", tr.normal);
            assert!((tr.fraction - (50.0 - DIST_EPSILON) / 100.0).abs() < 1e-5);
            // Resting there, another drop goes nowhere and a zero-length trace is clear.
            let again = w.trace_box(tr.end, tr.end - v3(0.0, 0.0, 2.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(again.hit && !again.start_solid && again.fraction < 1e-4);
            assert!(near(again.normal, v3(0.0, 0.0, 1.0), 1e-5));
            let still = w.trace_box(tr.end, tr.end, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(!still.hit && !still.start_solid && still.fraction == 1.0);
        }
    }

    #[test]
    fn slide_into_wall() {
        let mut verts = Vec::new();
        quad(&mut verts, v3(50.0, -100.0, -100.0), v3(50.0, 100.0, -100.0), v3(50.0, 100.0, 100.0), v3(50.0, -100.0, 100.0));
        let w = world_of(&verts);
        let tr = w.trace_box(v3(0.0, 0.0, 10.0), v3(100.0, 0.0, 10.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(tr.hit);
        assert!((tr.end.x - (34.0 - DIST_EPSILON)).abs() < 1e-4, "end.x {}", tr.end.x);
        assert!(near(tr.normal, v3(-1.0, 0.0, 0.0), 1e-5));
        // Glancing approach: still ends DIST_EPSILON from the wall plane, same normal.
        let tr = w.trace_box(v3(0.0, -60.0, 10.0), v3(40.0, 60.0, 10.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(tr.hit && (tr.end.x - (34.0 - DIST_EPSILON)).abs() < 1e-3, "end.x {}", tr.end.x);
        assert!(near(tr.normal, v3(-1.0, 0.0, 0.0), 1e-5));
        // Then sliding along the wall is unobstructed, and so is leaving it.
        let along = w.trace_box(tr.end, tr.end + v3(0.0, 30.0, 0.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(!along.hit && along.fraction == 1.0);
        let away = w.trace_box(tr.end, tr.end + v3(-30.0, 3.0, 0.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(!away.hit);
        // Approaching from the other side gives the opposite normal (double-sided).
        let back = w.trace_box(v3(100.0, 0.0, 10.0), v3(0.0, 0.0, 10.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(back.hit && near(back.normal, v3(1.0, 0.0, 0.0), 1e-5));
        assert!((back.end.x - (66.0 + DIST_EPSILON)).abs() < 1e-4);
    }

    #[test]
    fn glide_over_floor_without_snagging() {
        // Two triangles: straight across the shared diagonal.
        let w = floor_two_tris();
        let z = DIST_EPSILON;
        for (a, b) in [
            (v3(-80.0, -60.0, z), v3(80.0, 70.0, z)),
            (v3(-80.0, 80.0, z), v3(80.0, -80.0, z)),
            (v3(-80.0, -80.0, z), v3(80.0, 80.0, z)),
            (v3(0.0, -80.0, z), v3(0.0, 80.0, z)),
        ] {
            let tr = w.trace_box(a, b, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(!tr.hit && !tr.start_solid && tr.fraction == 1.0 && tr.end == b, "{a:?}->{b:?}: {tr:?}");
        }

        // 10x10 grid of 32-unit quads (200 triangles), offset so seams are at awkward coordinates.
        let mut verts = Vec::new();
        let org = v3(1234.5, -987.25, 64.0);
        for i in 0..10 {
            for j in 0..10 {
                let p = org + v3(i as f32 * 32.0, j as f32 * 32.0, 0.0);
                quad(&mut verts, p, p + v3(32.0, 0.0, 0.0), p + v3(32.0, 32.0, 0.0), p + v3(0.0, 32.0, 0.0));
            }
        }
        let w = world_of(&verts);
        assert_eq!(w.num_tris(), 200);
        let mut rng = Lcg(5);
        let mut blocked_down = 0;
        for _ in 0..3000 {
            let a = org + v3(rng.range(20.0, 300.0), rng.range(20.0, 300.0), z);
            let b = org + v3(rng.range(20.0, 300.0), rng.range(20.0, 300.0), z);
            let tr = w.trace_box(a, b, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(!tr.hit && !tr.start_solid && tr.fraction == 1.0, "{a:?}->{b:?}: {tr:?}");
            // The same move pressed slightly into the floor is stopped by the floor plane
            // itself (normal straight up), never by an internal edge.
            let down = w.trace_box(a, b - v3(0.0, 0.0, 0.5), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(down.hit && !down.start_solid && near(down.normal, v3(0.0, 0.0, 1.0), 1e-5), "{down:?}");
            blocked_down += 1;
            // Land from above, then walk from the landing spot.
            let land = w.trace_box(a + v3(0.0, 0.0, 20.0), a - v3(0.0, 0.0, 20.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(land.hit && (land.end.z - (org.z + z)).abs() < 1e-3);
            let walk = w.trace_box(land.end, v3(b.x, b.y, land.end.z), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(!walk.hit && walk.fraction == 1.0, "{walk:?}");
        }
        assert_eq!(blocked_down, 3000);
    }

    #[test]
    fn ramp_returns_ramp_normal() {
        // Plane z = x (45 degrees, rising toward +x).
        let mut verts = Vec::new();
        quad(&mut verts, v3(-200.0, -200.0, -200.0), v3(200.0, -200.0, 200.0), v3(200.0, 200.0, 200.0), v3(-200.0, 200.0, -200.0));
        let w = world_of(&verts);
        let n = v3(-1.0, 0.0, 1.0).normalized();
        // Straight down: the box's +x bottom edge touches first, at origin z = 16.
        let tr = w.trace_box(v3(0.0, 0.0, 100.0), v3(0.0, 0.0, -100.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(tr.hit && near(tr.normal, n, 1e-4), "{tr:?}");
        assert!((tr.end.z - (16.0 + DIST_EPSILON * 2f32.sqrt())).abs() < 1e-3, "end.z {}", tr.end.z);
        // Horizontally into the ramp: contact at origin x = -16.
        let tr = w.trace_box(v3(-100.0, 0.0, 0.0), v3(100.0, 0.0, 0.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(tr.hit && near(tr.normal, n, 1e-4), "{tr:?}");
        assert!((tr.end.x - (-16.0 - DIST_EPSILON * 2f32.sqrt())).abs() < 1e-3, "end.x {}", tr.end.x);
        // The gap along the normal is DIST_EPSILON, and moving up the slope is free.
        let corner = tr.end + v3(16.0, 0.0, 0.0);
        assert!(((corner.z - corner.x) / 2f32.sqrt() - DIST_EPSILON).abs() < 1e-3);
        let up = w.trace_box(tr.end, tr.end + v3(50.0, 10.0, 50.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(!up.hit && up.fraction == 1.0, "{up:?}");
    }

    #[test]
    fn ledge_edge() {
        // Floor sheet covering x in [-100, 0] at z = 0; the ledge edge is the line x = 0.
        let mut verts = Vec::new();
        quad(&mut verts, v3(-100.0, -100.0, 0.0), v3(0.0, -100.0, 0.0), v3(0.0, 100.0, 0.0), v3(-100.0, 100.0, 0.0));
        let w = world_of(&verts);
        let z = DIST_EPSILON;
        // Walking off the edge is unobstructed.
        let off = w.trace_box(v3(-50.0, 0.0, z), v3(50.0, 0.0, z), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(!off.hit && off.fraction == 1.0);
        // Hanging 6 units over the floor still lands on it.
        let land = w.trace_box(v3(10.0, 0.0, 50.0), v3(10.0, 0.0, -50.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(land.hit && (land.end.z - z).abs() < 1e-4 && near(land.normal, v3(0.0, 0.0, 1.0), 1e-5));
        // Fully past the edge (even by a hair) falls through.
        for x in [16.01, 17.0, 60.0] {
            let fall = w.trace_box(v3(x, 0.0, 50.0), v3(x, 0.0, -50.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(!fall.hit && fall.fraction == 1.0, "x {x}: {fall:?}");
        }
        // Running into the sheet's edge from the side stops with a horizontal normal.
        let side = w.trace_box(v3(50.0, 0.0, -36.0), v3(-50.0, 0.0, -36.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(side.hit && near(side.normal, v3(1.0, 0.0, 0.0), 1e-5), "{side:?}");
        assert!((side.end.x - (16.0 + DIST_EPSILON)).abs() < 1e-4);
        // Falling diagonally past the lip: the lower +x... -x bottom edge catches the ledge.
        let lip = w.trace_box(v3(30.0, 0.0, 20.0), v3(-10.0, 0.0, -20.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(lip.hit && (lip.normal.len() - 1.0).abs() < 1e-5 && lip.fraction > 0.0 && lip.fraction < 1.0, "{lip:?}");
        assert!(!w.box_overlaps(lip.end, HULL_MIN, HULL_MAX, BLOCK_PLAYER));
    }

    #[test]
    fn start_solid_semantics() {
        let w = floor_two_tris();
        let p = v3(3.0, 4.0, -1.0); // hull bottom 1 unit below the floor
        assert!(w.box_overlaps(p, HULL_MIN, HULL_MAX, BLOCK_PLAYER));
        assert!(!w.box_overlaps(v3(3.0, 4.0, DIST_EPSILON), HULL_MIN, HULL_MAX, BLOCK_PLAYER));
        assert!(!w.box_overlaps(v3(3.0, 4.0, 0.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER), "touching is not overlapping");
        let still = w.trace_box(p, p, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(still.start_solid && !still.hit && still.fraction == 1.0);
        let up = w.trace_box(p, p + v3(5.0, 0.0, 10.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(up.start_solid && !up.hit && up.fraction == 1.0, "moving out must not be blocked: {up:?}");
        let level = w.trace_box(p, p + v3(5.0, 5.0, 0.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(level.start_solid && !level.hit && level.fraction == 1.0);
        let down = w.trace_box(p, p + v3(5.0, 0.0, -10.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER);
        assert!(down.start_solid && down.hit && down.fraction == 0.0 && down.end == p);
        assert!(near(down.normal, v3(0.0, 0.0, 1.0), 1e-5), "{:?}", down.normal);
        // Mask excludes the floor entirely.
        let w2 = World::new(&w.tris.iter().flatten().flat_map(|v| v.to_array()).collect::<Vec<f32>>(), &[BLOCK_VISION, BLOCK_VISION]);
        assert!(!w2.box_overlaps(p, HULL_MIN, HULL_MAX, BLOCK_PLAYER));
        assert!(w2.box_overlaps(p, HULL_MIN, HULL_MAX, BLOCK_VISION));
        assert!(!w2.trace_box(p + v3(0.0, 0.0, 50.0), p - v3(0.0, 0.0, 50.0), HULL_MIN, HULL_MAX, BLOCK_PLAYER | BLOCK_BULLET).hit);
    }

    #[test]
    fn degenerate_inputs_stay_finite() {
        // Edges parallel to box axes, slivers, and motion along edges: no NaNs, unit normals.
        let mut verts = Vec::new();
        quad(&mut verts, v3(0.0, 0.0, 0.0), v3(64.0, 0.0, 0.0), v3(64.0, 1e-3, 64.0), v3(0.0, 1e-3, 64.0));
        quad(&mut verts, v3(0.0, 40.0, 0.0), v3(64.0, 40.0, 1e-4), v3(64.0, 80.0, 0.0), v3(0.0, 80.0, 1e-4));
        let w = world_of(&verts);
        assert_eq!(w.num_tris(), 4);
        let mut rng = Lcg(9);
        let mut hits = 0;
        for i in 0..4000 {
            let start = v3(rng.range(-40.0, 100.0), rng.range(-40.0, 120.0), rng.range(-80.0, 80.0));
            let d = match i % 4 {
                0 => v3(rng.range(-60.0, 60.0), 0.0, 0.0),
                1 => v3(0.0, rng.range(-60.0, 60.0), 0.0),
                2 => v3(0.0, 0.0, rng.range(-60.0, 60.0)),
                _ => rng.v(-60.0, 60.0),
            };
            let tr = w.trace_box(start, start + d, HULL_MIN, HULL_MAX, ALL);
            assert!(tr.fraction.is_finite() && tr.fraction >= 0.0 && tr.fraction <= 1.0);
            assert!(tr.end.x.is_finite() && tr.end.y.is_finite() && tr.end.z.is_finite());
            if tr.hit {
                hits += 1;
                assert!((tr.normal.len() - 1.0).abs() < 1e-4, "{:?}", tr.normal);
            }
        }
        assert!(hits > 200, "hits {hits}");
    }

    /// Flat wall in the plane x == 0 (bit-exact), tessellated into `2n x 2n` quads of side
    /// `cell` whose edges are rotated by `ang` radians inside the plane. Shared vertices are
    /// bit-identical.
    fn tess_wall(cell: f32, n: i32, ang: f32) -> Vec<f32> {
        let (s, c) = ang.sin_cos();
        let p = |i: i32, j: i32| {
            let (a, b) = (i as f32 * cell, j as f32 * cell);
            v3(0.0, c * a - s * b, s * a + c * b)
        };
        let mut verts = Vec::new();
        for i in -n..n {
            for j in -n..n {
                quad(&mut verts, p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
            }
        }
        assert!(verts.chunks_exact(3).all(|v| v[0] == 0.0));
        verts
    }

    /// Regression: the winner used to be the lowest backed-off fraction, so a neighbouring
    /// triangle of the same wall, reached edge-on after the box had crossed the wall plane,
    /// could win with a sideways or vertical normal and stop the box early.
    #[test]
    fn approach_hit_on_tessellated_wall_reports_wall_normal() {
        let w = world_of(&tess_wall(8.0, 40, 0.5));
        assert_eq!(w.num_tris(), 80 * 80 * 2);
        let mut rng = Lcg(21);
        let (mut cases, mut travelled) = (0, 0);
        for _ in 0..200_000 {
            let start = v3(16.0 + rng.range(0.05, 3.0), rng.range(-150.0, 150.0), rng.range(-150.0, 150.0));
            let d = v3(-rng.range(3.0, 4.0), rng.range(-2.0, 2.0), rng.range(-2.0, 2.0));
            let tr = w.trace_box(start, start + d, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(tr.hit && !tr.start_solid, "{start:?} {d:?}: {tr:?}");
            assert!(near(tr.normal, v3(1.0, 0.0, 0.0), 1e-5), "{start:?} {d:?}: {tr:?}");
            let want = start.x.min(16.0 + DIST_EPSILON);
            assert!((tr.end.x - want).abs() < 1e-3, "{start:?} {d:?}: end.x {} want {want}", tr.end.x);
            cases += 1;
            travelled += (tr.fraction > 0.0) as usize;
        }
        assert!(cases == 200_000 && travelled > 150_000, "cases {cases} travelled {travelled}");

        // Long sweeps onto big cells end DIST_EPSILON from the plane, not units short of it.
        let w = world_of(&tess_wall(512.0, 20, 0.5));
        let mut long = 0;
        for _ in 0..50_000 {
            let gap = rng.range(100.0, 6000.0);
            let start = v3(16.0 + gap, rng.range(-2000.0, 2000.0), rng.range(-2000.0, 2000.0));
            let d = v3(-gap - rng.range(1.0, 3000.0), rng.range(-5000.0, 5000.0), rng.range(-5000.0, 5000.0));
            let tr = w.trace_box(start, start + d, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(tr.hit && near(tr.normal, v3(1.0, 0.0, 0.0), 1e-5), "{start:?} {d:?}: {tr:?}");
            assert!((tr.end.x - (16.0 + DIST_EPSILON)).abs() < 0.02, "{start:?} {d:?}: end.x {}", tr.end.x);
            long += 1;
        }
        assert_eq!(long, 50_000);
    }

    /// Regression: a box with a zero half extent (point or flat hull) used to pass through
    /// every triangle, because its overlap interval on that axis was empty.
    #[test]
    fn point_and_flat_boxes_do_not_tunnel() {
        let w = floor_two_tris();
        let flat_min = v3(-16.0, -16.0, 0.0);
        let flat_max = v3(16.0, 16.0, 0.0);
        let mut hits = 0;
        for (a, b, mins, maxs) in [
            (v3(3.0, 4.0, 50.0), v3(3.0, 4.0, -50.0), V3::ZERO, V3::ZERO),
            (v3(3.0, 4.0, 50.0), v3(30.0, -20.0, -50.0), V3::ZERO, V3::ZERO),
            (v3(3.0, 4.0, -50.0), v3(3.0, 4.0, 50.0), V3::ZERO, V3::ZERO),
            (v3(3.0, 4.0, 50.0), v3(3.0, 4.0, -50.0), flat_min, flat_max),
            (v3(3.0, 4.0, 50.0), v3(40.0, 30.0, -50.0), flat_min, flat_max),
            // Inverted extents are treated as a point-sized box, not as "never hits".
            (v3(3.0, 4.0, 50.0), v3(3.0, 4.0, -50.0), v3(1.0, 1.0, 1.0), v3(-1.0, -1.0, -1.0)),
        ] {
            let tr = w.trace_box(a, b, mins, maxs, BLOCK_PLAYER);
            assert!(tr.hit && !tr.start_solid, "{a:?}->{b:?}: {tr:?}");
            assert!(near(tr.normal, v3(0.0, 0.0, (a.z - b.z).signum()), 1e-5), "{tr:?}");
            assert!(tr.end.z.abs() < 0.05 && tr.end.z * a.z > 0.0, "end.z {}", tr.end.z);
            hits += 1;
        }
        assert_eq!(hits, 6);
        assert!(w.box_overlaps(v3(3.0, 4.0, 0.0), V3::ZERO, V3::ZERO, BLOCK_PLAYER));
        assert!(!w.box_overlaps(v3(3.0, 4.0, 1.0), V3::ZERO, V3::ZERO, BLOCK_PLAYER));
        // A point trace that misses the sheet still misses.
        assert!(!w.trace_box(v3(300.0, 4.0, 50.0), v3(300.0, 4.0, -50.0), V3::ZERO, V3::ZERO, BLOCK_PLAYER).hit);
    }

    /// Regression: f32 Moller-Trumbore lost long rays through the shared edges of small
    /// triangles at map-scale coordinates (about 2% of edge-aimed rays on 4-unit triangles).
    #[test]
    fn long_rays_do_not_leak_through_shared_edges() {
        let org = v3(3000.0, -2500.0, 500.0);
        let (eu, ev) = (v3(4.0, 1.2, 0.8), v3(-1.2, 4.0, 0.4));
        let p = |i: i32, j: i32| org + eu * i as f32 + ev * j as f32;
        let mut verts = Vec::new();
        for i in 0..100 {
            for j in 0..100 {
                quad(&mut verts, p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
            }
        }
        let w = world_of(&verts);
        assert_eq!(w.num_tris(), 20_000);
        let nrm = eu.cross(ev).normalized();
        let mut rng = Lcg(31);
        let (mut cases, mut leaks, mut short) = (0, 0, 0);
        for k in 0..200_000 {
            // A point on a shared edge (quad side or diagonal) well inside the sheet.
            let (i, j) = (30 + rng.below(40) as i32, 30 + rng.below(40) as i32);
            let q = match k % 3 {
                0 => p(i + 1, j),
                1 => p(i, j + 1),
                _ => p(i + 1, j + 1),
            };
            let on_edge = p(i, j) + (q - p(i, j)) * rng.f();
            let mut dir = rng.v(-1.0, 1.0).normalized();
            if dir.dot(nrm).abs() < 0.3 {
                dir = (dir + nrm * dir.dot(nrm).signum()).normalized();
            }
            let a = on_edge - dir * rng.range(50.0, 1500.0);
            let b = on_edge + dir * rng.range(50.0, 1500.0);
            cases += 1;
            match w.ray(a, b, BLOCK_BULLET) {
                Some(h) if w.occluded(a, b, BLOCK_VISION) => {
                    assert!(((a + (b - a) * h.t) - on_edge).len() < 0.05, "ray {k} hit far from the edge");
                }
                _ => leaks += 1,
            }
            // The same ray stopped half a unit short of the sheet is clear.
            let stop = on_edge - dir * (0.5 / dir.dot(nrm).abs());
            assert!(w.ray(a, stop, BLOCK_BULLET).is_none() && !w.occluded(a, stop, BLOCK_VISION), "ray {k} false hit");
            short += 1;
        }
        assert!(cases == 200_000 && short == 200_000);
        assert_eq!(leaks, 0, "{leaks} of {cases} rays leaked through a shared edge");
    }

    /// Regression: NaN / infinite queries used to report "no hit" (with a NaN end) after
    /// walking the whole BVH. They are now blocked at the start.
    #[test]
    fn non_finite_queries_are_blocked() {
        let w = floor_two_tris();
        let a = v3(3.0, 4.0, 50.0);
        let b = v3(3.0, 4.0, 20.0); // finite version of this move is clear
        assert!(!w.trace_box(a, b, HULL_MIN, HULL_MAX, ALL).hit && !w.occluded(a, b, ALL));
        let nan = f32::NAN;
        let inf = f32::INFINITY;
        let bad = [v3(nan, 4.0, 20.0), v3(3.0, 4.0, -inf), v3(inf, nan, 0.0)];
        let mut checked = 0;
        for x in bad {
            for (s, e, mn, mx) in [(a, x, HULL_MIN, HULL_MAX), (x, b, HULL_MIN, HULL_MAX), (a, b, x, HULL_MAX), (a, b, HULL_MIN, x)] {
                let tr = w.trace_box(s, e, mn, mx, ALL);
                assert!(tr.hit && tr.start_solid && tr.fraction == 0.0 && tr.normal == V3::ZERO && tr.tri == u32::MAX, "{tr:?}");
                if s == a {
                    assert_eq!(tr.end, a);
                }
                checked += 1;
            }
            assert!(w.box_overlaps(x, HULL_MIN, HULL_MAX, ALL) && w.box_overlaps(a, x, HULL_MAX, ALL));
            for (s, e) in [(a, x), (x, b)] {
                assert!(w.occluded(s, e, ALL));
                let h = w.ray(s, e, ALL).expect("non-finite ray must be blocked");
                assert!(h.t == 0.0 && h.tri == u32::MAX && h.normal == V3::ZERO);
                checked += 1;
            }
        }
        assert_eq!(checked, 18);
    }

    /// AWMH: magic "AWMH", u32 version, u32 n_verts, u32 n_tris, n_verts*3 f32, n_tris*3 u32 (LE).
    fn load_awmh(path: &str) -> Option<Vec<f32>> {
        let b = std::fs::read(path).ok()?;
        assert_eq!(&b[0..4], b"AWMH");
        let u = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        let (nv, nt) = (u(8) as usize, u(12) as usize);
        assert_eq!(b.len(), 16 + nv * 12 + nt * 12, "unexpected AWMH size");
        let mut out = Vec::with_capacity(nt * 9);
        for t in 0..nt * 3 {
            let o = 16 + u(16 + nv * 12 + t * 4) as usize * 12;
            for k in 0..3 {
                out.push(f32::from_le_bytes(b[o + k * 4..o + k * 4 + 4].try_into().unwrap()));
            }
        }
        Some(out)
    }

    #[test]
    #[ignore]
    fn bench_dust2() {
        let path = "/Users/ian/.awpy/2000951/geometry/de_dust2.mesh";
        let Some(verts) = load_awmh(path) else {
            println!("bench_dust2: {path} not found, skipped");
            return;
        };
        let n = verts.len() / 9;
        let flags = vec![ALL; n];
        let t0 = std::time::Instant::now();
        let w = World::new(&verts, &flags);
        let build = t0.elapsed();
        let (lo, hi) = w.bounds();
        println!("dust2: {n} tris in file, {} kept, {} nodes, bounds {lo:?} .. {hi:?}", w.num_tris(), w.nodes.len());
        println!("build: {:.1} ms", build.as_secs_f64() * 1e3);

        // Standing spots: centroids of up-facing triangles.
        let mut spots = Vec::new();
        for t in &w.tris {
            let nrm = (t[1] - t[0]).cross(t[2] - t[0]).normalized();
            if nrm.z.abs() > 0.7 {
                spots.push((t[0] + t[1] + t[2]) * (1.0 / 3.0));
            }
        }
        assert!(spots.len() > 1000);
        let mut rng = Lcg(77);

        let n_rays = 400_000;
        let rays: Vec<(V3, V3)> = (0..n_rays)
            .map(|_| {
                let a = spots[rng.below(spots.len())] + v3(0.0, 0.0, 64.0);
                let yaw = rng.range(0.0, std::f32::consts::TAU);
                let dir = v3(yaw.cos(), yaw.sin(), rng.range(-0.15, 0.15)).normalized();
                (a, a + dir * rng.range(200.0, 2000.0))
            })
            .collect();
        let t0 = std::time::Instant::now();
        let mut ray_hits = 0usize;
        let mut tsum = 0.0f64;
        for &(a, b) in &rays {
            if let Some(h) = w.ray(a, b, BLOCK_BULLET) {
                ray_hits += 1;
                tsum += h.t as f64;
            }
        }
        let ray_ns = t0.elapsed().as_secs_f64() * 1e9 / n_rays as f64;
        let t0 = std::time::Instant::now();
        let occ = rays.iter().filter(|&&(a, b)| w.occluded(a, b, BLOCK_VISION)).count();
        let occ_ns = t0.elapsed().as_secs_f64() * 1e9 / n_rays as f64;
        assert_eq!(occ, ray_hits);
        println!("ray:      {ray_ns:.0} ns/ray  ({ray_hits}/{n_rays} hit, mean t {:.3})", tsum / ray_hits.max(1) as f64);
        println!("occluded: {occ_ns:.0} ns/ray");

        // Hull moves that start where a player could stand: just above a walkable triangle
        // with the hull clear of geometry (rejection sampled).
        let n_tr = 400_000;
        let mut moves: Vec<(V3, V3)> = Vec::with_capacity(n_tr);
        let mut rejected = 0usize;
        while moves.len() < n_tr {
            let a = spots[rng.below(spots.len())] + v3(0.0, 0.0, rng.range(0.05, 2.0));
            if w.box_overlaps(a, HULL_MIN, HULL_MAX, BLOCK_PLAYER) {
                rejected += 1;
                continue;
            }
            let yaw = rng.range(0.0, std::f32::consts::TAU);
            moves.push((a, a + v3(yaw.cos() * 4.0, yaw.sin() * 4.0, rng.range(-1.0, 1.0))));
        }
        let mut tested = 0usize;
        for &(a, b) in &moves[..20_000] {
            let h = (HULL_MAX - HULL_MIN) * 0.5;
            w.visit_box(a + (HULL_MIN + HULL_MAX) * 0.5, h, b - a, |_| {
                tested += 1;
                false
            });
        }
        println!("hull starts: {rejected} rejected as solid; {:.1} triangles tested per trace", tested as f64 / 20_000.0);
        let t0 = std::time::Instant::now();
        let (mut tr_hits, mut tr_solid) = (0usize, 0usize);
        for &(a, b) in &moves {
            let tr = w.trace_box(a, b, HULL_MIN, HULL_MAX, BLOCK_PLAYER);
            assert!(tr.fraction >= 0.0 && tr.fraction <= 1.0);
            tr_hits += tr.hit as usize;
            tr_solid += tr.start_solid as usize;
        }
        let tr_ns = t0.elapsed().as_secs_f64() * 1e9 / n_tr as f64;
        println!("hull trace: {tr_ns:.0} ns/trace  ({tr_hits}/{n_tr} hit, {tr_solid} start solid)");
        assert!(ray_hits > 0 && tr_hits > 0);
    }
}
