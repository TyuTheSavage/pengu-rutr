use super::{AttrSource, Cfg, Plan, Terminator};
use crate::native::{ResourceType, RootType, UsedResource};
use crate::spirv::{HostGfx, RayNodes, ShaderOptions};
use sha2::{Digest, Sha256};

// CS_Primary_GatherVBuffer_WithFar (cfd143c2).
const PRIMARY: [u8; 32] = [
    0xd1, 0x22, 0xc5, 0xe0, 0xdf, 0x6c, 0xc0, 0xcb, 0xf6, 0x1d, 0xad, 0x02, 0x23, 0x74, 0x2a, 0xa7,
    0xb6, 0xb5, 0xd2, 0x8d, 0x2e, 0xf6, 0xf7, 0x6f, 0x0f, 0x06, 0x08, 0x34, 0x19, 0xfb, 0xac, 0x4e,
];

// CS_IrradianceCache_GatherVBuffer_WithFar (c778b5f2).
const IRRADIANCE_CACHE: [u8; 32] = [
    0x30, 0xa0, 0x79, 0x80, 0x62, 0xd5, 0x2d, 0x3b, 0xd5, 0x82, 0xb5, 0x53, 0x4c, 0x87, 0xe2, 0xfc,
    0x80, 0x96, 0x98, 0x3f, 0x38, 0x8c, 0x9f, 0x53, 0x0d, 0xf9, 0x60, 0xc1, 0xdb, 0x88, 0xe7, 0xda,
];

fn gather_headers(code: &[u8], opts: &ShaderOptions) -> Option<[usize; 8]> {
    let (digest, headers) = match (
        code.len(),
        opts.workgroup_size,
        opts.vgprs,
        opts.compute_rsrc2,
    ) {
        (39936, [8, 4, 1], 64, 0x20898) => (
            PRIMARY,
            [
                0x7c0, 0x1510, 0x2038, 0x2f20, 0x3e2c, 0x4bac, 0x56f0, 0x82d4,
            ],
        ),
        (37824, [32, 1, 1], 80, 0x20098) => (
            IRRADIANCE_CACHE,
            [
                0x6ec, 0x1440, 0x1f6c, 0x2e6c, 0x3d6c, 0x4ab0, 0x55bc, 0x7afc,
            ],
        ),
        _ => return None,
    };
    let target = &opts.target;
    (target.gfx == HostGfx::Gfx12
        && target.native_lanes()
        && !target.nvidia_shapes
        && target.ray_nodes == RayNodes::Structures
        && !opts.wave64
        && opts.lds_bytes == 2048
        && opts.scratch_bytes == 0
        && opts.float_mode == 0xc0
        && opts.user_sgpr_count == 12
        && opts.user_sgpr_base == 0
        && opts.entry_point == "main"
        && !opts.dispatch_threads
        && opts.probe.is_none()
        && !opts.full_buffers
        && opts.card_range.is_none()
        && opts.card_check.is_none()
        && opts.table_cbvs.as_slice()
            == [(128, 0), (136, 3)].map(|(table_offset_dwords, lower_bound)| UsedResource {
                kind: ResourceType::Cbv,
                root: RootType::Table,
                table_offset_dwords,
                lower_bound,
                stride: 0,
                dwords: 4,
                user_data: 5,
                slot: 1,
            })
        && <[u8; 32]>::from(Sha256::digest(code)) == digest)
        .then_some(headers)
}

impl Plan {
    pub(in crate::spirv) fn share_gather_stacks(
        &mut self,
        cfg: &Cfg,
        code: &[u8],
        opts: &ShaderOptions,
    ) {
        let queries = &self.query_list;
        let Some(headers) = gather_headers(code, opts) else {
            return;
        };
        if !queries
            .iter()
            .map(|q| cfg.blocks[q.header].offset)
            .eq(headers)
            || queries.iter().any(|q| {
                q.const_ray_flags != super::ray_flag::FORCE_NON_OPAQUE || q.callback.is_none()
            })
        {
            return;
        }

        // RADV reserves a traversal stack in LDS for each ray query variable.
        // Walks 2/3 and 6/7 each feed a merged hit read. Only the handles can
        // share storage. Initialization flags and selectors stay per logical walk.
        let mut stacks = [0; 8];
        for i in 1..queries.len() {
            let Some(&cut) = queries[i].loop_blocks.iter().min() else {
                return;
            };
            if cut <= queries[i - 1].header || cut > queries[i].header {
                return;
            }
            if !self.can_split_at(cfg, cut) {
                stacks[i] = stacks[i - 1] + 1;
            }
        }
        if stacks == [0, 0, 1, 0, 0, 0, 1, 0] {
            for (query, stack) in self.query_list.iter_mut().zip(stacks) {
                query.stack = stack;
            }
        }
    }

    // Treat all lanes as live across a backedge, including inactive lanes
    // retaining a hit. Callbacks run at their lifted header, so their entire
    // loop and all uses of each possible source must stay on the same side.
    pub(super) fn can_split_at(&self, cfg: &Cfg, cut: usize) -> bool {
        let before = |block| block < cut;
        if cfg.blocks.iter().any(|b| {
            matches!(
                b.term,
                Terminator::Call { .. } | Terminator::IndirectJump { .. }
            ) || (!before(b.id) && cfg.successors(b.id).into_iter().any(before))
        }) {
            return false;
        }
        if self
            .query_list
            .iter()
            .any(|q| q.loop_blocks.iter().any(|&b| before(b) != before(q.header)))
        {
            return false;
        }
        self.attr_loads.iter().all(|(&(block, _), load)| {
            let sources = match &load.source {
                AttrSource::Single(q) => std::slice::from_ref(q),
                AttrSource::Merged(i) => &self.merged_queries[*i].queries,
            };
            sources
                .iter()
                .all(|&q| before(self.query_list[q].header) == before(block))
        })
    }
}
