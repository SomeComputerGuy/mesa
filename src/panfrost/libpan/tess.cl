/*
 * Copyright 2026 Arun Iyengar
 * SPDX-License-Identifier: MIT
 *
 * Tessellation on job manager Bifrost: the libpoly tessellator, and the job
 * patching that sizes the rasterization draw on the GPU.
 */

#include "compiler/libcl/libcl.h"
#include "genxml/gen_macros.h"
#include "lib/pan_encoder.h"

#if (PAN_ARCH >= 6 && PAN_ARCH <= 7)
#include "poly/cl/tessellator.h"
#include "poly/geometry.h"

/*
 * Geometry shaders with transform feedback and unknown output counts: inclusive
 * prefix sum of each word of the per-primitive counts written by the count
 * program. Serial: one invocation.
 */
KERNEL(1)
panlib_gs_prefix_sum(global struct poly_geometry_params *p)
{
   uint words = p->count_buffer_stride / 4;

   for (uint w = 0; w < words; ++w) {
      uint sum = 0;

      for (uint i = 0; i < p->input_primitives; ++i) {
         sum += p->count_buffer[i * words + w];
         p->count_buffer[i * words + w] = sum;
      }
   }
}

/* One invocation per patch. prim is a enum tess_primitive_mode. */
KERNEL(64)
panlib_tessellate(constant struct poly_tess_params *p, uint32_t prim,
                  uint32_t mode)
{
   uint patch = cl_global_id.x;
   if (patch >= p->nr_patches)
      return;

   enum poly_tess_mode m = (enum poly_tess_mode)mode;

   if (prim == TESS_PRIMITIVE_ISOLINES)
      poly_tess_isoline_process(p, patch, m);
   else if (prim == TESS_PRIMITIVE_QUADS)
      poly_tess_quad_process(p, patch, m);
   else
      poly_tess_tri_process(p, patch, m);
}

static inline uint
tess_ceil_log2(uint v)
{
   uint n = 0;

   while ((1u << n) < v)
      ++n;

   return n;
}

/*
 * After the COUNT pass: prefix sum the per-patch index and domain point
 * counts, then write the vertex count (domain points) and the index count
 * into the vertex and tiler jobs of the rasterization draw, which follow in
 * the job chain. jobs[] holds their GPU addresses (written by the CPU after
 * this job was queued). Serial: one invocation.
 *
 * jobs[2..4] optionally size a following geometry shader draw sized by the
 * CPU for the worst case: jobs[2] is the evaluation-as-compute vertex
 * parameters (its grid[0] guard limit becomes the index total), jobs[3] the
 * geometry parameters (input primitive counts become the primitive total of
 * the decomposed output topology, one instance) and jobs[4] the vertex-only
 * rasterization job of a statically counted per-primitive geometry shader
 * (its instance count becomes the primitive total, jobs[5] vertices per
 * primitive). Zero entries are skipped.
 */
KERNEL(1)
panlib_tess_prefix_sum_patch(global struct poly_tess_params *p,
                             constant uint64_t *jobs)
{
   uint indices = 0, points = 0;

   for (uint i = 0; i < p->nr_patches; ++i) {
      indices += p->counts[i];
      p->counts[i] = indices;

      points += p->point_counts[i];
      p->point_counts[i] = points;
   }

   /* An empty draw still needs one vertex and one index: the first index is
    * the restart index then, so nothing is rasterized.
    */
   uint vertex_count = max(points, 1u);
   uint index_count = max(indices, 1u);

   /* jobs[0..1]: the rasterization draw without a geometry shader */
   if (jobs[0]) {
      if (indices == 0)
         p->index_buffer[0] = ~0u;

      struct mali_invocation_packed invocation;
      pan_pack(&invocation, INVOCATION, cfg) {
         cfg.invocations = vertex_count - 1;
         cfg.size_y_shift = 0;
         cfg.size_z_shift = 0;
         cfg.workgroups_x_shift = 0;
         cfg.workgroups_y_shift = 0;
         cfg.workgroups_z_shift = 32;
         cfg.thread_group_split = MALI_SPLIT_MIN_EFFICIENT;
      }

      global uint8_t *vertex_job = (global uint8_t *)jobs[0];
      global uint8_t *tiler_job = (global uint8_t *)jobs[1];

      *((global struct mali_invocation_packed *)(vertex_job +
         pan_section_offset(COMPUTE_JOB, INVOCATION))) = invocation;
      *((global struct mali_invocation_packed *)(tiler_job +
         pan_section_offset(TILER_JOB, INVOCATION))) = invocation;

      global struct mali_primitive_packed *primitive =
         (global struct mali_primitive_packed *)(tiler_job +
            pan_section_offset(TILER_JOB, PRIMITIVE));

      pan_unpack(primitive, PRIMITIVE, unpacked);
      pan_pack(primitive, PRIMITIVE, cfg) {
         memcpy(&cfg, &unpacked, sizeof(cfg));
         cfg.index_count = index_count;
      }
   }

   /* jobs[2]: the evaluation-as-compute guard limit */
   if (jobs[2]) {
      global struct poly_vertex_params *vp =
         (global struct poly_vertex_params *)jobs[2];

      vp->grid[0] = indices;
   }

   /* jobs[3..4]: the geometry shader draw, one instance */
   if (jobs[3]) {
      uint verts_per_prim = p->points_mode ? 1 : (p->isolines ? 2 : 3);
      uint prims = indices / verts_per_prim;
      global struct poly_geometry_params *gp =
         (global struct poly_geometry_params *)jobs[3];

      gp->input_primitives = prims;
      gp->primitives_log2 = tess_ceil_log2(prims);
      gp->grid[0] = prims;
      gp->draw.instance_count = prims;

      if (jobs[4]) {
         /* One instance per primitive, jobs[5] vertices per primitive: the
          * invocation packing of jm_launch_vertex_only for instance_count
          * > 1 (all sizes and num_x are 1).
          */
         uint vpi = (uint)jobs[5];
         uint shift = tess_ceil_log2(vpi);
         struct mali_invocation_packed invocation;

         pan_pack(&invocation, INVOCATION, cfg) {
            cfg.invocations =
               (vpi - 1) | ((max(prims, 1u) - 1) << shift);
            cfg.size_y_shift = 0;
            cfg.size_z_shift = 0;
            cfg.workgroups_x_shift = 0;
            cfg.workgroups_y_shift = 0;
            cfg.workgroups_z_shift = prims <= 1 ? 32 : shift;
            cfg.thread_group_split = MALI_SPLIT_MIN_EFFICIENT;
         }

         global uint8_t *rast_job = (global uint8_t *)jobs[4];

         *((global struct mali_invocation_packed *)(rast_job +
            pan_section_offset(COMPUTE_JOB, INVOCATION))) = invocation;
      }
   }
}
#endif
