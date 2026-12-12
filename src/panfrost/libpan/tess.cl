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

/* Write the totals into the jobs that follow the tessellator: the
 * rasterization draw counts (jobs[0..1], no geometry shader) and, for a
 * worst-case sized following geometry shader, the evaluation guard limit
 * (jobs[2]), the geometry counts (jobs[3]), the vertex-only
 * rasterization invocation (jobs[4], jobs[5] vertices per primitive) and
 * the evaluation compute job invocation (jobs[6]).
 * Zero entries are skipped. Shared by the prefix sum kernel below (which
 * sums the per-patch COUNT results) and the parallel tessellator (which
 * knows its single patch's totals from its metadata).
 */
static inline void
tess_patch_jobs(constant uint64_t *jobs, uint indices, uint points,
                uint points_mode, uint isolines,
                global uint32_t *index_buffer)
{
   /* An empty draw still needs one vertex and one index: the first index is
    * the restart index then, so nothing is rasterized.
    */
   uint vertex_count = max(points, 1u);
   uint index_count = max(indices, 1u);

   /* jobs[0..1]: the rasterization draw without a geometry shader */
   if (jobs[0]) {
      if (indices == 0)
         index_buffer[0] = ~0u;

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

   /* jobs[6]: the evaluation-as-compute job. Its launch grid is the
    * worst-case index count; patch its invocation to the actual count
    * (workgroups of 16, as launched in panfrost_draw_with_gs: the
    * packing of pan_pack_work_groups_compute for grid (num_x, 1, 1)
    * and block (16, 1, 1)). The guard limit above still drops the
    * threads of the last partial workgroup.
    */
   if (jobs[6]) {
      uint num_x = max((indices + 15u) >> 4, 1u);
      uint wg_y_shift = 4u + tess_ceil_log2(num_x);

      struct mali_invocation_packed invocation;
      pan_pack(&invocation, INVOCATION, cfg) {
         cfg.invocations = 15u | ((num_x - 1u) << 4);
         cfg.size_y_shift = 4;
         cfg.size_z_shift = 4;
         cfg.workgroups_x_shift = 4;
         cfg.workgroups_y_shift = wg_y_shift;
         cfg.workgroups_z_shift = wg_y_shift;
         cfg.thread_group_split = 4;
      }

      global uint8_t *tes_job = (global uint8_t *)jobs[6];

      *((global struct mali_invocation_packed *)(tes_job +
         pan_section_offset(COMPUTE_JOB, INVOCATION))) = invocation;
   }

   /* jobs[3..4]: the geometry shader draw, one instance */
   if (jobs[3]) {
      uint verts_per_prim = points_mode ? 1 : (isolines ? 2 : 3);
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

/*
 * After the COUNT pass: prefix sum the per-patch index and domain point
 * counts, then patch the jobs that follow. jobs[] holds their GPU
 * addresses (written by the CPU after this job was queued). Serial: one
 * invocation.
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

   tess_patch_jobs(jobs, indices, points, p->points_mode, p->isolines,
                   p->index_buffer);
}

/* Threads launched for the parallel single-patch tessellator: the driver
 * launches this many threads (32 workgroups of 64) and every thread
 * strides over the patch's domain points and triangles.
 */
#define PANLIB_TESS_PARALLEL_THREADS 2048


/*
 * Compute the single patch's tessellation metadata (factors, contexts and
 * counts) once, on one thread, into global memory for the parallel
 * tessellator below. primitive is an enum tess_primitive_mode.
 */
KERNEL(1)
panlib_tess_meta(constant struct poly_tess_params *p, uint32_t prim,
                 global void *meta)
{
   if (prim == TESS_PRIMITIVE_ISOLINES) {
      struct poly_tess_iso_meta m;

      poly_tess_iso_meta_compute(p, 0, &m);
      *(global struct poly_tess_iso_meta *)meta = m;
   } else if (prim == TESS_PRIMITIVE_QUADS) {
      struct poly_tess_quad_meta m;

      poly_tess_quad_meta_compute(p, 0, &m);
      *(global struct poly_tess_quad_meta *)meta = m;
   } else {
      struct poly_tess_tri_meta m;

      poly_tess_tri_meta_compute(p, 0, &m);
      *(global struct poly_tess_tri_meta *)meta = m;
   }
}

/*
 * Parallel tessellation of a single patch (patch 0): one thread per
 * domain point / triangle ordinal, byte-identical to the serial
 * poly_tess_*_process output (verified on the host against the serial
 * processes). The patch metadata comes from panlib_tess_meta, computed
 * once into global memory; threads generate ordinals from it directly.
 * Thread 0 records the heap allocations
 * and patches the following jobs (jobs[] as in the prefix sum kernel:
 * zero entries skip patching, for the CPU-sized exact path).
 * prim is an enum tess_primitive_mode.
 */
KERNEL(64)
panlib_tessellate_parallel(constant struct poly_tess_params *p, uint32_t prim,
                           global void *meta, constant uint64_t *jobs)
{
   uint tid = cl_global_id.x;
   if (tid >= PANLIB_TESS_PARALLEL_THREADS)
      return;

   uint bias = poly_tess_index_bias(p, 0);

   if (prim == TESS_PRIMITIVE_ISOLINES) {
      global struct poly_tess_iso_meta *m =
         (global struct poly_tess_iso_meta *)meta;

      if (m->culled) {
         if (tid == 0 && jobs)
            tess_patch_jobs(jobs, 0, 0, p->points_mode, p->isolines,
                            p->index_buffer);
         return;
      }

      if (tid == 0) {
         poly_heap_alloc_points(p, 0, m->num_points);
         poly_draw(p, POLY_TESS_MODE_WITH_COUNTS, true, 0, m->num_indices);
         if (jobs)
            tess_patch_jobs(jobs, m->num_indices, m->num_points,
                            p->points_mode, p->isolines, p->index_buffer);
      }

      global struct poly_tess_point *points = p->patch_coord_buffer;
      for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS) {
         FXP u, v;
         poly_tess_iso_point_at(m, ord, &u, &v);
         DefinePoint(&points[ord], u, v);
      }

      global uint32_t *indices = p->index_buffer;
      if (p->points_mode) {
         for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS)
            indices[ord] = bias + ord;
      } else {
         for (int ord = tid; ord < m->num_indices / 2; ord += PANLIB_TESS_PARALLEL_THREADS) {
            struct poly_tess_tri3 tri;
            poly_tess_iso_triangle_at(m, ord, &tri);
            indices[2 * ord] = bias + tri.i[0];
            indices[2 * ord + 1] = bias + tri.i[1];
         }
      }
   } else if (prim == TESS_PRIMITIVE_QUADS) {
      global struct poly_tess_quad_meta *m =
         (global struct poly_tess_quad_meta *)meta;

      if (m->special_min) {
         if (tid == 0) {
            poly_tess_quad_process(p, 0, POLY_TESS_MODE_WITH_COUNTS);
            if (jobs)
               tess_patch_jobs(jobs, p->points_mode ? 4 : 6, 4,
                               p->points_mode, p->isolines, p->index_buffer);
         }
         return;
      }

      if (m->culled) {
         if (tid == 0 && jobs)
            tess_patch_jobs(jobs, 0, 0, p->points_mode, p->isolines,
                            p->index_buffer);
         return;
      }

      if (tid == 0) {
         poly_heap_alloc_points(p, 0, m->num_points);
         poly_draw(p, POLY_TESS_MODE_WITH_COUNTS, false, 0, m->num_indices);
         if (jobs)
            tess_patch_jobs(jobs, m->num_indices, m->num_points,
                            p->points_mode, p->isolines, p->index_buffer);
      }

      global struct poly_tess_point *points = p->patch_coord_buffer;
      for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS) {
         FXP u, v;
         poly_tess_quad_point_at(m, ord, &u, &v);
         DefinePoint(&points[ord], u, v);
      }

      global uint32_t *indices = p->index_buffer;
      if (p->points_mode) {
         for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS)
            indices[ord] = bias + ord;
      } else {
         for (int ord = tid; ord < m->num_indices / 3; ord += PANLIB_TESS_PARALLEL_THREADS) {
            struct poly_tess_tri3 tri;
            poly_tess_quad_triangle_at(m, ord, &tri);
            indices[3 * ord] = bias + tri.i[0];
            indices[3 * ord + 1] = bias + tri.i[1];
            indices[3 * ord + 2] = bias + tri.i[2];
         }
      }
   } else {
      global struct poly_tess_tri_meta *m =
         (global struct poly_tess_tri_meta *)meta;

      if (m->special_min) {
         if (tid == 0) {
            poly_tess_tri_process(p, 0, POLY_TESS_MODE_WITH_COUNTS);
            if (jobs)
               tess_patch_jobs(jobs, 3, 3, p->points_mode, p->isolines,
                               p->index_buffer);
         }
         return;
      }

      if (m->culled) {
         if (tid == 0 && jobs)
            tess_patch_jobs(jobs, 0, 0, p->points_mode, p->isolines,
                            p->index_buffer);
         return;
      }

      if (tid == 0) {
         poly_heap_alloc_points(p, 0, m->num_points);
         poly_draw(p, POLY_TESS_MODE_WITH_COUNTS, false, 0, m->num_indices);
         if (jobs)
            tess_patch_jobs(jobs, m->num_indices, m->num_points,
                            p->points_mode, p->isolines, p->index_buffer);
      }

      global struct poly_tess_point *points = p->patch_coord_buffer;
      for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS) {
         FXP u, v;
         poly_tess_tri_point_at(m, ord, &u, &v);
         DefinePoint(&points[ord], u, v);
      }

      global uint32_t *indices = p->index_buffer;
      if (p->points_mode) {
         for (int ord = tid; ord < m->num_points; ord += PANLIB_TESS_PARALLEL_THREADS)
            indices[ord] = bias + ord;
      } else {
         for (int ord = tid; ord < m->num_indices / 3; ord += PANLIB_TESS_PARALLEL_THREADS) {
            struct poly_tess_tri3 tri;
            poly_tess_tri_triangle_at(m, ord, &tri);
            indices[3 * ord] = bias + tri.i[0];
            indices[3 * ord + 1] = bias + tri.i[1];
            indices[3 * ord + 2] = bias + tri.i[2];
         }
      }
   }
}
#endif
