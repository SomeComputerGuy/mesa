/*
 * Copyright (c) 2022 Amazon.com, Inc. or its affiliates.
 * Copyright © 2018 Intel Corporation
 * SPDX-License-Identifier: MIT
 */

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "compiler/nir/nir.h"
#include "util/blob.h"
#include "util/build_id.h"
#include "util/disk_cache.h"
#include "util/hash_table.h"
#include "util/list.h"
#include "util/mesa-blake3.h"
#include "util/simple_mtx.h"

#include "pan_context.h"
#include "pan_trace.h"

#ifdef ENABLE_SHADER_CACHE
static bool debug = false;
#endif

/**
 * Compute a disk cache key for the given uncompiled shader and shader key.
 */
static void
panfrost_disk_cache_compute_key(
   struct disk_cache *cache,
   const struct panfrost_uncompiled_shader *uncompiled,
   const struct panfrost_shader_key *shader_key, cache_key cache_key)
{
   uint8_t data[sizeof(uncompiled->nir_blake3) + sizeof(*shader_key)];

   memcpy(data, uncompiled->nir_blake3, sizeof(uncompiled->nir_blake3));
   memcpy(data + sizeof(uncompiled->nir_blake3), shader_key, sizeof(*shader_key));

   disk_cache_compute_key(cache, data, sizeof(data), cache_key);
}

/**
 * Store the given compiled shader in the disk cache.
 *
 * This should only be called on newly compiled shaders.  No checking is
 * done to prevent repeated stores of the same shader.
 */
void
panfrost_disk_cache_store(struct disk_cache *cache,
                          const struct panfrost_uncompiled_shader *uncompiled,
                          const struct panfrost_shader_key *key,
                          const struct panfrost_shader_binary *binary)
{
#ifdef ENABLE_SHADER_CACHE
   if (!cache)
      return;

   PAN_TRACE_FUNC(PAN_TRACE_GL_DISK_CACHE);

   cache_key cache_key;
   panfrost_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   if (debug) {
      char blake3[BLAKE3_HEX_LEN];
      _mesa_blake3_format(blake3, cache_key);
      fprintf(stderr, "[mesa disk cache] storing %s\n", blake3);
   }

   struct blob blob;
   blob_init(&blob);

   /* We write the following data to the cache blob:
    *
    * 1. Size of program binary
    * 2. Program binary
    * 3. Shader info
    * 4. System values
    */
   blob_write_uint32(&blob, binary->binary.size);
   blob_write_bytes(&blob, binary->binary.data, binary->binary.size);
   blob_write_bytes(&blob, &binary->info, sizeof(binary->info));
   blob_write_bytes(&blob, &binary->sysvals, sizeof(binary->sysvals));

   disk_cache_put(cache, cache_key, blob.data, blob.size, NULL);
   blob_finish(&blob);
#endif
}

/**
 * Search for a compiled shader in the disk cache.
 */
bool
panfrost_disk_cache_retrieve(struct disk_cache *cache,
                             const struct panfrost_uncompiled_shader *uncompiled,
                             const struct panfrost_shader_key *key,
                             struct panfrost_shader_binary *binary)
{
#ifdef ENABLE_SHADER_CACHE
   if (!cache)
      return false;

   PAN_TRACE_FUNC(PAN_TRACE_GL_DISK_CACHE);

   cache_key cache_key;
   panfrost_disk_cache_compute_key(cache, uncompiled, key, cache_key);

   if (debug) {
      char blake3[BLAKE3_HEX_LEN];
      _mesa_blake3_format(blake3, cache_key);
      fprintf(stderr, "[mesa disk cache] retrieving %s: ", blake3);
   }

   size_t size;
   void *buffer = disk_cache_get(cache, cache_key, &size);

   if (debug)
      fprintf(stderr, "%s\n", buffer ? "found" : "missing");

   if (!buffer)
      return false;

   struct blob_reader blob;
   blob_reader_init(&blob, buffer, size);

   binary->binary = UTIL_DYNARRAY_INIT;

   uint32_t binary_size = blob_read_uint32(&blob);
   void *ptr = util_dynarray_resize_bytes(&binary->binary, binary_size, 1);

   blob_copy_bytes(&blob, ptr, binary_size);
   blob_copy_bytes(&blob, &binary->info, sizeof(binary->info));
   blob_copy_bytes(&blob, &binary->sysvals, sizeof(binary->sysvals));

   free(buffer);

   return true;
#else
   return false;
#endif
}

/* In-memory cache of shader binaries, keyed exactly like the disk cache.
 * A relink of an identical shader (new program, same NIR and key) otherwise
 * pays a disk_cache_get per variant: index lookup, read, decompress and
 * re-validate. The RAM cache keeps the parsed binary+info instead. Only
 * used when the disk cache is enabled, mirroring its semantics. Bounded
 * LRU so a long-lived context drawing many distinct shaders cannot grow
 * it without limit.
 */
#define PAN_BIN_CACHE_MAX_ENTRIES 128
#define PAN_BIN_CACHE_MAX_BINARY (256 << 10)

struct panfrost_bin_cache_entry {
   cache_key key;
   struct list_head lru;
   struct panfrost_shader_binary bin;
};

static uint32_t
panfrost_bin_cache_key_hash(const void *key)
{
   return _mesa_hash_data(key, sizeof(cache_key));
}

static bool
panfrost_bin_cache_key_equal(const void *a, const void *b)
{
   return !memcmp(a, b, sizeof(cache_key));
}

static void
panfrost_bin_cache_entry_free(struct panfrost_bin_cache_entry *entry)
{
   util_dynarray_fini(&entry->bin.binary);
   ralloc_free(entry);
}

void
panfrost_bin_cache_init(struct panfrost_screen *screen)
{
   simple_mtx_init(&screen->bin_cache_lock, mtx_plain);
   list_inithead(&screen->bin_cache_lru);
   screen->bin_cache = _mesa_hash_table_create(
      screen, panfrost_bin_cache_key_hash, panfrost_bin_cache_key_equal);
   screen->bin_cache_count = 0;
}

void
panfrost_bin_cache_fini(struct panfrost_screen *screen)
{
   if (!screen->bin_cache)
      return;

   struct panfrost_bin_cache_entry *entry, *tmp;
   LIST_FOR_EACH_ENTRY_SAFE(entry, tmp, &screen->bin_cache_lru, lru) {
      list_del(&entry->lru);
      panfrost_bin_cache_entry_free(entry);
   }

   _mesa_hash_table_destroy(screen->bin_cache, NULL);
   screen->bin_cache = NULL;
   simple_mtx_destroy(&screen->bin_cache_lock);
}

bool
panfrost_bin_cache_get(struct panfrost_screen *screen,
                       const struct panfrost_uncompiled_shader *uncompiled,
                       const struct panfrost_shader_key *key,
                       struct panfrost_shader_binary *binary)
{
   if (!screen->disk_cache || !screen->bin_cache)
      return false;

   cache_key cache_key;
   panfrost_disk_cache_compute_key(screen->disk_cache, uncompiled, key,
                                   cache_key);

   simple_mtx_lock(&screen->bin_cache_lock);

   struct hash_entry *he =
      _mesa_hash_table_search(screen->bin_cache, cache_key);
   if (!he) {
      simple_mtx_unlock(&screen->bin_cache_lock);
      return false;
   }

   struct panfrost_bin_cache_entry *entry = he->data;
   list_move_to(&entry->lru, &screen->bin_cache_lru);

   binary->info = entry->bin.info;
   binary->sysvals = entry->bin.sysvals;
   binary->binary = UTIL_DYNARRAY_INIT;
   util_dynarray_append_array(&binary->binary, uint8_t,
                                   entry->bin.binary.data,
                                   entry->bin.binary.size);

   simple_mtx_unlock(&screen->bin_cache_lock);
   return true;
}

void
panfrost_bin_cache_put(struct panfrost_screen *screen,
                       const struct panfrost_uncompiled_shader *uncompiled,
                       const struct panfrost_shader_key *key,
                       const struct panfrost_shader_binary *binary)
{
   if (!screen->disk_cache || !screen->bin_cache)
      return;

   if (binary->binary.size > PAN_BIN_CACHE_MAX_BINARY)
      return;

   cache_key cache_key;
   panfrost_disk_cache_compute_key(screen->disk_cache, uncompiled, key,
                                   cache_key);

   simple_mtx_lock(&screen->bin_cache_lock);

   struct hash_entry *he =
      _mesa_hash_table_search(screen->bin_cache, cache_key);
   if (he) {
      struct panfrost_bin_cache_entry *entry = he->data;
      list_move_to(&entry->lru, &screen->bin_cache_lru);
      simple_mtx_unlock(&screen->bin_cache_lock);
      return;
   }

   while (screen->bin_cache_count >= PAN_BIN_CACHE_MAX_ENTRIES) {
      struct panfrost_bin_cache_entry *old = list_last_entry(
         &screen->bin_cache_lru, struct panfrost_bin_cache_entry, lru);
      list_del(&old->lru);
      _mesa_hash_table_remove_key(screen->bin_cache, old->key);
      panfrost_bin_cache_entry_free(old);
      screen->bin_cache_count--;
   }

   struct panfrost_bin_cache_entry *entry =
      rzalloc(screen, struct panfrost_bin_cache_entry);
   if (!entry) {
      simple_mtx_unlock(&screen->bin_cache_lock);
      return;
   }

   memcpy(entry->key, cache_key, sizeof(cache_key));
   entry->bin.info = binary->info;
   entry->bin.sysvals = binary->sysvals;
   entry->bin.binary = UTIL_DYNARRAY_INIT;
   util_dynarray_append_array(&entry->bin.binary, uint8_t,
                                   binary->binary.data,
                                   binary->binary.size);

   list_add(&entry->lru, &screen->bin_cache_lru);
   _mesa_hash_table_insert(screen->bin_cache, entry->key, entry);
   screen->bin_cache_count++;

   simple_mtx_unlock(&screen->bin_cache_lock);
}

/**
 * Initialize the on-disk shader cache.
 */
void
panfrost_disk_cache_init(struct panfrost_screen *screen)
{
#ifdef ENABLE_SHADER_CACHE
   const char *renderer = screen->base.get_name(&screen->base);

   const struct build_id_note *note =
      build_id_find_nhdr_for_addr(panfrost_disk_cache_init);
   assert(note && build_id_length(note) == BUILD_ID_EXPECTED_HASH_LENGTH); /* sha1 */

   const uint8_t *id_sha1 = build_id_data(note);
   assert(id_sha1);

   char timestamp[BLAKE3_HEX_LEN];
   _mesa_sha1_format(timestamp, id_sha1);

   /* Consider any flags affecting the compile when caching */
   uint64_t driver_flags = screen->dev.debug;
   driver_flags |= ((uint64_t)pan_get_compiler_flags(screen->dev.arch)) << 32;

   screen->disk_cache = disk_cache_create(renderer, timestamp, driver_flags);
#endif

   panfrost_bin_cache_init(screen);
}
