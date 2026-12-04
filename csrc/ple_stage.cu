#include "common.cuh"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

/*
 * Staged reads of a PLE n-gram table that stays in its checkpoint files (seventy.model.qwen4_exp, --ngram-table mapped
 * or stream), for the gather kernels (seventy_gguf_gather, seventy_ple_gather), which then read the staging buffer
 * instead of a table in pinned host memory.
 *
 * seventy_ple_stager_new: the table as segments of consecutive rows: segment i holds rows first[i] .. first[i] +
 * rows[i] - 1, row_bytes bytes each, at file offset offsets[i] of file paths[i] (the paths one after the other, each
 * ended by a zero byte), mapped at address maps[i]. Both modes first give the kernel a readahead hint for every row of
 * the step, so that it reads the missing ones in parallel. Mode 1 (mapped) then copies the rows from the mappings: the
 * operating system keeps their pages in its page cache while memory is free (the mappings get MADV_RANDOM, so a
 * missing row reads its pages and not a large readahead). Mode 2 (stream) opens the files, reads the rows with pread
 * and then tells the kernel to drop them from the page cache.
 *
 * seventy_ple_stage enqueues on the stream: a copy of the step's row ids (int64 [tokens, ids_ld] on the GPU) to
 * ids_host (pinned) when copy_ids, then a host function that writes the row ids[t, h] of head h (h0 <= h < h1) of
 * token t to staging row t * (h1 - h0) + h - h0 (pinned, row_bytes each). A row outside the table gives zeros and
 * counts as a failure (seventy_ple_stager_failed), as does a failed read. The host function makes no CUDA calls, so
 * the stage can be captured in a CUDA graph: each distinct set of arguments gets one job that lives as long as the
 * stager.
 */

namespace seventy {
namespace {

struct PleSegment {
  int64_t first, rows, offset;
  const uint8_t *map;
  int fd;
};

struct PleStager;

struct PleJob {
  PleStager *stager;
  const int64_t *ids_host;
  int ids_ld, h0, h1, tokens;
  uint8_t *staging;
};

using PleJobKey = std::tuple<const int64_t *, int, int, int, int, uint8_t *>;

struct PleStager {
  int mode = 1;
  int64_t row_bytes = 0;
  long page = 4096;
  std::vector<PleSegment> segs;
  std::vector<std::unique_ptr<PleJob>> jobs;
  std::map<PleJobKey, PleJob *> index;
  volatile int failed = 0;
};

const PleSegment *ple_segment(const PleStager &s, int64_t row) {
  size_t lo = 0, hi = s.segs.size();
  while (hi - lo > 1) {
    const size_t mid = (lo + hi) / 2;
    if (s.segs[mid].first <= row)
      lo = mid;
    else
      hi = mid;
  }
  if (s.segs.empty()) return nullptr;
  const PleSegment &g = s.segs[lo];
  return row >= g.first && row < g.first + g.rows ? &g : nullptr;
}

void ple_hint(const PleStager &s, const PleSegment &g, int64_t local, int advice) {
  const int64_t off = g.offset + local * s.row_bytes;
  const int64_t start = off & ~static_cast<int64_t>(s.page - 1);
  posix_fadvise(g.fd, start, off + s.row_bytes - start, advice);
}

void ple_job_run(void *data) {
  PleJob *job = static_cast<PleJob *>(data);
  PleStager &s = *job->stager;
  const int heads = job->h1 - job->h0;
  const int64_t n = static_cast<int64_t>(job->tokens) * heads;
  auto row_of = [&](int64_t i) { return job->ids_host[(i / heads) * job->ids_ld + job->h0 + i % heads]; };
  for (int64_t i = 0; i < n; ++i) {
    const int64_t row = row_of(i);
    const PleSegment *g = ple_segment(s, row);
    if (g == nullptr) continue;
    if (s.mode == 2) {
      ple_hint(s, *g, row - g->first, POSIX_FADV_WILLNEED);
    } else {
      const uintptr_t a = reinterpret_cast<uintptr_t>(g->map + (row - g->first) * s.row_bytes);
      const uintptr_t start = a & ~static_cast<uintptr_t>(s.page - 1);
      madvise(reinterpret_cast<void *>(start), a + s.row_bytes - start, MADV_WILLNEED);
    }
  }
  for (int64_t i = 0; i < n; ++i) {
    const int64_t row = row_of(i);
    uint8_t *dst = job->staging + i * s.row_bytes;
    const PleSegment *g = ple_segment(s, row);
    if (g == nullptr) {
      std::memset(dst, 0, s.row_bytes);
      s.failed = 1;
      continue;
    }
    const int64_t local = row - g->first;
    if (s.mode == 1) {
      std::memcpy(dst, g->map + local * s.row_bytes, s.row_bytes);
      continue;
    }
    int64_t done = 0;
    while (done < s.row_bytes) {
      const ssize_t got = pread(g->fd, dst + done, s.row_bytes - done, g->offset + local * s.row_bytes + done);
      if (got <= 0) break;
      done += got;
    }
    if (done < s.row_bytes) {
      std::memset(dst + done, 0, s.row_bytes - done);
      s.failed = 1;
    }
  }
  if (s.mode == 2) {
    for (int64_t i = 0; i < n; ++i) {
      const int64_t row = row_of(i);
      const PleSegment *g = ple_segment(s, row);
      if (g != nullptr) ple_hint(s, *g, row - g->first, POSIX_FADV_DONTNEED);
    }
  }
}

}  // namespace
}  // namespace seventy

SEVENTY_API void *seventy_ple_stager_new(int mode, int nseg, const int64_t *first, const int64_t *rows,
                                         const uint64_t *maps, const int64_t *offsets, const char *paths,
                                         int64_t row_bytes) {
  using namespace seventy;
  if ((mode != 1 && mode != 2) || nseg < 1 || first == nullptr || rows == nullptr || row_bytes < 1) return nullptr;
  auto s = std::make_unique<PleStager>();
  s->mode = mode;
  s->row_bytes = row_bytes;
  s->page = sysconf(_SC_PAGESIZE);
  const char *path = paths;
  for (int i = 0; i < nseg; ++i) {
    PleSegment g{first[i], rows[i], offsets != nullptr ? offsets[i] : 0,
                 maps != nullptr ? reinterpret_cast<const uint8_t *>(maps[i]) : nullptr, -1};
    if (mode == 1) {
      if (g.map == nullptr) return nullptr;
      const uintptr_t a = reinterpret_cast<uintptr_t>(g.map) & ~static_cast<uintptr_t>(s->page - 1);
      madvise(reinterpret_cast<void *>(a), reinterpret_cast<uintptr_t>(g.map) + g.rows * row_bytes - a,
              MADV_RANDOM);
    } else {
      if (path == nullptr) return nullptr;
      g.fd = open(path, O_RDONLY | O_CLOEXEC);
      if (g.fd < 0) {
        for (const PleSegment &o : s->segs) close(o.fd);
        return nullptr;
      }
      posix_fadvise(g.fd, 0, 0, POSIX_FADV_RANDOM);
    }
    if (path != nullptr) path += std::strlen(path) + 1;
    s->segs.push_back(g);
  }
  for (size_t i = 1; i < s->segs.size(); ++i)
    if (s->segs[i].first < s->segs[i - 1].first + s->segs[i - 1].rows) {
      for (const PleSegment &o : s->segs)
        if (o.fd >= 0) close(o.fd);
      return nullptr;
    }
  return s.release();
}

SEVENTY_API int seventy_ple_stage(void *stager, const int64_t *ids, int64_t *ids_host, int ids_ld, int h0, int h1,
                                  int tokens, void *staging, int copy_ids, cudaStream_t stream) {
  using namespace seventy;
  auto *s = static_cast<PleStager *>(stager);
  if (s == nullptr || ids_host == nullptr || staging == nullptr || h1 <= h0 || h0 < 0 || h1 > ids_ld ||
      (copy_ids && ids == nullptr))
    return SEVENTY_ERR_INVALID_ARGUMENT;
  if (tokens == 0) return SEVENTY_OK;
  if (copy_ids) {
    const cudaError_t err = cudaMemcpyAsync(ids_host, ids, static_cast<size_t>(tokens) * ids_ld * sizeof(int64_t),
                                            cudaMemcpyDeviceToHost, stream);
    if (err != cudaSuccess) return static_cast<int>(err);
  }
  auto *buf = static_cast<uint8_t *>(staging);
  const PleJobKey key{ids_host, ids_ld, h0, h1, tokens, buf};
  auto it = s->index.find(key);
  PleJob *job;
  if (it == s->index.end()) {
    s->jobs.push_back(std::make_unique<PleJob>(PleJob{s, ids_host, ids_ld, h0, h1, tokens, buf}));
    job = s->jobs.back().get();
    s->index.emplace(key, job);
  } else {
    job = it->second;
  }
  return static_cast<int>(cudaLaunchHostFunc(stream, ple_job_run, job));
}

SEVENTY_API int seventy_ple_stager_failed(void *stager) {
  auto *s = static_cast<seventy::PleStager *>(stager);
  if (s == nullptr) return 0;
  const int f = s->failed;
  s->failed = 0;
  return f;
}

SEVENTY_API void seventy_ple_stager_free(void *stager) {
  auto *s = static_cast<seventy::PleStager *>(stager);
  if (s == nullptr) return;
  for (const seventy::PleSegment &g : s->segs)
    if (g.fd >= 0) close(g.fd);
  delete s;
}
