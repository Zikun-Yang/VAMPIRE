// Evergreen CUDA kernels (CUDA 9.0+ / compute_70+) for VAMPIRE v2.
// Compiled dynamically at runtime via NVRTC (preferred) or loaded from prebuilt compute_75 PTX.
// Must strictly preserve bit-for-bit parity with Rust CPU kernels (`dp.rs` and `anno.rs`).

typedef signed char s8;
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

static constexpr int VAMPIRE_NEG_INF = -1000000000;
static constexpr i64 I64_NEG_INF = -4000000000000000000LL;
static constexpr int BAND_WARMUP_ROWS = 24;
static constexpr int MAX_UNBANDED_LOCK_ROWS = 160;

struct ScoringParamsGpu {
    int match_score;
    int mismatch_penalty;
    int gap_open_penalty;
    int gap_extend_penalty;
    float homopolymer_alpha;
    float homopolymer_min_scale;
};

struct BStateTaskDesc {
    u64 seq_off;
    u64 trace_off;   // byte offset in trace buffer (fill_trace & traceback)
    u64 b_off;       // i32 element offset in b_trace buffer (fill_trace & traceback)
    u64 seg_out_off; // element offset in SegmentHeaderGpu buffer (traceback only)
    u64 ops_out_off; // byte offset in ops_out buffer (traceback only)
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    int seg_open;
    u32 seg_cap;     // max SegmentHeaderGpu entries for this task
    u32 ops_cap;     // max ops bytes for this task
};

struct SegmentHeaderGpu {
    u32 start;
    u32 start_j;
    u32 ops_off; // relative to task's ops_out_off
    u32 ops_len;
};

struct ForwardTaskDesc {
    u64 seq_off;
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    u32 band_half_width; // 0 => None (unbanded)
    u32 reverse_seq;     // 0 => forward order, 1 => reverse order
    u32 _pad;
};

struct ForwardResultGpu {
    int score;
    u32 end_j;
    u32 end_state;
};

struct EditDistCandidate {
    u32 pair_idx;
    u32 a_off;
    u32 la;
    u32 b_off;
    u32 lb;
    u32 shift_r;
};

__device__ __forceinline__ int base_score_dev(s8 si, s8 mj, const ScoringParamsGpu& p) {
    return (si >= 0 && mj >= 0 && si == mj) ? p.match_score : -p.mismatch_penalty;
}

__device__ __forceinline__ void scaled_gap_at_dev(
    int run_len,
    const ScoringParamsGpu& p,
    int& gap_open,
    int& gap_extend
) {
    float raw_scale = 1.0f / (1.0f + p.homopolymer_alpha * (float)(run_len - 1));
    float scale = fmaxf(raw_scale, p.homopolymer_min_scale);
    gap_open = (int)((float)p.gap_open_penalty * scale);
    gap_extend = (int)((float)p.gap_extend_penalty * scale);
}

__device__ __forceinline__ u8 pack_trace_dev(u8 m_src, u8 i_src, u8 d_src) {
    return (u8)((m_src & 3u) | ((i_src & 1u) << 2) | ((d_src & 1u) << 3));
}

// Warp-level parallel cyclic D-state scan matching `anno.rs:730-781` & `dp.rs:177-210`.
// `a[j] = curr_m[prev_j] - gap_open` where `prev_j = (j == 0) ? m - 1 : j - 1`.
// `open_d >= ext_d` preserves d_src=0 on exact ties; wrap strictly requires `wrap_val > curr_d[j]`.
template <bool WRITE_TRACE>
__device__ __forceinline__ void warp_cyclic_d_relax(
    int lane,
    int m,
    int gap_open,
    int gap_extend,
    const int* curr_m,
    int* curr_d,
    u8* trace_row
) {
    if (m == 1) {
        if (lane == 0) {
            curr_d[0] = curr_m[0] - gap_open;
            // trace bit 3 already 0
        }
        __syncwarp(0xffffffffu);
        return;
    }

    if (gap_extend > 0 && gap_open >= gap_extend) {
        i64 running_max = I64_NEG_INF;
        int n_tiles = (m + 31) >> 5;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int tile_base = tile << 5;
            int j = tile_base + lane;
            bool valid = (j < m);
            i64 c_j = I64_NEG_INF;
            if (valid) {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                i64 a_j = (i64)curr_m[prev_j] - (i64)gap_open;
                c_j = a_j + (i64)j * (i64)gap_extend;
            }

            i64 p = c_j;
            for (int delta = 1; delta < 32; delta <<= 1) {
                i64 up = __shfl_up_sync(0xffffffffu, p, delta);
                if (lane >= delta && up > p) {
                    p = up;
                }
            }

            i64 global_p = (running_max > p) ? running_max : p;
            i64 left_p = __shfl_up_sync(0xffffffffu, global_p, 1);
            i64 prev_p = (lane == 0) ? running_max : left_p;

            if (valid) {
                int d_pre = (int)(global_p - (i64)j * (i64)gap_extend);
                curr_d[j] = d_pre;
                if (WRITE_TRACE && j > 0 && c_j < prev_p) {
                    trace_row[j] |= (u8)(1u << 3);
                }
            }

            int remain = m - tile_base;
            int last_lane = (remain >= 32) ? 31 : (remain - 1);
            running_max = __shfl_sync(0xffffffffu, global_p, last_lane);
        }

        // Now `running_max` holds p_{m-1} across all 32 lanes.
        // Note: initial wrap_val at j=0 equals p_{m-1} - m * gap_extend.
        i64 wrap_base = running_max - (i64)m * (i64)gap_extend;
        for (int j = lane; j < m; j += 32) {
            i64 w_j = wrap_base - (i64)j * (i64)gap_extend;
            if (w_j > (i64)curr_d[j]) {
                curr_d[j] = (int)w_j;
                if (WRITE_TRACE) {
                    trace_row[j] |= (u8)(1u << 3);
                }
            }
        }
        __syncwarp(0xffffffffu);
    } else {
        // Rare edge-case fallback (non-positive gap_extend or gap_open < gap_extend)
        if (lane == 0) {
            curr_d[0] = curr_m[m - 1] - gap_open;
            for (int j = 1; j < m; ++j) {
                int open_d = curr_m[j - 1] - gap_open;
                int ext_d = curr_d[j - 1] - gap_extend;
                if (open_d >= ext_d) {
                    curr_d[j] = open_d;
                } else {
                    curr_d[j] = ext_d;
                    if (WRITE_TRACE) trace_row[j] |= (u8)(1u << 3);
                }
            }
            for (int pass = 0; pass < m; ++pass) {
                bool changed = false;
                for (int j = 0; j < m; ++j) {
                    int prev_j = (j == 0) ? (m - 1) : (j - 1);
                    int open_d = curr_m[prev_j] - gap_open;
                    int ext_d = curr_d[prev_j] - gap_extend;
                    int cand = (open_d >= ext_d) ? open_d : ext_d;
                    u8 st = (open_d >= ext_d) ? 0u : 1u;
                    if (cand > curr_d[j]) {
                        curr_d[j] = cand;
                        if (WRITE_TRACE) {
                            if (st == 1u) trace_row[j] |= (u8)(1u << 3);
                            else trace_row[j] &= (u8)~(1u << 3);
                        }
                        changed = true;
                    }
                }
                if (!changed) break;
            }
        }
        __syncwarp(0xffffffffu);
    }
}

template <bool WRITE_TRACE>
__device__ __forceinline__ void bstate_cyclic_dp_warp(
    int lane,
    int* s_buf,
    u32 stride_ints,
    const s8* seq,
    u32 n,
    const s8* motif,
    u32 m_u32,
    int seg_open,
    const ScoringParamsGpu& p,
    u8* trace_base,
    int* b_trace_base,
    int& out_final_b,
    u32& out_n_exits
) {
    int m = (int)m_u32;
    int* prev_m = s_buf;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);
    u8* s_tr = (u8*)(s_motif + m);

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = VAMPIRE_NEG_INF;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int prev_b = 0;
    u32 n_exits = 0u;
    int run_len = 0;
    s8 prev_si = -128;

    for (u32 i = 0; i < n; ++i) {
        s8 si = seq[i];
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        u8* trace_row = WRITE_TRACE ? (trace_base + (u64)i * (u64)m_u32) : nullptr;

        int best_m_val = VAMPIRE_NEG_INF;
        int best_m_j = 0;
        int from_b = prev_b - seg_open;

        for (int j = lane; j < m; j += 32) {
            int prev_j = (j == 0) ? (m - 1) : (j - 1);
            int s = base_score_dev(si, s_motif[j], p);

            int best_p = prev_m[prev_j];
            u8 m_src = 0u;
            int pi = prev_i[prev_j];
            if (pi > best_p) {
                best_p = pi;
                m_src = 1u;
            }
            int pd = prev_d[prev_j];
            if (pd > best_p) {
                best_p = pd;
                m_src = 2u;
            }
            int cm;
            if (from_b >= best_p) {
                m_src = 3u;
                cm = from_b + s;
            } else {
                cm = best_p + s;
            }
            curr_m[j] = cm;
            if (cm > best_m_val || (cm == best_m_val && j < best_m_j)) {
                best_m_val = cm;
                best_m_j = j;
            }

            int open_i = prev_m[j] - gap_open;
            int ext_i = prev_i[j] - gap_extend;
            int ci = (open_i >= ext_i) ? open_i : ext_i;
            u8 i_src = (open_i >= ext_i) ? 0u : 1u;
            curr_i[j] = ci;

            if (WRITE_TRACE) {
                s_tr[j] = pack_trace_dev(m_src, i_src, 0u);
            }
        }
        __syncwarp(0xffffffffu);

        // Warp argmax across `best_m_val` breaking ties by smallest `j` (matches sequential 0..m `if cm > best_m_val`)
        for (int offset = 16; offset > 0; offset >>= 1) {
            int o_val = __shfl_down_sync(0xffffffffu, best_m_val, offset);
            int o_j = __shfl_down_sync(0xffffffffu, best_m_j, offset);
            if (o_val > best_m_val || (o_val == best_m_val && o_j < best_m_j)) {
                best_m_val = o_val;
                best_m_j = o_j;
            }
        }
        best_m_val = __shfl_sync(0xffffffffu, best_m_val, 0);
        best_m_j = __shfl_sync(0xffffffffu, best_m_j, 0);

        warp_cyclic_d_relax<WRITE_TRACE>(lane, m, gap_open, gap_extend, curr_m, curr_d, s_tr);
        if (WRITE_TRACE) {
            for (int j = lane; j < m; j += 32) {
                trace_row[j] = s_tr[j];
            }
        }

        if (best_m_val > prev_b) {
            prev_b = best_m_val;
            n_exits += 1u;
            if (WRITE_TRACE && lane == 0) {
                b_trace_base[i] = best_m_j;
            }
        } else {
            if (WRITE_TRACE && lane == 0) {
                b_trace_base[i] = -1;
            }
        }

        int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
        int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
        int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        __syncwarp(0xffffffffu);
    }

    out_final_b = prev_b;
    out_n_exits = n_exits;
}

extern "C" __global__ void bstate_cyclic_dp_score_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu params,
    int* __restrict__ out_final_b,
    u32* __restrict__ out_n_exits
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;

    int final_b = 0;
    u32 n_exits = 0u;
    bstate_cyclic_dp_warp<false>(
        lane,
        s_warp,
        smem_stride_ints,
        seqs + desc.seq_off,
        desc.seq_len,
        motifs + desc.motif_off,
        desc.motif_len,
        desc.seg_open,
        params,
        nullptr,
        nullptr,
        final_b,
        n_exits
    );
    if (lane == 0) {
        out_final_b[t] = final_b;
        out_n_exits[t] = n_exits;
    }
}

extern "C" __global__ void bstate_dp_fill_trace_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu params,
    u8* __restrict__ trace_buf,
    int* __restrict__ b_trace_buf
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;

    int final_b = 0;
    u32 n_exits = 0u;
    bstate_cyclic_dp_warp<true>(
        lane,
        s_warp,
        smem_stride_ints,
        seqs + desc.seq_off,
        desc.seq_len,
        motifs + desc.motif_off,
        desc.motif_len,
        desc.seg_open,
        params,
        trace_buf + desc.trace_off,
        b_trace_buf + desc.b_off,
        final_b,
        n_exits
    );
}

__device__ __forceinline__ void set_op_2bit(u8* buf, u32 idx, u8 code) {
    u32 byte_idx = idx >> 2;
    u32 shift = (idx & 3u) << 1;
    if ((idx & 3u) == 0u) {
        buf[byte_idx] = (u8)(code & 3u);
    } else {
        buf[byte_idx] = (u8)((buf[byte_idx] & ~(3u << shift)) | ((code & 3u) << shift));
    }
}

__device__ __forceinline__ void swap_op_2bit(u8* buf, u32 lo, u32 hi) {
    u32 b_lo = lo >> 2;
    u32 s_lo = (lo & 3u) << 1;
    u32 b_hi = hi >> 2;
    u32 s_hi = (hi & 3u) << 1;
    u8 v_lo = (buf[b_lo] >> s_lo) & 3u;
    u8 v_hi = (buf[b_hi] >> s_hi) & 3u;
    if (b_lo == b_hi) {
        u8 cur = buf[b_lo];
        cur = (u8)((cur & ~(3u << s_lo) & ~(3u << s_hi)) | (v_hi << s_lo) | (v_lo << s_hi));
        buf[b_lo] = cur;
    } else {
        buf[b_lo] = (u8)((buf[b_lo] & ~(3u << s_lo)) | (v_hi << s_lo));
        buf[b_hi] = (u8)((buf[b_hi] & ~(3u << s_hi)) | (v_lo << s_hi));
    }
}

// On-device traceback: runs right after `bstate_dp_fill_trace_kernel` in VRAM so the huge `trace[n*m]`
// buffer is NEVER copied across PCIe. Operations are 2-bit packed (`0:'='`, `1:'X'`, `2:'I'`, `3:'D'`)
// to cut D2H PCIe bandwidth by 4x!
extern "C" __global__ void bstate_dp_traceback_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    const u8* __restrict__ trace_buf,
    const int* __restrict__ b_trace_buf,
    SegmentHeaderGpu* __restrict__ seg_out,
    u32* __restrict__ out_n_segs,
    u8* __restrict__ ops_out,
    u32* __restrict__ out_ops_used,
    u8* __restrict__ overflow_flags
) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    u32 m = desc.motif_len;
    if (n == 0u || m == 0u) {
        out_n_segs[t] = 0u;
        out_ops_used[t] = 0u;
        overflow_flags[t] = 0u;
        return;
    }

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    const u8* trace = trace_buf + desc.trace_off;
    const int* b_trace = b_trace_buf + desc.b_off;
    SegmentHeaderGpu* my_segs = seg_out + desc.seg_out_off;
    u8* my_ops = ops_out + desc.ops_out_off;

    u32 seg_count = 0u;
    u32 ops_used = 0u;
    u8 overflow = 0u;

    i64 cur_i = (i64)n - 1LL;
    while (cur_i >= 0LL) {
        int j_exit = b_trace[cur_i];
        if (j_exit < 0) {
            cur_i -= 1LL;
            continue;
        }
        if (seg_count >= desc.seg_cap) {
            overflow = 1u;
            break;
        }

        u32 r = (u32)cur_i;
        u32 c = (u32)j_exit;
        u8 st = 0u;
        u32 ops_start = ops_used;
        u32 seg_start = 0u;
        u32 start_j = 0u;

        while (true) {
            u8 tr = trace[(u64)r * (u64)m + (u64)c];
            if (st == 0u) {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                s8 sr = seq[r];
                s8 mc = motif[c];
                set_op_2bit(my_ops, ops_used++, (sr >= 0 && mc >= 0 && sr == mc) ? 0u : 1u);
                u8 m_src = tr & 3u;
                if (m_src == 3u || r == 0u) {
                    seg_start = r;
                    start_j = c;
                    break;
                }
                r -= 1u;
                c = (c == 0u) ? (m - 1u) : (c - 1u);
                st = m_src;
            } else if (st == 1u) {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                set_op_2bit(my_ops, ops_used++, 2u);
                u8 i_src = (tr >> 2) & 1u;
                if (r == 0u) {
                    seg_start = 0u;
                    start_j = (c + 1u) % m;
                    break;
                }
                r -= 1u;
                st = (i_src == 0u) ? 0u : 1u;
            } else {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                set_op_2bit(my_ops, ops_used++, 3u);
                u8 d_src = (tr >> 3) & 1u;
                c = (c == 0u) ? (m - 1u) : (c - 1u);
                st = (d_src == 0u) ? 0u : 2u;
            }
        }

        if (overflow) {
            break;
        }

        // Reverse my_ops[ops_start .. ops_used] in-place (2-bit packed) so ops are in forward order
        u32 ops_len = ops_used - ops_start;
        u32 lo = ops_start;
        u32 hi = ops_used - 1u;
        while (lo < hi) {
            swap_op_2bit(my_ops, lo, hi);
            lo += 1u;
            hi -= 1u;
        }

        SegmentHeaderGpu hdr;
        hdr.start = seg_start;
        hdr.start_j = start_j;
        hdr.ops_off = ops_start;
        hdr.ops_len = ops_len;
        my_segs[seg_count++] = hdr;

        cur_i = (i64)seg_start - 1LL;
    }

    out_n_segs[t] = seg_count;
    out_ops_used[t] = ops_used;
    overflow_flags[t] = overflow;
}

// Kernel 4: Batched 2-row cyclic forward DP scoring (`scan` phase 1 / seed / extend evaluation),
// bit-for-bit equivalent to `dp.rs:132-393` (both unbanded and dynamic narrow-band modes).
extern "C" __global__ void cyclic_dp_forward_2row_batch_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const ForwardTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p,
    ForwardResultGpu* __restrict__ results
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    ForwardTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        if (lane == 0) {
            results[t] = {0, 0u, 0u};
        }
        return;
    }

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = 0;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int best_s = 0;
    int min_s = 0;
    bool locked = (desc.band_half_width == 0u);
    int best_j = 0;
    int best_st = 0;
    int run_len = 0;
    s8 prev_si = -128;
    int bw = (int)desc.band_half_width;

    for (u32 i = 0; i < n; ++i) {
        s8 si = desc.reverse_seq ? seq[n - 1u - i] : seq[i];
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        if (!locked && (int)i >= BAND_WARMUP_ROWS && (best_s - min_s >= 20 || (int)i >= MAX_UNBANDED_LOCK_ROWS)) {
            locked = true;
        }
        bool use_full = (bw == 0) || (!locked) || (2 * bw + 1 >= m);

        int row_best_s = VAMPIRE_NEG_INF;
        int row_best_key = 0x7fffffff; // tie-break key

        if (use_full) {
            for (int j = lane; j < m; j += 32) {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int s = base_score_dev(si, s_motif[j], p);

                int bp = prev_m[prev_j];
                int pi = prev_i[prev_j];
                int pd = prev_d[prev_j];
                if (pi > bp) bp = pi;
                if (pd > bp) bp = pd;

                curr_m[j] = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);

                int open_i = prev_m[j] - gap_open;
                int ext_i = prev_i[j] - gap_extend;
                curr_i[j] = (open_i >= ext_i) ? open_i : ext_i;
            }
            __syncwarp(0xffffffffu);

            warp_cyclic_d_relax<false>(lane, m, gap_open, gap_extend, curr_m, curr_d, nullptr);

            // Exact full-mode tie-break from `dp.rs:215-236`: (score DESC, state ASC, j ASC)
            for (int j = lane; j < m; j += 32) {
                int cm = curr_m[j];
                int km = (0 << 16) | j;
                if (cm > row_best_s || (cm == row_best_s && km < row_best_key)) {
                    row_best_s = cm; row_best_key = km;
                }
                int ci = curr_i[j];
                int ki = (1 << 16) | j;
                if (ci > row_best_s || (ci == row_best_s && ki < row_best_key)) {
                    row_best_s = ci; row_best_key = ki;
                }
                int cd = curr_d[j];
                int kd = (2 << 16) | j;
                if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                    row_best_s = cd; row_best_key = kd;
                }
            }
        } else {
            int center_j = (best_j + 1) % m;
            int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
            int width = 2 * bw + 1;

            for (int j = lane; j < m; j += 32) {
                curr_m[j] = VAMPIRE_NEG_INF;
                curr_i[j] = VAMPIRE_NEG_INF;
                curr_d[j] = VAMPIRE_NEG_INF;
            }
            __syncwarp(0xffffffffu);

            for (int step = lane; step < width; step += 32) {
                int j = start_j + step;
                if (j >= m) j -= m;
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int s = base_score_dev(si, s_motif[j], p);

                int bp = prev_m[prev_j];
                int pi = prev_i[prev_j];
                int pd = prev_d[prev_j];
                if (pi > bp) bp = pi;
                if (pd > bp) bp = pd;
                curr_m[j] = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);

                int open_i = prev_m[j] - gap_open;
                int ext_i = prev_i[j] - gap_extend;
                curr_i[j] = (open_i >= ext_i) ? open_i : ext_i;
            }
            __syncwarp(0xffffffffu);

            // Non-cyclic linear D scan along `step = 0 .. width-1` (`step == 0` stays NEG_INF).
            if (gap_extend > 0) {
                i64 running_max = I64_NEG_INF;
                int n_tiles = (width + 31) >> 5;
                for (int tile = 0; tile < n_tiles; ++tile) {
                    int tile_base = tile << 5;
                    int step = tile_base + lane;
                    bool valid = (step < width);
                    i64 c_s = I64_NEG_INF;
                    int j_cur = 0;
                    if (valid) {
                        j_cur = start_j + step;
                        if (j_cur >= m) j_cur -= m;
                        if (step > 0) {
                            int prev_j = (j_cur == 0) ? (m - 1) : (j_cur - 1);
                            i64 a_s = (i64)curr_m[prev_j] - (i64)gap_open;
                            c_s = a_s + (i64)step * (i64)gap_extend;
                        }
                    }
                    i64 pv = c_s;
                    for (int delta = 1; delta < 32; delta <<= 1) {
                        i64 up = __shfl_up_sync(0xffffffffu, pv, delta);
                        if (lane >= delta && up > pv) pv = up;
                    }
                    i64 gp = (running_max > pv) ? running_max : pv;
                    if (valid && step > 0) {
                        curr_d[j_cur] = (int)(gp - (i64)step * (i64)gap_extend);
                    }
                    int remain = width - tile_base;
                    int last_lane = (remain >= 32) ? 31 : (remain - 1);
                    running_max = __shfl_sync(0xffffffffu, gp, last_lane);
                }
            } else if (lane == 0) {
                for (int step = 1; step < width; ++step) {
                    int j = start_j + step;
                    if (j >= m) j -= m;
                    int prev_j = (j == 0) ? (m - 1) : (j - 1);
                    int open_d = curr_m[prev_j] - gap_open;
                    int ext_d = curr_d[prev_j] - gap_extend;
                    curr_d[j] = (open_d >= ext_d) ? open_d : ext_d;
                }
            }
            __syncwarp(0xffffffffu);

            // Exact banded tie-break from `dp.rs:277-291`: (score DESC, step ASC, state ASC)
            for (int step = lane; step < width; step += 32) {
                int j = start_j + step;
                if (j >= m) j -= m;
                int cm = curr_m[j];
                int km = (step << 2) | 0;
                if (cm > row_best_s || (cm == row_best_s && km < row_best_key)) {
                    row_best_s = cm; row_best_key = km;
                }
                int ci = curr_i[j];
                int ki = (step << 2) | 1;
                if (ci > row_best_s || (ci == row_best_s && ki < row_best_key)) {
                    row_best_s = ci; row_best_key = ki;
                }
                int cd = curr_d[j];
                int kd = (step << 2) | 2;
                if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                    row_best_s = cd; row_best_key = kd;
                }
            }
        }

        // Warp argmax across `row_best_s` breaking ties by smallest `row_best_key`
        for (int offset = 16; offset > 0; offset >>= 1) {
            int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
            int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
            if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
                row_best_s = o_s;
                row_best_key = o_k;
            }
        }
        row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
        row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

        best_s = row_best_s;
        if (row_best_s < min_s) min_s = row_best_s;
        if (use_full) {
            best_st = (row_best_key >> 16) & 3;
            best_j = row_best_key & 0xffff;
        } else {
            int step = row_best_key >> 2;
            best_st = row_best_key & 3;
            int start_j_cur = ((best_j + 1) % m >= bw) ? ((best_j + 1) % m - bw) : ((best_j + 1) % m + m - bw);
            best_j = (start_j_cur + step) % m;
        }

        int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
        int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
        int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        __syncwarp(0xffffffffu);
    }

    if (lane == 0) {
        ForwardResultGpu res;
        res.score = best_s;
        res.end_j = (u32)best_j;
        res.end_state = (u32)best_st;
        results[t] = res;
    }
}

// Kernel 5: Parallel Levenshtein distance for cyclic edit distance candidate shifts (`lb <= 1024`).
// Uses dynamic shared memory `(blockDim.x * (max_lb + 1))` u16 row buffer so registers never spill!
extern "C" __global__ void cyclic_edit_dist_batch_kernel(
    const u8* __restrict__ motifs_raw,
    const EditDistCandidate* __restrict__ cands,
    u32 num_cands,
    u32 row_stride_u16,
    u32* __restrict__ pair_best_dist
) {
    extern __shared__ u16 dp_smem[];
    u32 cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_cands) return;

    EditDistCandidate c = cands[cid];
    const u8* aa = motifs_raw + c.a_off; // doubled length >= la + la
    const u8* bb = motifs_raw + c.b_off;
    u32 la = c.la;
    u32 lb = c.lb;
    const u8* rot = aa + c.shift_r;

    if (la == 0u) {
        atomicMin(&pair_best_dist[c.pair_idx], lb);
        return;
    }
    if (lb == 0u) {
        atomicMin(&pair_best_dist[c.pair_idx], la);
        return;
    }

    u16* row = dp_smem + (u64)threadIdx.x * (u64)row_stride_u16;
    for (u32 j = 0u; j <= lb; ++j) {
        row[j] = (u16)j;
    }
    for (u32 i = 0u; i < la; ++i) {
        u16 prev = (u16)i;
        row[0] = (u16)(i + 1u);
        u8 ca = rot[i];
        for (u32 j = 1u; j <= lb; ++j) {
            u16 tmp = row[j];
            if (ca == bb[j - 1u]) {
                row[j] = prev;
            } else {
                u16 m = prev;
                if (tmp < m) m = tmp;
                if (row[j - 1u] < m) m = row[j - 1u];
                row[j] = (u16)(1u + m);
            }
            prev = tmp;
        }
    }
    atomicMin(&pair_best_dist[c.pair_idx], (u32)row[lb]);
}
